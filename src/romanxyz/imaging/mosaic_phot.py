"""Catalogue refinement on the band mosaics (v0.4; imaging step ``catalog-mosaic``, after ``mosaic``).

1. Positions of bright / saturated sources.  The merged catalogue takes each source's position from its best single
   exposure; where a saturated core is masked, the segment of a bright star is its diffraction spikes and the
   barycentre can land several px off the core.  On the detection-band mosaic the core is
   filled by the other exposures: the peak of the lightly smoothed cutout, refined by a flux-weighted centroid in a
   5 x 5 box, is adopted when it moves the source by more than ``min_shift`` and less than ``max_shift`` px.
2. Forced photometry in every band at the (refined) positions: ``r_ap``-px circular apertures on the common mosaic
   grid, corrected to total with each band's point-source curve of growth (bright unsaturated compact sources,
   ``r_total`` px), AB zero point = median RG_ZP of the band's prepared exposures.  The catalogue's ``mag_<band>`` are
   Kron fluxes of the single highest-S/N exposure (a single spike-hit exposure can fake a bright source);
   the new ``flux_<band>_ap`` (uJy), ``fluxerr_<band>_ap``, ``mag_<band>_ap``, ``snr_<band>_ap`` are the colours to use
   (e.g. as the Roman bands of a photo-z fit).
3. ``stack_detect``: sources detected on the detection-band mosaic but in no single exposure are added
   (:func:`stack_detections`, column ``stack``), before the forced photometry -- the catalogue then reaches the stack's
   depth (faint line hosts, and the faint contaminants the contamination model needs).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULTS = {"enabled": False, "detection_band": "F146", "refine_snr": 200.0, "min_shift": 1.5, "max_shift": 12.0,
            "r_ap": 3.0, "r_total": 15.0, "noise_corr": 1.6, "stack_detect": False, "stack_min_snr": 5.0, "stack_min_nexp": 2,
            "stack_match_arcsec": 0.5, "stack_tile": 4096, "stack_margin": 64}


def _open_mosaic(path):
    import asdf
    from astropy.io import fits
    from astropy.wcs import WCS

    af = asdf.open(path, lazy_load=True, memmap=True)
    return af, WCS(fits.Header({k: v for k, v in af["wcs"].items()}))


def refine_positions(cat, mosaic_path, cfg: dict) -> int:
    """Re-centre bright / saturated sources on the detection mosaic, in place (RA, DEC; ``pos_shift_px``); returns the
    number moved."""

    from scipy.ndimage import gaussian_filter

    af, w = _open_mosaic(mosaic_path)
    data = af["data"]
    ny, nx = data.shape
    snr = np.nan_to_num(np.asarray(cat["snr"], float))
    sat = np.nan_to_num(np.asarray(cat["sat_npix"], float)) > 0 if "sat_npix" in cat.colnames else np.zeros(len(cat), bool)
    pick = np.flatnonzero((snr >= float(cfg["refine_snr"])) | sat)
    x, y = w.all_world2pix(np.asarray(cat["RA"], float), np.asarray(cat["DEC"], float), 0)
    shift = np.zeros(len(cat))
    h = int(np.ceil(cfg["max_shift"])) + 4
    moved = 0
    for k in pick:
        xi, yi = int(round(x[k])), int(round(y[k]))
        if not (h <= xi < nx - h and h <= yi < ny - h):
            continue
        cut = np.asarray(data[yi - h:yi + h + 1, xi - h:xi + h + 1], float)
        if not np.isfinite(cut).any():
            continue
        sm = gaussian_filter(np.nan_to_num(cut, nan=np.nanmedian(cut)), 1.0)
        yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
        sm[np.hypot(xx, yy) > cfg["max_shift"]] = -np.inf
        py, px = np.unravel_index(np.argmax(sm), sm.shape)
        box = np.nan_to_num(cut[max(py - 2, 0):py + 3, max(px - 2, 0):px + 3], nan=0.0)
        box = np.clip(box - np.median(box), 0, None)
        if box.sum() <= 0:
            continue
        by, bx = np.mgrid[max(py - 2, 0):max(py - 2, 0) + box.shape[0], max(px - 2, 0):max(px - 2, 0) + box.shape[1]]
        cx, cy = (bx * box).sum() / box.sum() - h + xi, (by * box).sum() / box.sum() - h + yi
        d = np.hypot(cx - x[k], cy - y[k])
        if cfg["min_shift"] < d < cfg["max_shift"]:
            ra, dec = w.all_pix2world(cx, cy, 0)
            cat["RA"][k], cat["DEC"][k] = float(ra), float(dec)
            shift[k] = d
            moved += 1
    cat["pos_shift_px"] = shift.astype(np.float32)
    return moved


def forced_photometry(cat, mosaics: dict, zps: dict, cfg: dict) -> dict:
    """``flux/fluxerr/mag/snr_<band>_ap`` columns from the band mosaics, in place; returns {band: aperture correction}."""

    from photutils.aperture import CircularAperture, aperture_photometry

    r_ap, r_tot = float(cfg["r_ap"]), float(cfg["r_total"])
    peak_frac = np.asarray(cat["peak_frac"], float) if "peak_frac" in cat.colnames else np.zeros(len(cat))
    snr = np.nan_to_num(np.asarray(cat["snr"], float))
    satur = np.asarray(cat["saturated"], bool) if "saturated" in cat.colnames else np.zeros(len(cat), bool)
    star = (peak_frac > np.nanpercentile(peak_frac, 90)) & (snr > 100) & (snr < 2000) & ~satur
    apcors = {}
    for b, path in mosaics.items():
        af, w = _open_mosaic(path)
        data = af["data"]
        ny, nx = data.shape
        x, y = w.all_world2pix(np.asarray(cat["RA"], float), np.asarray(cat["DEC"], float), 0)
        inside = (x > r_tot + 2) & (x < nx - r_tot - 3) & (y > r_tot + 2) & (y < ny - r_tot - 3)
        flux, err = np.full(len(cat), np.nan), np.full(len(cat), np.nan)
        ratios = []
        k = np.flatnonzero(inside)
        k = k[np.argsort(y[k])]                                 # row order: sequential reads from the memmap
        for i in range(0, len(k), 20000):
            kk = k[i:i + 20000]
            ylo, yhi = int(y[kk].min() - r_tot - 2), int(y[kk].max() + r_tot + 3)
            d = np.nan_to_num(np.asarray(data[ylo:yhi], np.float32))
            samp = d[::7, ::7]
            samp = samp[samp != 0]
            sig = 1.4826 * np.median(np.abs(samp - np.median(samp))) if samp.size > 100 else np.nan
            ap = CircularAperture(np.c_[x[kk], y[kk] - ylo], r=r_ap)
            flux[kk] = np.asarray(aperture_photometry(d, ap)["aperture_sum"], float)
            empty = np.asarray(aperture_photometry((d == 0).astype(np.float32), ap)["aperture_sum"], float) > 0.5
            err[kk] = np.where(empty, np.nan, sig * np.sqrt(np.pi * r_ap ** 2) * float(cfg["noise_corr"]))
            s = kk[star[kk]]
            if len(s):
                big = aperture_photometry(d, CircularAperture(np.c_[x[s], y[s] - ylo], r=r_tot))
                ratios.extend(list(np.asarray(big["aperture_sum"], float) / flux[s]))
        ratios = np.asarray(ratios if ratios else [np.nan], float)
        good = ratios[(ratios > 1) & (ratios < 3)]
        apcor = float(np.nanmedian(good)) if good.size else 1.0
        to_ujy = 10 ** (-0.4 * (float(zps[b]) - 23.9)) * apcor
        f, e = flux * to_ujy, err * to_ujy
        bad = ~np.isfinite(e) | (e <= 0)
        f[bad], e[bad] = np.nan, np.nan
        bl = b.lower()
        cat[f"flux_{bl}_ap"], cat[f"fluxerr_{bl}_ap"] = f.astype(np.float32), e.astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            cat[f"mag_{bl}_ap"] = np.where(f > 0, -2.5 * np.log10(f) + 23.9, np.nan).astype(np.float32)
            cat[f"snr_{bl}_ap"] = (f / e).astype(np.float32)
        apcors[b] = apcor
    return apcors


def stack_detections(cat, mosaic_path, zeropoint_ab: float, det_cfg: dict, cfg: dict):
    """Sources found on the detection-band mosaic but in no single exposure, appended to ``cat`` (returns the new table).

    Every exposure goes deeper on the stack: the per-exposure catalogue stops at the single-exposure depth, so faint
    galaxies -- the hosts of faint lines and most of the contaminants -- are missing.  SEP runs on the mosaic in
    ``stack_tile`` px tiles (pixels covered by fewer than ``stack_min_nexp`` exposures masked) with the per-exposure
    detection settings; a detection is new when it has Kron S/N >= ``stack_min_snr`` and lies more than
    ``stack_match_arcsec`` and twice the half-light radius of the nearest catalogued source away (not a fragment of
    it).  New rows carry the mosaic position, Kron flux / S/N, half-light radius and a circularised shape
    (``a = b = sqrt(ab)``: their orientation is that of the north-up mosaic, not of any exposure), ``stack = True``,
    ``repeat_confirmed = True``, no direct-image cut-out (the contamination model gives them a Gaussian profile)."""

    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.table import Table, vstack

    from .catalog import DEFAULT_DETECTION, _detect_with_sep

    af, w = _open_mosaic(mosaic_path)
    data, nexp = af["data"], af["nexp"]
    ny, nx = data.shape
    tile, margin = int(cfg.get("stack_tile", 4096)), int(cfg.get("stack_margin", 64))
    dcfg = {**DEFAULT_DETECTION, **(det_cfg or {})}
    keys = ("x", "y", "kron_flux", "kron_fluxerr", "snr", "a", "b", "flux_radius", "area", "peak", "raw_npix", "flag")
    found = {k: [] for k in keys}
    for y0 in range(0, ny, tile):
        for x0 in range(0, nx, tile):
            ya, yb, xa, xb = max(y0 - margin, 0), min(y0 + tile + margin, ny), max(x0 - margin, 0), min(x0 + tile + margin, nx)
            img = np.asarray(data[ya:yb, xa:xb], np.float32)
            cov = np.asarray(nexp[ya:yb, xa:xb])
            img = np.where((cov >= int(cfg.get("stack_min_nexp", 2))) & np.isfinite(img) & (img != 0), img, np.nan)
            if np.isfinite(img).sum() < 1000:
                continue
            det = _detect_with_sep(img, dcfg)
            core = ((det["x"] + xa >= x0) & (det["x"] + xa < x0 + tile) & (det["y"] + ya >= y0) & (det["y"] + ya < y0 + tile))
            for k in keys:
                v = np.asarray(det[k], float)[core]
                found[k].append(v + (xa if k == "x" else ya if k == "y" else 0))
    f = {k: np.concatenate(v) if v else np.zeros(0) for k, v in found.items()}
    if not f["x"].size:
        return cat, 0
    ra, dec = w.all_pix2world(f["x"], f["y"], 0)
    keep = np.isfinite(f["snr"]) & (f["snr"] >= float(cfg.get("stack_min_snr", 5.0))) & (f["kron_flux"] > 0)
    if len(cat):
        idx, sep, _ = SkyCoord(ra, dec, unit="deg").match_to_catalog_sky(SkyCoord(cat["RA"], cat["DEC"], unit="deg"))
        r50 = np.nan_to_num(np.asarray(cat["flux_radius"], float)[idx]) * 0.11 if "flux_radius" in cat.colnames else 0.0
        keep &= sep.to_value(u.arcsec) > np.maximum(float(cfg.get("stack_match_arcsec", 0.5)), 2.0 * r50)
    if not keep.any():
        return cat, 0
    n, band = int(keep.sum()), str(cfg.get("detection_band", ""))
    r = np.sqrt(np.clip(f["a"][keep] * f["b"][keep], 0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        mag = -2.5 * np.log10(f["kron_flux"][keep]) + float(zeropoint_ab)
    vals = {"RA": ra[keep], "DEC": dec[keep], "x": np.full(n, np.nan), "y": np.full(n, np.nan), "kron_flux": f["kron_flux"][keep],
            "kron_fluxerr": f["kron_fluxerr"][keep], "snr": f["snr"][keep], "a": r, "b": r, "theta": np.zeros(n),
            "flux_radius": f["flux_radius"][keep], "area": f["area"][keep], "segment_flux": f["kron_flux"][keep],
            "peak": f["peak"][keep], "raw_npix": f["raw_npix"][keep], "flag": f["flag"][keep].astype(int), "mag_ab": mag,
            "band": [band] * n, "det_band": [band] * n, "src_exposure": ["stack"] * n, "repeat_confirmed": np.ones(n, bool),
            "saturated": np.zeros(n, bool), "sat_npix": np.zeros(n)}
    new = Table()
    for name in cat.colnames:
        col = cat[name]
        if name in vals:
            new[name] = np.asarray(vals[name]).astype(col.dtype) if col.dtype.kind in "fiub" else vals[name]
        elif col.dtype.kind == "f":
            new[name] = np.full(n, np.nan)
        elif col.dtype.kind in "iu":
            new[name] = np.full(n, -1, dtype=col.dtype)
        elif col.dtype.kind == "b":
            new[name] = np.zeros(n, bool)
        else:
            new[name] = [""] * n
    new["ID"] = np.arange(int(np.max(cat["ID"])) + 1 if len(cat) else 1, (int(np.max(cat["ID"])) + 1 if len(cat) else 1) + n)
    cat = cat.copy()
    if "stack" not in cat.colnames:
        cat["stack"] = np.zeros(len(cat), bool)
    new["stack"] = np.ones(n, bool)
    return vstack([cat, new], metadata_conflicts="silent"), n


def refine_catalog(catalog_path, mosaics_dir, prepared_dir, config: dict | None = None) -> str:
    """Run both refinements on ``direct_catalog.ecsv`` (in place, backup ``.pre_mosaic``); returns a status note."""

    import shutil

    from astropy.io import fits
    from astropy.table import Table

    cfg = {**DEFAULTS, **(config or {})}
    catalog_path, mosaics_dir = Path(catalog_path), Path(mosaics_dir)
    bak = catalog_path.with_name(catalog_path.name + ".pre_mosaic")
    if not bak.exists():
        shutil.copy2(catalog_path, bak)
    cat = Table.read(bak, format="ascii.ecsv")
    mosaics = {p.name.split("_")[0]: p for p in sorted(mosaics_dir.glob("*_mosaic.asdf"))}
    det = mosaics.get(str(cfg["detection_band"]))
    moved = refine_positions(cat, det, cfg) if det is not None else 0
    zps = {}
    for f in sorted(Path(prepared_dir).glob("*.fits")):
        h = fits.getheader(f, 0)
        if h.get("RG_ZP") is not None:
            zps.setdefault(str(h.get("RG_ELEM")), []).append(float(h["RG_ZP"]))
    zps = {b: float(np.median(v)) for b, v in zps.items()}
    n_stack = 0
    if cfg.get("stack_detect", False) and det is not None and str(cfg["detection_band"]) in zps:
        cat, n_stack = stack_detections(cat, det, zps[str(cfg["detection_band"])], cfg.get("source_detection", {}), cfg)
    apc = forced_photometry(cat, {b: p for b, p in mosaics.items() if b in zps}, zps, cfg)
    cat.meta["catalog_mosaic"] = (f"mosaic refinement: {n_stack} sources added from the {cfg['detection_band']} stack (stack); "
                                  f"{moved} bright/saturated sources re-centred on the "
                                  f"{cfg['detection_band']} mosaic (pos_shift_px); forced r={cfg['r_ap']:g} px photometry "
                                  f"*_ap (uJy, AB) with aperture corrections {', '.join(f'{b} {v:.3f}' for b, v in apc.items())}")
    cat.write(catalog_path, format="ascii.ecsv", overwrite=True)
    return cat.meta["catalog_mosaic"]

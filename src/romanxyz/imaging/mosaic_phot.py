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
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULTS = {"enabled": False, "detection_band": "F146", "refine_snr": 200.0, "min_shift": 1.5, "max_shift": 12.0,
            "r_ap": 3.0, "r_total": 15.0, "noise_corr": 1.6}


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
    apc = forced_photometry(cat, {b: p for b, p in mosaics.items() if b in zps}, zps, cfg)
    cat.meta["catalog_mosaic"] = (f"COM v0.4 mosaic refinement: {moved} bright/saturated sources re-centred on the "
                                  f"{cfg['detection_band']} mosaic (pos_shift_px); forced r={cfg['r_ap']:g} px photometry "
                                  f"*_ap (uJy, AB) with aperture corrections {', '.join(f'{b} {v:.3f}' for b, v in apc.items())}")
    cat.write(catalog_path, format="ascii.ecsv", overwrite=True)
    return cat.meta["catalog_mosaic"]

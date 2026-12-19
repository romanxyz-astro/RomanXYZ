"""Deep multi-band detection catalogue (next round v1.0p, NEXT_ROUND_TODO item 28; imaging step ``deepcat``).

The group catalogue is built from ONE deep detection image instead of single-exposure detections merged on the sky
(:mod:`.catalog` + :func:`.workflow.merge_catalogs` + :mod:`.confirm`), on the field's common mosaic grid:

1. **Bands.**  Every ``<name>_mosaic.asdf`` on the grid (all Roman bands, extra programs / epochs of a band included:
   ``F158`` + ``F158_extra`` are combined inverse-variance after their zero points), converted to uJy per pixel with
   each mosaic's AB zero point (``meta.zeropoint_ab`` / ``zeropoint_ab_median``) and the optional mosaic-level terms of
   :mod:`.zpterms` (kind ``mosaic``).  Inverse-variance weights are block-median smoothed (``weight_smooth`` px: the
   sources' own Poisson noise must not shape the stack) and rescaled per tile so that ``data x sqrt(weight)`` has unit
   rms on the sky.
2. **Detection image** (``combine``): ``ivar`` (default) the inverse-variance weighted mean over the bands
   (``band_weights`` multiply the weights; flat-f_nu weighted, uJy/px), ``snr`` the band S/N images summed / sqrt(n),
   or ``chi2`` (Szalay+99, sqrt of the summed squared S/N; its background/rms are measured by SEP).  F146 may be in the
   stack: it is used for DETECTION ONLY (and as the contamination normalisation band), never for colours.
3. **Segmentation + deblending** with SEP on the detection image (matched Gaussian filter, ``threshold_sigma``,
   ``npixels``, ``deblend_nthresh`` / ``deblend_cont``, cleaning), in ``tile`` px tiles with a ``margin``; an object
   belongs to the tile holding its centroid.  On the measurement image (the ``ivar`` stack): isophotal shape
   (``a``, ``b``, ``theta`` [rad, mosaic x axis; ``theta_sky`` = PA east of north, deg]), windowed centroid
   (SExtractor XWIN: ``sig = 2 r50 / 2.35``; kept when within ``max(win_max_shift, r50)`` px of the isophotal
   barycentre, else the barycentre and ``deep_flag`` 16), Kron radius (neighbours masked), Kron ellipse
   ``max(kron_factor x kron_radius, kron_min) x (a, b)`` (semi-major axis capped at ``kron_max`` px; circularised
   radius ``kron_rc = sqrt(A B)``) and the half-light radius ``flux_radius``.
4. **Forced photometry** in every band on that segmentation, at the windowed centroid:
   ``f_ap_<B>`` (``r_ap`` px = 0.32" circular aperture, corrected to total with the band's point-source curve of growth
   measured to ``r_total`` px = 3.2" with a segmentation-masked local sky annulus: item 13), ``f_kron_<B>`` (Kron
   ellipse, other segments masked), ``f_tot_<B>`` = ``f_kron x c_B(kron_rc)`` with ``c_B(r) = COG(r_total) / COG(r)``
   (the point-source Kron-to-total correction of scratch/final_photz, which pins it to the aperture correction at
   3 px and to 1 at the total radius; Skelton+14).  Errors from blank-sky random apertures of several radii
   (correlated noise included), scaled by the local weight.  All fluxes in uJy.
5. **Flags.** ``snr`` (= ``snr_stack``: Kron S/N on the detection stack), ``n_bands`` (bands covering),
   ``n_bands_det`` (bands with ``f_ap`` S/N >= ``single_band_snr``), ``single_band`` (significant in exactly one band
   of >= 2 covering: line-only knot, artefact or a single-band transient), ``saturated`` / ``sat_npix`` (masked core
   holes), ``flag`` (SEP flags), ``deep_flag`` bits 1 blended, 2 truncated segment, 4 Kron aperture touches missing
   coverage, 8 masked (saturated) core, 16 windowed centroid rejected, 32 single-band, 64 stack S/N < ``confirm_snr``,
   128 found by the hot-mode pass inside a giant segment (:func:`_hot_mode`: compact neighbours in bright-star halos).
   ``confirmed`` = stack S/N >= ``confirm_snr`` and not single-band (optionally kept at stack S/N >=
   ``single_band_keep_snr``), hot-mode sources (``hot_mode``, below) only at stack S/N >= ``hot_confirm_snr``;
   ``repeat_confirmed`` is written as the same column, so the grism selection (``require_repeat``) runs unchanged.
6. **IDs.** Sorted by Dec, then RA; ``ID`` 1..N, carried over from ``previous_catalog`` where a source is matched
   (stable across reruns; new sources numbered after the previous maximum).  Public ``name``:
   ``<id_prefix>-J<RA>p<Dec>-<ID>`` with the field centre's RA and Dec ROUNDED to integers (EDF-N
   ``RomanXYZ-J269p65-12900``; ``m`` for southern fields).  ``crossmatch``: nearest previous-release source
   (``id_<tag>``, ``sep_<tag>``, ``n_<tag>`` = previous sources merged into this one) and the old -> new table
   ``id_crossmatch_<tag>.ecsv``; ``aliases`` (``{LRD1: 12900}``: old IDs) -> ``alias`` column + ``aliases.ecsv``.

Grism interface (``direct_catalog.ecsv`` with ``replace_direct``): ``ID``, ``RA``, ``DEC``, ``x``, ``y`` (mosaic grid
px, 0-based; ``meta.xy_frame = mosaic``), ``a``, ``b``, ``theta``, ``kron_radius``, ``flux_radius`` (mosaic px,
0.1075"), ``kron_flux`` / ``kron_fluxerr`` (e-/s at ``zeropoint_ab`` of the normalisation band ``norm_band``, F146:
the TOTAL flux ``f_tot``, falling back to the nearest band with a measurement, column ``band``), ``mag_ab``, ``snr``,
``repeat_confirmed``, ``saturated``, ``sat_npix``, ``peak``, ``area``, ``mag_/snr_/flux_<band>`` (total),
``flux_/fluxerr_/mag_/snr_<band>_ap`` (as ``catalog_mosaic``: the contamination SED colours) and the thumbnails
``direct_catalog_thumbs.npz`` (segmentation-masked cut-outs of the normalisation band on the mosaic grid, with the
grid's Jacobian).  Dropped: ``exp_id``, ``src_exposure`` (= ``stack``), ``n_cover``, ``n_det`` (single-exposure
repeat counts: not needed for detection).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from astropy.table import Table

DEFAULTS = {
    "enabled": False,
    "replace_direct": True,           # write direct_catalog.ecsv (+ thumbnails) for the grism chain
    "mosaic_dirs": [],                # extra directories with <name>_mosaic.asdf on the same grid (extra programs)
    "mosaics": None,                  # explicit {band: [paths]}; default: every mosaic found, grouped by meta.band
    "bands": None,                    # restrict to these bands (default all)
    "exclude": [],                    # mosaic names to leave out
    "detection_bands": None,          # bands in the detection stack (default: all used bands)
    "band_weights": {},               # {band: factor} on the band's inverse-variance weight in the stack
    "combine": "ivar",                # ivar | snr | chi2
    "zeropoints": {},                 # {mosaic name: AB zp} where a mosaic's meta has none
    "zp_terms": None,                 # zpterms table: kind 'mosaic' rows apply here (per-SCA terms go into the mosaics)
    "weight_smooth": 32,              # px block for the weight-map median (0: per-pixel weights)
    "background_box": 96,             # px mesh of the local background of every band (0: none); sources masked
    "background_mask_sigma": 5.0,     #   mask: detections above this (no deblending) ...
    "background_mask_scale": 6.0,     #   ... grown to this many isophotal a, b
    "detect_background_box": 48,      # px: finer background of the DETECTION image only (cores masked, a, b capped at
    "detect_background_cap": 6.0,     #   this many px): splits compact neighbours off bright-star halos (0: off)
    "hot_box": 16,                    # px: hot-mode pass inside giant segments (_hot_mode; 0: off)
    "hot_min_area": 1500,             #   giant = isophotal area >= this (px) ...
    "hot_min_concentration": 0.06,    #   ... and a star: peak / isophotal flux >= this (EDF-N: stars >= 0.08, galaxies < 0.04)
    "hot_threshold_sigma": 5.0,       #   detection threshold of the hot pass (the halo is structured)
    "hot_min_dist": 8.0,              #   hot source >= max(this, hot_min_dist_a x a) px from the giant's centre ...
    "hot_min_dist_a": 0.0,
    "hot_min_axis_ratio": 0.4,        #   ... b/a >= this (spike pieces are elongated) ...
    "hot_mirror_max": 0.5,            #   ... and the light at the point-mirrored position < this x its own (0: off)
    "hot_confirm_snr": 10.0,          #   hot-mode sources are 'confirmed' only above this stack S/N (halo structure)
    "hot_star_catalog": None,         #   optional (nr_fields 2026-12-13): table of bright stars (ra, dec [+ mag column]); a
    "hot_star_mag_column": None,      #   giant whose segment holds one is a star giant whatever its concentration (stars with
    "hot_star_max_mag": None,         #   long diffraction spikes linking many neighbours, e.g. FLO: peak / flux << 0.06)
    "tile": 4096,
    "margin": 256,
    "region": None,                   # [x0, x1, y0, y1] grid px (default: the whole grid)
    "threshold_sigma": 3.0,           # nominal (SEP matched filter); 2026-12-13 EDF-N scan: <1% negative-image detections at S/N 5
    "npixels": 5,
    "kernel_fwhm": 1.5,               # px; 2.0 merges close pairs (v1.2.0.1 n_det>=4 recovery 83% -> 94%)
    "kernel_size": 7,
    "deblend_nthresh": 32,
    "deblend_cont": 0.0003,
    "clean": True,
    "clean_param": 1.0,
    "min_snr": 3.0,                   # stack Kron S/N to keep a source
    "confirm_snr": 5.0,
    "single_band_snr": 3.0,
    "single_band_keep_snr": None,     # single-band sources stay unconfirmed at any S/N (EDF-N: bright ones are artefacts)
    "win_max_shift": 2.0,
    "kron_factor": 2.5,
    "kron_min": 3.5,
    "kron_max": 150.0,
    "kron_max_empty": 0.02,
    "r_ap": 3.0,
    "cog_radii": [1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0],
    "r_total": 30.0,
    "cog_sky": [35.0, 50.0],
    "cog_min_snr": 100.0,
    "cog_min_stars": 20,              # fewer: the band's curve of growth from cog_file (a previous deep_photometry.json)
    "cog_file": None,
    "random_radii": [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0],
    "n_random": 800,
    "hole_max_area": 5000,            # masked islands smaller than this inside coverage = saturated / masked cores
    "norm_band": "F146",
    "norm_fallback": ["F158", "F129", "F106", "F184", "F087", "F213", "F062"],
    "thumb_band": None,               # cut-outs from this band (default norm_band; DET = the stack)
    "id_prefix": "RomanXYZ",
    "field_tag": None,                # e.g. J269p65 (default: the grid centre, rounded)
    "previous_catalog": None,         # carry IDs over from a previous deep catalogue (ECSV / FITS with ID, RA, DEC)
    "previous_match_arcsec": 0.3,
    "crossmatch": None,               # {catalog, tag: v1201, prefix: COMT2, radius_arcsec: 0.5, r50_scale: 1.0}
    "aliases": {},                    # {alias: old ID in the crossmatch catalogue}
    "save_detection": True,           # deep_detection.asdf (stack + noise) beside the catalogue
    "n_workers": None,
    "negative_test": False,           # validation only: run on the negated images (spurious-detection rate)
}

#: deep_flag bits
FLAG_BITS = {"blended": 1, "truncated": 2, "kron_edge": 4, "saturated": 8, "win_rejected": 16, "single_band": 32,
             "low_snr": 64, "hot_mode": 128}


# ---------------------------------------------------------------------------------------------------------------- I/O
def _mosaic_name(path) -> str:
    return Path(path).name.replace("_mosaic.asdf", "")


def _header_of(af) -> dict:
    return {k: v for k, v in dict(af["wcs"]).items()}


def mosaic_info(path, zeropoints: dict | None = None, terms: dict | None = None) -> dict:
    """``{path, name, band, zp, dz, to_ujy, header}`` of one band mosaic (memory-mapped; nothing read)."""

    import asdf

    with asdf.open(path, lazy_load=True, memmap=True) as af:
        meta = dict(af.tree.get("meta", {}) or {})
        hdr = _header_of(af)
        shape = af["data"].shape
    name = _mosaic_name(path)
    band = str(meta.get("band") or name.split("_")[0]).upper()
    zp = (zeropoints or {}).get(name, meta.get("zeropoint_ab", meta.get("zeropoint_ab_median")))
    if zp is None:
        raise ValueError(f"{path}: no AB zero point (meta.zeropoint_ab / zeropoint_ab_median or deep_catalog.zeropoints)")
    dz = float((terms or {}).get((band, "mosaic", name), 0.0))
    # dz > 0: the mosaic reads faint -> its effective zero point is zp - dz
    return {"path": str(path), "name": name, "band": band, "zp": float(zp), "dz": dz,
            "to_ujy": float(10 ** (-0.4 * (float(zp) - dz - 23.9))), "header": hdr, "shape": tuple(shape)}


def discover_mosaics(dirs, cfg: dict) -> dict:
    """``{band: [mosaic_info, ...]}`` on one common grid (checked)."""

    from .zpterms import term_lookup

    terms = term_lookup(cfg.get("zp_terms"))
    if cfg.get("mosaics"):
        paths = [p for v in dict(cfg["mosaics"]).values() for p in (v if isinstance(v, (list, tuple)) else [v])]
    else:
        paths = sorted({str(p) for d in dirs for p in Path(d).glob("*_mosaic.asdf")})
    excl = {str(e) for e in cfg.get("exclude") or []}
    infos = [mosaic_info(p, cfg.get("zeropoints"), terms) for p in paths if _mosaic_name(p) not in excl]
    if cfg.get("bands"):
        keep = {str(b).upper() for b in cfg["bands"]}
        infos = [i for i in infos if i["band"] in keep]
    if not infos:
        raise FileNotFoundError(f"no band mosaics in {list(dirs)}")
    ref = infos[0]
    for i in infos[1:]:
        if i["shape"] != ref["shape"] or any(not np.isclose(float(i["header"].get(k, 0)), float(ref["header"].get(k, 0)))
                                             for k in ("CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CDELT1", "CDELT2")):
            raise ValueError(f"{i['path']} is not on the grid of {ref['path']}")
    out: dict = {}
    for i in infos:
        out.setdefault(i["band"], []).append(i)
    return dict(sorted(out.items()))


# ------------------------------------------------------------------------------------------------------- tile pieces
def smooth_weight(w: np.ndarray, block: int, fill: bool = False, hole_max_area: int = 5000) -> np.ndarray:
    """Block-median of the positive weights, bilinearly expanded; zero where ``w`` is zero (no coverage) unless
    ``fill``: then masked holes (islands < ``hole_max_area`` px, e.g. saturated cores) carry the local weight (used for
    the noise of apertures on them); outside the footprint it stays zero."""

    import warnings

    from scipy import ndimage

    if not block or block <= 1:
        if fill:
            from scipy.ndimage import grey_dilation

            return np.where(w > 0, w, np.where(holes_of(w <= 0, hole_max_area), grey_dilation(w, size=9), 0.0)).astype(np.float32)
        return w
    ny, nx = w.shape
    by, bx = -(-ny // block), -(-nx // block)
    pad = np.zeros((by * block, bx * block), np.float32)
    pad[:ny, :nx] = w
    blk = pad.reshape(by, block, bx, block).transpose(0, 2, 1, 3).reshape(by, bx, block * block)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.where(blk > 0, blk, np.nan), axis=2)
    filled = np.isfinite(med)
    if not filled.any():
        return np.zeros_like(w)
    if not filled.all():                                  # empty blocks take the nearest filled block (edges only)
        idx = ndimage.distance_transform_edt(~filled, return_distances=False, return_indices=True)
        med = med[tuple(idx)]
    # block centres -> pixel grid (bilinear)
    yy = (np.arange(ny) + 0.5) / block - 0.5
    xx = (np.arange(nx) + 0.5) / block - 0.5
    sm = ndimage.map_coordinates(med.astype(np.float32), np.meshgrid(yy, xx, indexing="ij"), order=1, mode="nearest")
    if fill:
        return np.where((w > 0) | holes_of(w <= 0, hole_max_area), sm, 0.0).astype(np.float32)
    return np.where(w > 0, sm, 0.0).astype(np.float32)


def robust_sigma(v: np.ndarray, n_iter: int = 3, clip: float = 3.0) -> float:
    v = v[np.isfinite(v)]
    if v.size < 50:
        return np.nan
    med, sig = np.median(v), 1.4826 * np.median(np.abs(v - np.median(v)))
    for _ in range(n_iter):
        k = np.abs(v - med) < clip * sig
        med, sig = np.median(v[k]), 1.4826 * np.median(np.abs(v[k] - np.median(v[k])))
    return float(sig)


def read_band(infos: list, ys: slice, xs: slice, block: int) -> tuple:
    """``(data, weight, scale, weight_filled)`` of one band on a box: its mosaics in uJy/px, combined inverse-variance
    with smoothed weights, the weight rescaled so that data x sqrt(weight) has unit rms on the sky (``scale`` = that rms
    before); ``weight_filled`` the same weight with masked holes filled (for the noise of apertures on them)."""

    import asdf

    num = den = denf = None
    for info in infos:
        with asdf.open(info["path"], lazy_load=True, memmap=True) as af:
            d = np.array(af["data"][ys, xs], np.float32) * info["to_ujy"]
            w = np.array(af["weight"][ys, xs], np.float32) / info["to_ujy"] ** 2
        w = np.where(np.isfinite(d) & np.isfinite(w) & (w > 0), w, 0.0).astype(np.float32)
        wf = smooth_weight(w, block, fill=True)
        w = np.where(w > 0, wf, 0.0).astype(np.float32) if block and block > 1 else w
        d = np.where(w > 0, np.nan_to_num(d), 0.0)
        num = w * d if num is None else num + w * d
        den = w if den is None else den + w
        denf = wf if denf is None else denf + wf
    with np.errstate(invalid="ignore", divide="ignore"):
        data = np.where(den > 0, num / den, 0.0).astype(np.float32)
    z = (data * np.sqrt(den))[::3, ::3][(den[::3, ::3] > 0)]
    s = robust_sigma(z)
    if np.isfinite(s) and s > 0:
        den, denf = den / s ** 2, denf / s ** 2
    return data, den.astype(np.float32), s, denf.astype(np.float32)


def detection_image(data: dict, weight: dict, bands: list, band_weights: dict, combine: str = "ivar"):
    """``(det, noise, meas)``: the detection image, its 1-sigma noise per pixel (None for chi2: SEP measures it) and
    the measurement image (always the inverse-variance stack, uJy/px)."""

    shape = next(iter(data.values())).shape
    wsum = np.zeros(shape, np.float64)
    w2 = np.zeros(shape, np.float64)
    num = np.zeros(shape, np.float64)
    snr = np.zeros(shape, np.float64)
    c2 = np.zeros(shape, np.float64)
    nb = np.zeros(shape, np.float64)
    for b in bands:
        f = float(band_weights.get(b, band_weights.get(b.upper(), 1.0)))
        if f <= 0:
            continue
        W, D = weight[b].astype(np.float64), data[b].astype(np.float64)
        wsum += f * W
        w2 += f * f * W
        num += f * W * D
        s = D * np.sqrt(W)
        snr += f * s
        c2 += f * s * s
        nb += f * f * (W > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        meas = np.where(wsum > 0, num / wsum, 0.0)
        noise_i = np.where(wsum > 0, np.sqrt(w2) / wsum, np.inf)
        if combine == "snr":
            det, noise = np.where(nb > 0, snr / np.sqrt(nb), 0.0), np.where(nb > 0, 1.0, np.inf)
        elif combine == "chi2":
            det, noise = np.where(nb > 0, np.sqrt(c2), 0.0), None
        else:
            det, noise = meas, noise_i
    return (det.astype(np.float32), None if noise is None else noise.astype(np.float32), meas.astype(np.float32),
            noise_i.astype(np.float32))


def _gaussian_kernel(fwhm: float, size: int) -> np.ndarray:
    from .catalog import _gaussian_kernel as g

    return g(fwhm, size)


def holes_of(bad: np.ndarray, max_area: int) -> np.ndarray:
    """Masked islands smaller than ``max_area`` px (saturated / masked cores inside the coverage)."""

    from scipy import ndimage

    lab, n = ndimage.label(bad)
    if n == 0:
        return np.zeros_like(bad)
    area = np.bincount(lab.ravel(), minlength=n + 1)
    small = area < int(max_area)
    small[0] = False
    return small[lab]


def _sep_shapes(sep, meas, x, y, a, b, theta, bad, seg, ids, cfg):
    """Kron radius, Kron ellipse (A, B), Kron flux on ``meas`` and r50 at (x, y)."""

    kr, _ = sep.kron_radius(meas, x, y, a, b, theta, 6.0, mask=bad, segmap=seg, seg_id=ids)
    kr = np.asarray(kr, float)
    R = np.maximum(float(cfg["kron_factor"]) * np.where(np.isfinite(kr), kr, 0.0), float(cfg["kron_min"]))
    A, B = R * a, R * b
    big = A > float(cfg["kron_max"])
    B = np.where(big, B * float(cfg["kron_max"]) / np.where(A > 0, A, 1.0), B)
    A = np.where(big, float(cfg["kron_max"]), A)
    f, _, _ = sep.sum_ellipse(meas, x, y, A, B, theta, 1.0, mask=bad, segmap=seg, seg_id=ids, subpix=5)
    f = np.asarray(f, float)
    rmax = np.maximum(A, 4.0)
    r50, _ = sep.flux_radius(meas, x, y, rmax, 0.5, normflux=np.where(f > 0, f, np.nan), mask=bad, segmap=seg,
                             seg_id=ids, subpix=5)
    return kr, A, B, f, np.asarray(r50, float)


def random_aperture_sigma(img, ok, radii, n, rng, sig_pix):
    """Normalised blank-sky noise per radius: NMAD of random aperture sums / median local pixel sigma."""

    import sep

    ny, nx = img.shape
    rmax = max(radii) + 1
    ys = rng.uniform(rmax, ny - rmax, 4 * n)
    xs = rng.uniform(rmax, nx - rmax, 4 * n)
    clean = np.ascontiguousarray((~ok).astype(np.float32))
    bad, _, _ = sep.sum_circle(clean, xs, ys, rmax, subpix=1)
    keep = np.asarray(bad) == 0
    xs, ys = xs[keep][:n], ys[keep][:n]
    out = {}
    if len(xs) < 30:
        return out, 0
    sp = np.nanmedian(sig_pix[ys.astype(int), xs.astype(int)])
    for r in radii:
        f, _, _ = sep.sum_circle(img, xs, ys, float(r), subpix=5)
        out[float(r)] = robust_sigma(np.asarray(f, float), n_iter=2) / sp
    return out, int(len(xs))


def _hot_mode(sep, O: dict, seg, det, meas, data, weight, noise, cov, bad, kernel, cfg, star_xy=None):
    """Second ("hot") detection pass inside giant segments (bright-star halos / spikes, large envelopes), whose compact
    neighbours the cold pass keeps in one segment.  Giant = isophotal area >= ``hot_min_area`` px.  The detection image
    minus a fine background (``hot_box`` px mesh; the other segments and the giants' cores masked) is extracted again
    inside the giant segments with the cold settings; a hot source is kept when it is compact (b/a >= ``hot_min_axis_ratio``,
    which drops spike pieces), at least ``hot_min_dist`` px (and 3 isophotal a) from its giant's centre and above the cold
    threshold.  Its pixels leave the giant's segment.  Returns ``(objects, seg, hot_images)``: ``hot_images`` = the
    measurement image and every band with the same fine background removed (their photometry)."""

    from scipy import ndimage

    # giants = large segments of STARS (point-like cores: peak / isophotal flux >= hot_min_concentration, or a masked
    # saturated core); large galaxies are left alone (their clumps and arms are not neighbours)
    with np.errstate(invalid="ignore", divide="ignore"):
        conc = O["peak"] / O["flux"]
    holec = np.asarray(sep.sum_circle(np.ascontiguousarray(bad.astype(np.float32)), O["x"], O["y"], 3.0, subpix=1)[0]) > 0
    starg = np.zeros(len(O["x"]), bool)
    if star_xy is not None and len(star_xy):      # giants holding a listed bright star (hot_star_catalog)
        sx, sy = np.round(star_xy[:, 0]).astype(int), np.round(star_xy[:, 1]).astype(int)
        inn = (sx >= 0) & (sy >= 0) & (sx < seg.shape[1]) & (sy < seg.shape[0])
        lab = seg[sy[inn], sx[inn]]
        lab = lab[(lab > 0) & (lab <= len(starg))]
        starg[lab - 1] = True
    giant = (O["npix"] >= float(cfg.get("hot_min_area", 1500))) & ((conc >= float(cfg.get("hot_min_concentration", 0.06))) | holec | starg)
    if not giant.any():
        return O, seg, None
    n = len(O["x"])
    gid = np.flatnonzero(giant) + 1
    gmask = np.isin(seg, gid)
    m = ndimage.binary_dilation((seg > 0) & ~gmask, iterations=2)
    cap = float(cfg.get("detect_background_cap", 6.0))
    ga = np.clip(O["a"][giant], 1.0, cap)
    gb = np.minimum(np.clip(O["b"][giant], 1.0, cap), ga)
    gcore = np.zeros(seg.shape, bool)
    sep.mask_ellipse(gcore, O["x"][giant], O["y"][giant], ga, gb, np.clip(O["theta"][giant], -np.pi / 2, np.pi / 2), r=3.0)
    m |= gcore
    hb = int(cfg["hot_box"])
    msk = bad | m

    from scipy import ndimage as ndi

    gl = np.flatnonzero(giant)
    sl = ndi.find_objects(seg)

    def sub(img, badm):
        """img minus each giant's azimuthal median profile (inside its segment; halos and rings are point-symmetric),
        then minus a fine mesh background (other segments and the giants' cores masked)."""
        img = np.array(np.where(badm, 0.0, img), dtype=np.float32)
        for j in gl:
            box = sl[j]
            if box is None:
                continue
            ys, xs = np.mgrid[box[0], box[1]]
            inn = (seg[box] == j + 1) & ~badm[box]
            if inn.sum() < 50:
                continue
            r = np.hypot(xs - O["x"][j], ys - O["y"][j])[inn]
            v = img[box][inn]
            rb = np.floor(r).astype(int)
            order = np.argsort(rb, kind="stable")
            rb, v = rb[order], v[order]
            edges = np.flatnonzero(np.diff(rb)) + 1
            prof_r = rb[np.r_[0, edges]]
            prof = np.array([np.median(c) for c in np.split(v, edges)])
            rr = np.hypot(xs - O["x"][j], ys - O["y"][j])
            model = np.interp(rr, prof_r + 0.5, prof)
            blk = img[box]
            blk[inn] -= model[inn]
        img = np.ascontiguousarray(img)
        return (img - sep.Background(img, mask=badm | m, bw=hb, bh=hb, fw=3, fh=3).back()).astype(np.float32)

    hd = sub(det, bad)
    err = np.ascontiguousarray(np.where(cov, noise, 1.0), dtype=np.float32)
    ho, hs = sep.extract(hd, float(cfg.get("hot_threshold_sigma") or cfg["threshold_sigma"]), err=err, mask=bad | ~gmask | gcore, minarea=int(cfg["npixels"]),
                         filter_kernel=kernel, filter_type="matched", deblend_nthresh=int(cfg["deblend_nthresh"]),
                         deblend_cont=float(cfg["deblend_cont"]), clean=bool(cfg["clean"]),
                         clean_param=float(cfg["clean_param"]), segmentation_map=True)
    if not len(ho):
        return O, seg, None
    hx, hy = np.asarray(ho["x"], float), np.asarray(ho["y"], float)
    ix = np.clip(np.round(hx).astype(int), 0, seg.shape[1] - 1)
    iy = np.clip(np.round(hy).astype(int), 0, seg.shape[0] - 1)
    parent = seg[iy, ix]
    ok = np.isin(parent, gid)
    pj = np.clip(parent - 1, 0, n - 1)
    dist = np.hypot(hx - O["x"][pj], hy - O["y"][pj])
    ok &= dist >= np.maximum(float(cfg.get("hot_min_dist", 8.0)), float(cfg.get("hot_min_dist_a", 1.0)) * O["a"][pj])
    ok &= np.asarray(ho["b"], float) >= float(cfg.get("hot_min_axis_ratio", 0.4)) * np.asarray(ho["a"], float)
    ok &= np.asarray(ho["npix"]) >= int(cfg["npixels"])
    mm = float(cfg.get("hot_mirror_max", 0.5) or 0)
    if mm > 0 and ok.any():
        # a giant's halo, rings and diffraction spikes are point-symmetric about its centre (every roll): a feature with
        # the same light at the mirror position is the giant's own structure, not a neighbour
        mx, my = 2 * O["x"][pj] - hx, 2 * O["y"][pj] - hy
        inside = (mx > 3) & (mx < hd.shape[1] - 4) & (my > 3) & (my < hd.shape[0] - 4)
        fc = np.asarray(sep.sum_circle(hd, hx, hy, 2.0, mask=bad, subpix=5)[0], float)
        fm = np.full(len(hx), -np.inf)
        if inside.any():
            fm[inside] = sep.sum_circle(hd, mx[inside], my[inside], 2.0, mask=bad, subpix=5)[0]
        ok &= ~(fm >= mm * fc)
    keep = np.flatnonzero(ok)
    if not len(keep):
        return O, seg, None
    seg = seg.copy()
    for j, hk in enumerate(keep):
        seg[(hs == hk + 1) & gmask] = n + 1 + j
    O = {c: np.r_[O[c], np.asarray(ho[c], O[c].dtype)[keep]] for c in ("x", "y", "a", "b", "theta", "npix", "peak", "flux", "flag")}
    O["hot"] = np.r_[np.zeros(n, bool), np.ones(len(keep), bool)]
    hot_imgs = {"DET": sub(meas, bad)}
    for b, d in data.items():
        hot_imgs[b] = sub(d, ~(weight[b] > 0))
    return O, np.ascontiguousarray(seg, dtype=np.int32), hot_imgs


def _tile_worker(task: dict) -> dict:
    import sep
    from scipy import ndimage
    from scipy.spatial import cKDTree

    cfg = task["cfg"]
    (y0, y1, x0, x1), (ya, yb, xa, xb) = task["core"], task["pad"]
    ys, xs = slice(ya, yb), slice(xa, xb)
    sep.set_extract_pixstack(int(5e7))
    sep.set_sub_object_limit(int(cfg.get("sub_object_limit", 4096)))
    data, weight, scale, wfill = {}, {}, {}, {}
    for b, infos in task["bands"].items():
        data[b], weight[b], scale[b], wfill[b] = read_band(infos, ys, xs, int(cfg["weight_smooth"]))
    det_bands = [b for b in task["det_bands"] if b in data]
    if cfg.get("negative_test"):                        # validation: detect on the negated images (false-positive rate)
        data = {b: -v for b, v in data.items()}
    det, noise, meas, noise_meas = detection_image(data, weight, det_bands, dict(cfg.get("band_weights") or {}),
                                                   str(cfg["combine"]))
    cov = np.zeros(det.shape, bool)
    for b in det_bands:
        cov |= weight[b] > 0
    bad = ~cov
    holes = holes_of(bad, int(cfg["hole_max_area"]))
    res = {"tile": task["index"], "n": 0}
    if cov.sum() < 1000:
        return res
    kernel = _gaussian_kernel(float(cfg["kernel_fwhm"]), int(cfg["kernel_size"]))
    bbox = int(cfg.get("background_box") or 0)
    if bbox > 0 and noise is not None:
        # local background: the deep stack shows the per-exposure sky residuals of every band (a 0.1-sigma pedestal per
        # band joins whole regions into one segment). Sources (5 sigma, grown ellipses) masked, SEP mesh per band.
        d0 = np.ascontiguousarray(det, dtype=np.float32)
        e0 = np.ascontiguousarray(np.where(cov, noise, 1.0), dtype=np.float32)
        b0 = sep.Background(d0, mask=bad, bw=bbox, bh=bbox, fw=3, fh=3)
        o1, s1 = sep.extract(d0 - b0.back(), float(cfg.get("background_mask_sigma", 5.0)), err=e0, mask=bad, minarea=5,
                             filter_kernel=kernel, deblend_cont=1.0, segmentation_map=True)
        smask = ndimage.binary_dilation(s1 > 0, iterations=3)
        if len(o1):
            sep.mask_ellipse(smask, o1["x"], o1["y"], np.maximum(o1["a"], 1.0), np.maximum(np.minimum(o1["b"], o1["a"]), 1.0),
                             np.clip(o1["theta"], -np.pi / 2, np.pi / 2), r=float(cfg.get("background_mask_scale", 6.0)))
        res["bkg_masked_frac"] = float(smask[cov].mean())
        for b in data:
            cb = weight[b] > 0
            if cb.sum() < 1000:
                continue
            img = np.ascontiguousarray(np.where(cb, data[b], 0.0), dtype=np.float32)
            bk = sep.Background(img, mask=~cb | smask, bw=bbox, bh=bbox, fw=3, fh=3)
            data[b] = np.where(cb, img - bk.back(), 0.0).astype(np.float32)
        det, noise, meas, noise_meas = detection_image(data, weight, det_bands, dict(cfg.get("band_weights") or {}),
                                                       str(cfg["combine"]))
        dbox = int(cfg.get("detect_background_box") or 0)
        if dbox > 0:
            # detection only: a finer background with only the cores masked (a.b capped) takes out bright-star halos and
            # large envelopes, which otherwise hold their compact neighbours in one segment; photometry keeps the
            # gentle background above
            cm = np.zeros(s1.shape, bool)
            cap = float(cfg.get("detect_background_cap", 6.0))
            if len(o1):
                aa = np.clip(o1["a"], 1.0, cap)
                bb = np.clip(np.minimum(o1["b"], o1["a"]), 1.0, cap)
                bb = np.minimum(bb, aa)
                sep.mask_ellipse(cm, o1["x"], o1["y"], aa, bb, np.clip(o1["theta"], -np.pi / 2, np.pi / 2), r=3.0)
            dd = np.ascontiguousarray(np.where(cov, det, 0.0), dtype=np.float32)
            det = (dd - sep.Background(dd, mask=bad | cm, bw=dbox, bh=dbox, fw=3, fh=3).back()).astype(np.float32)
    detc = np.ascontiguousarray(det, dtype=np.float32)
    kw = dict(minarea=int(cfg["npixels"]), filter_kernel=kernel, filter_type="matched",
              deblend_nthresh=int(cfg["deblend_nthresh"]), deblend_cont=float(cfg["deblend_cont"]),
              clean=bool(cfg["clean"]), clean_param=float(cfg["clean_param"]), segmentation_map=True, mask=bad)
    if noise is None:
        bk = sep.Background(detc, mask=bad, bw=128, bh=128, fw=3, fh=3)
        objs, seg = sep.extract(detc - bk.back(), float(cfg["threshold_sigma"]), err=bk.rms(), **kw)
    else:
        objs, seg = sep.extract(detc, float(cfg["threshold_sigma"]),
                                err=np.ascontiguousarray(np.where(cov, noise, 1.0), dtype=np.float32), **kw)
    seg = np.ascontiguousarray(seg, dtype=np.int32)
    n = len(objs)
    if n == 0:
        return res
    O = {c: np.asarray(objs[c], float) for c in ("x", "y", "a", "b", "theta", "npix", "peak", "flux")}
    O["flag"] = np.asarray(objs["flag"], int)
    measc = np.ascontiguousarray(meas, dtype=np.float32)
    hot_imgs = None
    if int(cfg.get("hot_box") or 0) > 0 and noise is not None:
        sxy = None
        if cfg.get("_hot_star_xy") is not None:
            sxy = np.asarray(cfg["_hot_star_xy"], float).reshape(-1, 2) - np.array([xa, ya], float)
        O, seg, hot_imgs = _hot_mode(sep, O, seg, detc, measc, data, weight, noise, cov, bad, kernel, cfg, star_xy=sxy)
    n = len(O["x"])
    hot = O.get("hot", np.zeros(n, bool))
    ids = np.arange(1, n + 1, dtype=np.int32)
    xb_, yb_ = O["x"], O["y"]
    a = np.maximum(np.nan_to_num(O["a"], nan=0.3), 0.3)
    b_ = np.clip(np.nan_to_num(O["b"], nan=0.3), 0.3, a)
    th = np.clip(np.nan_to_num(O["theta"], nan=0.0), -np.pi / 2, np.pi / 2)

    def shapes(xx, yy):
        """_sep_shapes for all objects, hot-mode ones on the hot-subtracted measurement image."""
        out = [np.array(v, float) for v in _sep_shapes(sep, measc, xx, yy, a, b_, th, bad, seg, ids, cfg)]
        if hot.any():
            h = np.flatnonzero(hot)
            for o_, v in zip(out, _sep_shapes(sep, hot_imgs["DET"], xx[h], yy[h], a[h], b_[h], th[h], bad, seg, ids[h], cfg)):
                o_[h] = v
        return out

    _, _, _, f0, r50 = shapes(xb_, yb_)
    sig = 2.0 * np.where(np.isfinite(r50) & (r50 > 0), r50, 1.0) / 2.35
    xw, yw, wfl = sep.winpos(measc, xb_, yb_, sig, mask=bad)
    xw, yw, wfl = np.array(xw, float), np.array(yw, float), np.array(wfl)
    if hot.any():
        h = np.flatnonzero(hot)
        hx, hy, hf = sep.winpos(hot_imgs["DET"], xb_[h], yb_[h], sig[h], mask=bad)
        xw[h], yw[h], wfl[h] = hx, hy, hf
    shift = np.hypot(xw - xb_, yw - yb_)
    win_ok = (np.asarray(wfl) == 0) & np.isfinite(shift) & (shift < np.maximum(float(cfg["win_max_shift"]),
                                                                                np.nan_to_num(r50, nan=0.0)))
    x = np.where(win_ok, xw, xb_)
    y = np.where(win_ok, yw, yb_)
    # core objects only (centroid inside the tile's core)
    gx, gy = x + xa, y + ya
    core = (gx >= x0 - 0.5) & (gx < x1 - 0.5) & (gy >= y0 - 0.5) & (gy < y1 - 0.5)
    kr, A, B, fk_det, r50 = shapes(x, y)
    k = np.flatnonzero(core)
    res.update(n=len(k), x=gx[k], y=gy[k], xbary=xb_[k] + xa, ybary=yb_[k] + ya, a=a[k], b=b_[k], theta=th[k],
               kron_radius=kr[k], A=A[k], B=B[k], flux_radius=r50[k], area=O["npix"][k],
               peak=O["peak"][k], flag=O["flag"][k], win_ok=win_ok[k], hot=hot[k],
               shift_win=shift[k], label=task["index"] * (1 << 20) + ids[k])
    # masked (saturated) cores and coverage-truncated apertures
    holef = np.ascontiguousarray(holes.astype(np.float32))
    hc, _, _ = sep.sum_circle(holef, x[k], y[k], 2.5, subpix=1)
    hk, _, _ = sep.sum_ellipse(holef, x[k], y[k], A[k], B[k], th[k], 1.0, subpix=1)
    res["sat_core"] = np.asarray(hc) > 0
    res["sat_npix"] = np.asarray(hk, float)
    # photometry: the stack ("DET") and every band
    bands = ["DET"] + list(data)
    # per-pixel noise for the photometry errors from the hole-filled weights (a masked core keeps its local noise)
    bw = dict(cfg.get("band_weights") or {})
    wsf = sum(float(bw.get(b, 1.0)) * wfill[b] for b in det_bands)
    w2f = sum(float(bw.get(b, 1.0)) ** 2 * wfill[b] for b in det_bands)
    with np.errstate(divide="ignore", invalid="ignore"):
        imgs = {"DET": (measc, np.where(wsf > 0, np.sqrt(w2f) / wsf, np.inf), ~cov)}
        for bb in data:
            cb = weight[bb] > 0
            imgs[bb] = (np.ascontiguousarray(data[bb]), np.where(wfill[bb] > 0, 1.0 / np.sqrt(wfill[bb]), np.inf), ~cb)
    r_ap = float(cfg["r_ap"])
    xi = np.clip(np.round(x[k]).astype(int), 0, det.shape[1] - 1)
    yi = np.clip(np.round(y[k]).astype(int), 0, det.shape[0] - 1)
    rng = np.random.default_rng(1000 + int(task["index"]))
    segbig = ndimage.binary_dilation(seg > 0, iterations=5)
    res["phot"], res["random"] = {}, {}
    for bb in bands:
        img, sigpix, badb = imgs[bb]
        badf = np.ascontiguousarray(badb.astype(np.float32))
        fa, _, _ = sep.sum_circle(img, x[k], y[k], r_ap, mask=badb, subpix=5)
        ea, _, _ = sep.sum_circle(badf, x[k], y[k], r_ap, subpix=5)
        fk, _, fl = sep.sum_ellipse(img, x[k], y[k], A[k], B[k], th[k], 1.0, mask=badb, segmap=seg, seg_id=ids[k], subpix=5)
        ek, _, _ = sep.sum_ellipse(badf, x[k], y[k], A[k], B[k], th[k], 1.0, subpix=5)
        area_k = np.pi * A[k] * B[k]
        fa, fk = np.array(fa, float), np.array(fk, float)
        kh = np.flatnonzero(hot[k])
        if len(kh) and hot_imgs is not None and bb in hot_imgs:
            # hot-mode sources sit on a bright neighbour's halo: their photometry on the halo-subtracted image
            hi = hot_imgs[bb]
            fa[kh] = sep.sum_circle(hi, x[k][kh], y[k][kh], r_ap, mask=badb, subpix=5)[0]
            fk[kh] = sep.sum_ellipse(hi, x[k][kh], y[k][kh], A[k][kh], B[k][kh], th[k][kh], 1.0, mask=badb, segmap=seg,
                                     seg_id=ids[k][kh], subpix=5)[0]
        res["phot"][bb] = {"f_ap": fa, "empty_ap": np.asarray(ea, float) / (np.pi * r_ap ** 2),
                           "f_kron": fk, "empty_kron": np.asarray(ek, float) / area_k,
                           "kron_trunc": (np.asarray(fl) & sep.APER_TRUNC) > 0, "sig_pix": sigpix[yi, xi].astype(float)}
        ok = ~badb & ~segbig
        sig_norm, nr = random_aperture_sigma(img, ok, [float(r) for r in cfg["random_radii"]], int(cfg["n_random"]), rng,
                                             np.where(np.isfinite(sigpix), sigpix, np.nan))
        res["random"][bb] = {"sigma": sig_norm, "n": nr}
    # curve-of-growth candidates: bright, unblended, isolated (no other segment within r_total + 2), no masked core
    rt = float(cfg["r_total"])
    radii = [float(r) for r in cfg["cog_radii"]]
    rough = res["phot"]["DET"]["f_kron"] / (res["phot"]["DET"]["sig_pix"] * np.sqrt(np.pi * A[k] * B[k]))
    cand = np.flatnonzero((rough > float(cfg["cog_min_snr"])) & ((res["flag"] & 1) == 0) & ~res["sat_core"] & ~hot[k]
                          & (res["sat_npix"] == 0) & (r50[k] > 0) & (r50[k] < 4.0))
    sky_in, sky_out = (float(v) for v in cfg["cog_sky"])
    if len(cand):
        allxy = np.c_[x, y]
        tree = cKDTree(allxy)
        keep = []
        for j in cand:
            near = tree.query_ball_point(allxy[k[j]], rt + 2)
            if len(near) > 1:
                continue
            cx, cy = int(round(x[k[j]])), int(round(y[k[j]]))
            R = int(sky_out) + 1
            if not (R <= cx < det.shape[1] - R and R <= cy < det.shape[0] - R):
                continue
            st = seg[cy - R:cy + R + 1, cx - R:cx + R + 1]
            yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
            rr = np.hypot(xx, yy)
            if np.any((st != 0) & (st != ids[k[j]]) & (rr <= rt + 2)) or bad[cy - R:cy + R + 1, cx - R:cx + R + 1][rr <= rt + 2].any():
                continue
            keep.append(j)
        cand = np.asarray(keep, int)
    res["cog"] = {"idx": cand, "r50": r50[k][cand] if len(cand) else np.zeros(0), "radii": radii, "f": {}}
    if len(cand):
        cx, cy = x[k][cand], y[k][cand]
        for bb in bands:
            img, _, badb = imgs[bb]
            R = int(sky_out) + 1
            sky = np.full(len(cand), np.nan)
            for t, (u, v) in enumerate(zip(cx, cy)):
                iu, iv = int(round(u)), int(round(v))
                st = img[iv - R:iv + R + 1, iu - R:iu + R + 1]
                ss = seg[iv - R:iv + R + 1, iu - R:iu + R + 1]
                bs = badb[iv - R:iv + R + 1, iu - R:iu + R + 1]
                yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
                rr = np.hypot(xx + iu - u, yy + iv - v)
                m = (rr >= sky_in) & (rr <= sky_out) & (ss == 0) & ~bs
                if m.sum() > 50:
                    sky[t] = np.median(st[m])
            fr = np.zeros((len(cand), len(radii)))
            for i, r in enumerate(radii):
                f, _, _ = sep.sum_circle(img, cx, cy, r, mask=badb, subpix=5)
                fr[:, i] = np.asarray(f, float) - sky * np.pi * r * r
            res["cog"]["f"][bb] = fr
    # thumbnails (segmentation-masked) from the thumbnail band
    tb = str(cfg.get("thumb_band") or cfg.get("norm_band") or "DET").upper()
    timg = imgs[tb][0] if tb in imgs else measc
    slices = ndimage.find_objects(seg)
    th_rows, th_data = [], []
    for j, kk in enumerate(k):
        sl = slices[kk] if kk < len(slices) else None
        if sl is None:
            continue
        sy, sx = slice(max(sl[0].start - 1, 0), sl[0].stop + 1), slice(max(sl[1].start - 1, 0), sl[1].stop + 1)
        src_img = hot_imgs[tb] if (hot[kk] and hot_imgs is not None and tb in hot_imgs) else timg
        cut = np.where(seg[sy, sx] == ids[kk], src_img[sy, sx], 0.0).clip(0.0).astype(np.float32)
        th_rows.append((j, sx.start + xa, sy.start + ya, cut.shape[0], cut.shape[1]))
        th_data.append(cut.ravel())
    res["thumbs"] = (np.array(th_rows, float).reshape(-1, 5), th_data)
    res["scale"] = scale
    # segmentation (core pixels; labels of objects kept by this tile only) + detection image into the shared maps
    sub = (slice(y0 - ya, y1 - ya), slice(x0 - xa, x1 - xa))
    sc = seg[sub]
    keep_lab = np.zeros(n + 1, np.int32)
    keep_lab[ids[k]] = task["index"] * (1 << 20) + ids[k]
    if task.get("seg_path"):
        mm = np.load(task["seg_path"], mmap_mode="r+")
        mm[y0:y1, x0:x1] = keep_lab[sc]
        mm.flush()
        del mm
    if task.get("det_path"):
        mm = np.load(task["det_path"], mmap_mode="r+")
        mm[0, y0:y1, x0:x1] = meas[sub]
        mm[1, y0:y1, x0:x1] = np.where(cov[sub], noise_meas[sub], 0.0)
        mm.flush()
        del mm
    return res


# --------------------------------------------------------------------------------------------------- global models
def noise_model(randoms: list) -> dict:
    """``{radius: normalised sigma}``: weighted median over the tiles."""

    acc: dict = {}
    for rd in randoms:
        for r, s in rd["sigma"].items():
            if np.isfinite(s):
                acc.setdefault(float(r), []).append((s, rd["n"]))
    return {r: float(np.average([s for s, _ in v], weights=[n for _, n in v])) for r, v in sorted(acc.items())}


def sigma_of_area(model: dict, area) -> np.ndarray:
    """Normalised aperture noise for apertures of ``area`` px (log-log interpolation in sqrt(area), extrapolated with
    the outermost slope)."""

    r = np.array(sorted(model))
    s = np.array([model[v] for v in r])
    lx, ly = np.log(np.sqrt(np.pi) * r), np.log(s)
    q = np.log(np.sqrt(np.clip(np.asarray(area, float), 1e-3, None)))
    out = np.interp(q, lx, ly)
    if len(lx) >= 2:
        hi = q > lx[-1]
        slope = (ly[-1] - ly[-2]) / (lx[-1] - lx[-2])
        out = np.where(hi, ly[-1] + slope * (q - lx[-1]), out)
        lo = q < lx[0]
        slope0 = (ly[1] - ly[0]) / (lx[1] - lx[0])
        out = np.where(lo, ly[0] + slope0 * (q - lx[0]), out)
    return np.exp(out)


def curve_of_growth(r50: np.ndarray, f: np.ndarray, radii: list, r_ap: float, r_total: float) -> dict:
    """Point-source curve of growth from candidate stars: stellar locus = mode of r50 (+-12 %); ``g(r) = f(r) / f(r_ap)``
    median over the stars.  Returns ``{n, r50_locus, radii, g, apcor}`` with ``apcor = g(r_total)``."""

    radii = np.asarray(radii, float)
    out = {"n": 0, "r50_locus": np.nan, "radii": radii.tolist(), "g": [np.nan] * len(radii), "apcor": np.nan}
    if f is None or not len(r50):
        return out
    ok = (r50 > 0.5) & (r50 < 4.0)
    if ok.sum() < 5:
        return out
    h, e = np.histogram(r50[ok], bins=35, range=(0.5, 4.0))
    mode = 0.5 * (e[np.argmax(h)] + e[np.argmax(h) + 1])
    i_ap = int(np.argmin(np.abs(radii - r_ap)))
    i_t = int(np.argmin(np.abs(radii - r_total)))
    star = ok & (np.abs(r50 - mode) < 0.12 * mode) & (f[:, i_ap] > 0) & np.all(np.isfinite(f), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        star &= (f[:, i_t] / f[:, i_ap] > 1.0) & (f[:, i_t] / f[:, i_ap] < 3.0)
    if star.sum() < 3:
        return {**out, "r50_locus": float(mode), "n": int(star.sum())}
    g = np.median(f[star] / f[star, i_ap][:, None], axis=0)
    return {"n": int(star.sum()), "r50_locus": float(mode), "radii": radii.tolist(), "g": g.tolist(), "apcor": float(g[i_t])}


def c_of_r(cog: dict, r, r_total: float) -> np.ndarray:
    """Point-source Kron-to-total correction ``c(r) = g(r_total) / g(r)`` (log-log interpolation; 1 at and beyond
    ``r_total``; the smallest radius's value below it)."""

    radii = np.asarray(cog["radii"], float)
    g = np.asarray(cog["g"], float)
    rr = np.asarray(r, float)
    if not np.isfinite(g).all():
        return np.ones_like(rr)
    m = radii <= r_total
    c = float(cog["apcor"]) / g[m]
    out = np.exp(np.interp(np.log(np.clip(np.where(np.isfinite(rr), rr, r_total), 1e-3, None)), np.log(radii[m]), np.log(c)))
    return np.where(rr >= r_total, 1.0, out)


# ------------------------------------------------------------------------------------------------------- ID helpers
def field_tag(ra: float, dec: float) -> str:
    """``J<RA>p<Dec>`` with RA and Dec rounded to integers (``m`` for negative Dec): EDF-N ``J269p65``."""

    r = int(np.round(float(ra))) % 360
    d = int(np.round(float(dec)))
    return f"J{r:d}{'p' if d >= 0 else 'm'}{abs(d):02d}"


def public_names(ids, prefix: str, tag: str) -> list:
    return [f"{prefix}-{tag}-{int(i)}" for i in ids]


def assign_ids(ra, dec, previous: Table | None = None, match_arcsec: float = 0.3) -> np.ndarray:
    """Stable IDs: matched previous sources keep their ID (mutual nearest within ``match_arcsec``); the others are
    numbered after the previous maximum in order of Dec, then RA.  Without ``previous``: 1..N in that order."""

    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    order = np.lexsort((ra, dec))
    ids = np.zeros(len(ra), np.int64)
    start = 1
    if previous is not None and len(previous):
        from astropy.coordinates import SkyCoord
        import astropy.units as u

        c = SkyCoord(ra, dec, unit="deg")
        p = SkyCoord(np.asarray(previous["RA"], float), np.asarray(previous["DEC"], float), unit="deg")
        i, s, _ = c.match_to_catalog_sky(p)
        j, _, _ = p.match_to_catalog_sky(c)
        mutual = (s < match_arcsec * u.arcsec) & (j[i] == np.arange(len(ra)))
        pid = np.asarray(previous["ID"], np.int64)
        ids[mutual] = pid[i[mutual]]
        start = int(pid.max()) + 1
    new = order[ids[order] == 0]
    ids[new] = np.arange(start, start + len(new))
    return ids


def crossmatch_previous(cat: Table, old: Table, tag: str = "v1201", radius_arcsec: float = 0.5, r50_scale: float = 1.0,
                        pixscale: float = 0.1075) -> Table:
    """Adds ``id_<tag>``, ``sep_<tag>`` [arcsec], ``n_<tag>`` to ``cat`` (in place): the nearest previous source within
    ``max(radius, r50_scale x r50)`` and how many previous sources fall in that radius (fragments merged into one deep
    source).  Returns the old -> new table: ``ID_<tag>``, ``ID``, ``sep_arcsec``, ``status`` (``matched``: the deep
    source's nearest previous source; ``merged``: inside a deep source's radius but not its nearest (a fragment or
    neighbour folded into it); ``unmatched``: no deep source within the radius)."""

    from astropy.coordinates import SkyCoord
    import astropy.units as u

    c = SkyCoord(np.asarray(cat["RA"], float), np.asarray(cat["DEC"], float), unit="deg")
    o = SkyCoord(np.asarray(old["RA"], float), np.asarray(old["DEC"], float), unit="deg")
    r50 = np.nan_to_num(np.asarray(cat["flux_radius"], float), nan=0.0) * pixscale
    rad = np.maximum(radius_arcsec, r50_scale * r50)
    oid = np.asarray(old["ID"], np.int64)
    i, s, _ = c.match_to_catalog_sky(o)
    s = s.to_value(u.arcsec)
    hit = s < rad
    cat[f"id_{tag}"] = np.where(hit, oid[i], -1)
    cat[f"sep_{tag}"] = np.where(hit, s, np.nan).astype(np.float32)
    ii, jj, d2, _ = o.search_around_sky(c, float(rad.max()) * u.arcsec)
    inr = d2.to_value(u.arcsec) < rad[ii]
    cat[f"n_{tag}"] = np.bincount(ii[inr], minlength=len(cat)).astype(np.int16)
    # old -> new
    j, s2, _ = o.match_to_catalog_sky(c)
    s2 = s2.to_value(u.arcsec)
    new_id = np.asarray(cat["ID"], np.int64)
    within = s2 < rad[j]
    status = np.where(~within, "unmatched", np.where(np.asarray(cat[f"id_{tag}"])[j] == oid, "matched", "merged"))
    return Table({f"ID_{tag}": oid, "ID": np.where(within, new_id[j], -1), "sep_arcsec": s2.astype(np.float32),
                  "status": status})


# ----------------------------------------------------------------------------------------------------------- driver
def _tiles(shape, tile: int, margin: int, region=None) -> list:
    ny, nx = shape
    xr0, xr1, yr0, yr1 = (0, nx, 0, ny) if region is None else (int(region[0]), int(region[1]), int(region[2]), int(region[3]))
    out = []
    for y0 in range(yr0, yr1, tile):
        for x0 in range(xr0, xr1, tile):
            y1, x1 = min(y0 + tile, yr1), min(x0 + tile, xr1)
            out.append(((y0, y1, x0, x1), (max(y0 - margin, 0), min(y1 + margin, ny), max(x0 - margin, 0), min(x1 + margin, nx))))
    return out


def build_deep_catalog(mosaic_dirs, out_dir, config: dict | None = None, n_workers: int = 1) -> dict:
    """Run the deep detection + forced photometry (module docstring); writes ``deep_catalog.ecsv``,
    ``deep_catalog_thumbs.npz``, ``deep_segmentation.asdf``, ``deep_detection.asdf``, ``deep_photometry.json`` (curves of
    growth, noise models, zero points) into ``out_dir`` (+ ``direct_catalog.ecsv`` / thumbnails with
    ``replace_direct``; + crossmatch / alias tables).  Returns ``{catalog, n, ...}``."""

    import asdf

    from ..parallel import map_workers
    from ..grism.extract2d import local_jacobians

    cfg = {**DEFAULTS, **(config or {})}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dirs = [Path(d) for d in ([mosaic_dirs] if isinstance(mosaic_dirs, (str, Path)) else list(mosaic_dirs))]
    dirs += [Path(d) for d in cfg.get("mosaic_dirs") or []]
    bands = discover_mosaics(dirs, cfg)
    det_bands = [str(b).upper() for b in (cfg.get("detection_bands") or list(bands))]
    ref = next(iter(bands.values()))[0]
    header, shape = ref["header"], ref["shape"]
    tiles = _tiles(shape, int(cfg["tile"]), int(cfg["margin"]), cfg.get("region"))
    if cfg.get("hot_star_catalog"):            # bright stars -> mosaic pixels (giants holding one = star giants, _hot_mode)
        from astropy.table import Table as _T
        from astropy.io import fits as _F
        from astropy.wcs import WCS as _W

        st = _T.read(cfg["hot_star_catalog"])
        ra_c = "ra" if "ra" in st.colnames else "RA"
        de_c = "dec" if "dec" in st.colnames else "DEC"
        keep_s = np.ones(len(st), bool)
        if cfg.get("hot_star_mag_column") and cfg.get("hot_star_max_mag") is not None:
            mg = np.ma.filled(np.ma.asarray(st[cfg["hot_star_mag_column"]]).astype(float), np.nan)
            keep_s = np.isfinite(mg) & (mg <= float(cfg["hot_star_max_mag"]))
        sx_, sy_ = _W(_F.Header(header)).all_world2pix(np.asarray(st[ra_c], float)[keep_s], np.asarray(st[de_c], float)[keep_s], 0)
        ins = (sx_ > -1) & (sy_ > -1) & (sx_ < shape[1]) & (sy_ < shape[0])
        cfg["_hot_star_xy"] = np.c_[sx_[ins], sy_[ins]].tolist()
    seg_path, det_path = out_dir / ".deep_seg.npy", out_dir / ".deep_det.npy"
    # new memory maps are sparse zero files: no explicit initialisation (a 7-14 GB write of dirty pages otherwise)
    if len(tiles) >= (1 << 11):
        raise ValueError("too many tiles for the int32 provisional labels: raise deep_catalog.tile")
    del_ = [p_.unlink() for p_ in (seg_path, det_path) if p_.exists()]
    np.lib.format.open_memmap(seg_path, mode="w+", dtype=np.int32, shape=shape)
    if cfg.get("save_detection", True):
        np.lib.format.open_memmap(det_path, mode="w+", dtype=np.float32, shape=(2,) + tuple(shape))
    tasks = [{"index": i, "core": c, "pad": p, "bands": {b: [{k: v for k, v in m.items() if k != "header"} for m in ms]
                                                           for b, ms in bands.items()},
              "det_bands": det_bands, "cfg": cfg, "seg_path": str(seg_path),
              "det_path": str(det_path) if cfg.get("save_detection", True) else None}
             for i, (c, p) in enumerate(tiles)]
    results = [r for r in map_workers(_tile_worker, tasks, max(1, int(n_workers))) if r.get("n", 0) > 0]
    if not results:
        raise RuntimeError("deep catalogue: no sources detected")
    cat_cols = ("x", "y", "xbary", "ybary", "a", "b", "theta", "kron_radius", "A", "B", "flux_radius", "area", "peak",
                "flag", "win_ok", "hot", "shift_win", "label", "sat_core", "sat_npix")
    col = {c: np.concatenate([r[c] for r in results]) for c in cat_cols}
    N = len(col["x"])
    pbands = ["DET"] + list(bands)
    phot = {b: {k: np.concatenate([r["phot"][b][k] for r in results]) for k in results[0]["phot"][b]} for b in pbands}
    noise = {b: noise_model([r["random"][b] for r in results]) for b in pbands}
    r_ap, r_tot = float(cfg["r_ap"]), float(cfg["r_total"])
    radii = [float(v) for v in cfg["cog_radii"]]
    # curves of growth (stars from all tiles)
    cog_r50 = np.concatenate([r["cog"]["r50"] for r in results])
    cogs = {}
    fallback_cog = json.loads(Path(cfg["cog_file"]).read_text())["cog"] if cfg.get("cog_file") else {}
    for b in pbands:
        fb = [r["cog"]["f"].get(b) for r in results if len(r["cog"]["idx"])]
        f = np.concatenate([v for v in fb if v is not None]) if any(v is not None for v in fb) else None
        cogs[b] = curve_of_growth(cog_r50, f, radii, r_ap, r_tot)
        if cogs[b]["n"] < int(cfg["cog_min_stars"]) and b in fallback_cog:
            # too few stars on this grid (a small region): the band's curve of growth from a previous run
            cogs[b] = {**fallback_cog[b], "n_own": cogs[b]["n"], "from": str(cfg["cog_file"])}
    # fluxes, errors, totals
    area_ap = np.pi * r_ap ** 2
    A, B = col["A"], col["B"]
    kron_rc = np.sqrt(A * B)
    area_k = np.pi * A * B
    out_phot = {}
    for b in pbands:
        p = phot[b]
        sig_ap = sigma_of_area(noise[b], area_ap) * p["sig_pix"] if noise[b] else np.full(N, np.nan)
        sig_k = sigma_of_area(noise[b], area_k) * p["sig_pix"] if noise[b] else np.full(N, np.nan)
        apcor = cogs[b]["apcor"] if np.isfinite(cogs[b]["apcor"]) else np.nan
        mx = float(cfg["kron_max_empty"])
        f_ap = np.where(p["empty_ap"] <= mx, p["f_ap"] / np.clip(1 - p["empty_ap"], 1e-3, None), np.nan) * apcor
        e_ap = np.where(np.isfinite(f_ap), sig_ap * apcor, np.nan)
        emp = p["empty_kron"]
        kok = (emp <= float(cfg["kron_max_empty"])) & ~p["kron_trunc"]
        f_k = np.where(kok, p["f_kron"] / np.clip(1 - emp, 1e-3, None), np.nan)
        e_k = np.where(kok, sig_k, np.nan)
        c = c_of_r(cogs[b], kron_rc, r_tot) if np.isfinite(apcor) else np.full(N, np.nan)
        out_phot[b] = {"f_ap": f_ap, "e_ap": e_ap, "f_kron": f_k, "e_kron": e_k, "f_tot": f_k * c, "e_tot": e_k * c,
                       "kron_edge": emp > 0, "c": c}
    # stack S/N: the Kron flux on the stack over its aperture noise; where the Kron aperture holds masked pixels (saturated
    # cores, coverage edges) the uncorrected sum is used (a lower limit: bright stars must stay in the catalogue)
    pd_ = phot["DET"]
    e_det = sigma_of_area(noise["DET"], area_k) * pd_["sig_pix"] if noise["DET"] else np.full(N, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        snr_stack = np.where(np.isfinite(out_phot["DET"]["f_kron"]), out_phot["DET"]["f_kron"], pd_["f_kron"]) / e_det
    keep = np.isfinite(snr_stack) & (snr_stack >= float(cfg["min_snr"]))
    # ---- table
    from astropy.wcs import WCS
    from astropy.io import fits

    w = WCS(fits.Header(header))
    ra, dec = w.all_pix2world(col["x"], col["y"], 0)
    k = np.flatnonzero(keep)
    t = Table()
    prev = None
    if cfg.get("previous_catalog"):
        prev = Table.read(cfg["previous_catalog"])
    ids = assign_ids(ra[k], dec[k], prev, float(cfg["previous_match_arcsec"]))
    o = np.argsort(ids)
    k = k[o]
    ids = ids[o]
    cra, cdec = w.all_pix2world((shape[1] - 1) / 2.0, (shape[0] - 1) / 2.0, 0)
    tag = cfg.get("field_tag") or field_tag(float(cra), float(cdec))
    t["ID"] = ids
    t["name"] = public_names(ids, str(cfg["id_prefix"]), tag)
    t["RA"], t["DEC"] = ra[k], dec[k]
    t["x"], t["y"] = col["x"][k], col["y"][k]
    t["x_bary"], t["y_bary"] = col["xbary"][k].astype(np.float32), col["ybary"][k].astype(np.float32)
    t["a"], t["b"], t["theta"] = col["a"][k], col["b"][k], col["theta"][k]
    # PA east of north of the major axis (north up, east left grid: +x = west)
    jac = local_jacobians(fits.Header(header), t["x"], t["y"])
    dE = jac[:, 0] * np.cos(t["theta"]) + jac[:, 1] * np.sin(t["theta"])
    dN = jac[:, 2] * np.cos(t["theta"]) + jac[:, 3] * np.sin(t["theta"])
    t["theta_sky"] = ((np.degrees(np.arctan2(dE, dN)) + 90) % 180 - 90).astype(np.float32)
    t["kron_radius"] = col["kron_radius"][k]
    t["kron_a"], t["kron_b"], t["kron_rc"] = A[k].astype(np.float32), B[k].astype(np.float32), kron_rc[k].astype(np.float32)
    t["flux_radius"] = col["flux_radius"][k]
    t["area"], t["peak"], t["flag"] = col["area"][k], col["peak"][k], col["flag"][k]
    t["saturated"] = col["sat_core"][k]
    t["sat_npix"] = col["sat_npix"][k]
    t["snr_stack"] = snr_stack[k].astype(np.float32)
    t["snr"] = t["snr_stack"]
    # bands
    pix = float(np.sqrt(abs(float(header.get("CDELT1", 0)) * float(header.get("CDELT2", 0))))) * 3600 or 0.1075
    zpb = {b: float(ms[0]["zp"] - ms[0]["dz"]) for b, ms in bands.items()}
    nb_cov = np.zeros(len(t), int)
    nb_det = np.zeros(len(t), int)
    for b in bands:
        P = out_phot[b]
        for q in ("ap", "kron", "tot"):
            t[f"f_{q}_{b}"] = P[f"f_{q}"][k].astype(np.float32)
            t[f"e_{q}_{b}"] = P[f"e_{q}"][k].astype(np.float32)
        cov_b = np.isfinite(P["f_ap"][k])
        nb_cov += cov_b
        with np.errstate(invalid="ignore", divide="ignore"):
            nb_det += cov_b & (P["f_ap"][k] / P["e_ap"][k] >= float(cfg["single_band_snr"]))
        # legacy / grism-side names
        bl = b.lower()
        to_e = 10 ** (0.4 * (zpb[b] - 23.9))
        with np.errstate(invalid="ignore", divide="ignore"):
            ft, et = P["f_tot"][k], P["e_tot"][k]
            t[f"mag_{bl}"] = np.where(ft > 0, 23.9 - 2.5 * np.log10(ft), np.nan).astype(np.float32)
            t[f"snr_{bl}"] = (ft / et).astype(np.float32)
            t[f"flux_{bl}"] = (ft * to_e).astype(np.float32)
            fa, ea = P["f_ap"][k], P["e_ap"][k]
            t[f"flux_{bl}_ap"], t[f"fluxerr_{bl}_ap"] = fa.astype(np.float32), ea.astype(np.float32)
            t[f"mag_{bl}_ap"] = np.where(fa > 0, 23.9 - 2.5 * np.log10(fa), np.nan).astype(np.float32)
            t[f"snr_{bl}_ap"] = (fa / ea).astype(np.float32)
    t["n_bands"] = nb_cov.astype(np.int16)
    t["n_bands_det"] = nb_det.astype(np.int16)
    single = (nb_det == 1) & (nb_cov >= 2)
    t["single_band"] = single
    # normalisation band (contamination): total flux in e-/s at its zero point, fallback to the nearest measured band
    nb = str(cfg["norm_band"]).upper()
    order = [nb] + [str(b).upper() for b in cfg.get("norm_fallback") or [] if str(b).upper() != nb]
    order = [b for b in order if b in bands]
    zp_norm = zpb.get(nb, zpb[order[0]] if order else 26.0)
    ftot = np.full(len(t), np.nan)
    etot = np.full(len(t), np.nan)
    used = np.full(len(t), "", dtype="U8")
    for b in order:
        m = ~np.isfinite(ftot) & np.isfinite(out_phot[b]["f_tot"][k]) & (out_phot[b]["f_tot"][k] > 0)
        ftot[m], etot[m], used[m] = out_phot[b]["f_tot"][k][m], out_phot[b]["e_tot"][k][m], b
    m = ~np.isfinite(ftot) & np.isfinite(out_phot["DET"]["f_tot"][k]) & (out_phot["DET"]["f_tot"][k] > 0)
    ftot[m], etot[m], used[m] = out_phot["DET"]["f_tot"][k][m], out_phot["DET"]["e_tot"][k][m], "DET"
    to_e = 10 ** (0.4 * (zp_norm - 23.9))
    t["kron_flux"] = ftot * to_e
    t["kron_fluxerr"] = etot * to_e
    with np.errstate(invalid="ignore", divide="ignore"):
        t["mag_ab"] = np.where(ftot > 0, 23.9 - 2.5 * np.log10(ftot), np.nan)
    t["band"] = used
    t["det_band"] = np.full(len(t), "STACK")
    t["src_exposure"] = np.full(len(t), "stack")
    snr_ok = np.asarray(t["snr_stack"], float) >= float(cfg["confirm_snr"])
    keep_sb = cfg.get("single_band_keep_snr")
    conf = snr_ok & (~single | ((np.asarray(t["snr_stack"], float) >= float(keep_sb)) if keep_sb is not None else False))
    conf &= ~col["hot"][k] | (np.asarray(t["snr_stack"], float) >= float(cfg.get("hot_confirm_snr", 10.0)))
    t["confirmed"] = conf
    t["repeat_confirmed"] = conf
    fl = np.zeros(len(t), np.int16)
    sepf = np.asarray(t["flag"], int)
    fl |= np.where((sepf & 1) > 0, FLAG_BITS["blended"], 0).astype(np.int16)
    fl |= np.where((sepf & 2) > 0, FLAG_BITS["truncated"], 0).astype(np.int16)
    fl |= np.where(out_phot["DET"]["kron_edge"][k], FLAG_BITS["kron_edge"], 0).astype(np.int16)
    fl |= np.where(np.asarray(t["saturated"], bool), FLAG_BITS["saturated"], 0).astype(np.int16)
    fl |= np.where(~col["win_ok"][k], FLAG_BITS["win_rejected"], 0).astype(np.int16)
    fl |= np.where(single, FLAG_BITS["single_band"], 0).astype(np.int16)
    fl |= np.where(~snr_ok, FLAG_BITS["low_snr"], 0).astype(np.int16)
    fl |= np.where(col["hot"][k], FLAG_BITS["hot_mode"], 0).astype(np.int16)
    t["hot_mode"] = col["hot"][k]
    t["deep_flag"] = fl
    # crossmatch to the previous release + aliases
    xm = dict(cfg.get("crossmatch") or {})
    files = {}
    if xm.get("catalog"):
        old = Table.read(xm["catalog"]) if not str(xm["catalog"]).endswith(".ecsv") else Table.read(xm["catalog"], format="ascii.ecsv")
        xtag = str(xm.get("tag", "v1201"))
        o2n = crossmatch_previous(t, old, xtag, float(xm.get("radius_arcsec", 0.5)), float(xm.get("r50_scale", 1.0)), pix)
        prefix = str(xm.get("prefix", "COMT2"))
        o2n[f"name_{xtag}"] = [f"{prefix}-{int(i)}" for i in o2n[f"ID_{xtag}"]]
        o2n["name"] = [f"{cfg['id_prefix']}-{tag}-{int(i)}" if i > 0 else "" for i in o2n["ID"]]
        if "artifact_flag" in old.colnames:
            af_ = dict(zip(np.asarray(old["ID"], np.int64), np.asarray(old["artifact_flag"], int)))
            t["artifact_flag"] = np.array([af_.get(int(i), 0) for i in t[f"id_{xtag}"]], np.int16)
        p = out_dir / f"id_crossmatch_{xtag}.ecsv"
        o2n.write(p, format="ascii.ecsv", overwrite=True)
        files["crossmatch"] = str(p)
        if cfg.get("aliases"):
            rows = []
            alias_col = np.full(len(t), "", dtype="U40")
            for al, oid in dict(cfg["aliases"]).items():
                r = o2n[o2n[f"ID_{xtag}"] == int(oid)]
                nid = int(r["ID"][0]) if len(r) else -1
                full = f"{cfg['id_prefix']}-{tag}-{al}"
                rows.append((full, nid, f"{cfg['id_prefix']}-{tag}-{nid}" if nid > 0 else "", int(oid), f"{prefix}-{int(oid)}",
                             float(r["sep_arcsec"][0]) if len(r) else np.nan))
                if nid > 0:
                    alias_col[np.asarray(t["ID"]) == nid] = full
            t["alias"] = alias_col
            pa = out_dir / "aliases.ecsv"
            Table(rows=rows, names=["alias", "ID", "name", f"ID_{xtag}", f"name_{xtag}", "sep_arcsec"]).write(
                pa, format="ascii.ecsv", overwrite=True)
            files["aliases"] = str(pa)
    # meta
    t.meta["deep_catalog"] = {
        "combine": cfg["combine"], "detection_bands": det_bands,
        "band_weights": {b: float((cfg.get("band_weights") or {}).get(b, 1.0)) for b in det_bands},
        "mosaics": {b: [m["name"] for m in ms] for b, ms in bands.items()},
        "zeropoints": {m["name"]: m["zp"] for ms in bands.values() for m in ms},
        "mosaic_terms": {m["name"]: m["dz"] for ms in bands.values() for m in ms if m["dz"]},
        "threshold_sigma": cfg["threshold_sigma"], "npixels": cfg["npixels"], "kernel_fwhm": cfg["kernel_fwhm"],
        "deblend_nthresh": cfg["deblend_nthresh"], "deblend_cont": cfg["deblend_cont"], "min_snr": cfg["min_snr"],
        "r_ap_px": r_ap, "r_total_px": r_tot, "apcor": {b: cogs[b]["apcor"] for b in pbands},
        "norm_band": nb, "zeropoint_ab": zp_norm, "field_tag": tag, "hot_star_catalog": str(cfg.get("hot_star_catalog") or ""),
        "F146": "detection stack and contamination normalisation only; never for colours"}
    t.meta["xy_frame"] = "mosaic"
    t.meta["detection_band"] = "STACK"
    t.meta["bands"] = list(bands)
    t.meta["deep_flag"] = {k_: v for k_, v in FLAG_BITS.items()}
    cat_path = out_dir / "deep_catalog.ecsv"
    t.write(cat_path, format="ascii.ecsv", overwrite=True)
    # photometry model json
    info = {"cog": cogs, "noise_model": {b: noise[b] for b in pbands}, "zeropoints": zpb, "pixscale_arcsec": pix,
            "pixel_rms_scale": {b: float(np.nanmedian([r["scale"][b] for r in results if b in r.get("scale", {})]))
                                for b in bands},
            "n_detected": int(N), "n_kept": int(len(t)), "tiles": len(tiles)}
    (out_dir / "deep_photometry.json").write_text(json.dumps(info, indent=1, default=float))
    # thumbnails: map tile-local rows to the final catalogue
    lab = col["label"]
    pos = {int(l_): i for i, l_ in enumerate(lab)}
    final_of = np.full(N, -1, np.int64)
    final_of[k] = ids
    tids, tbox, tcen, tshape, toff, tdata = [], [], [], [], [], []
    off, base = 0, 0
    for r in results:
        rows, data_ = r["thumbs"]
        for (j, bx, by, sy, sx), d in zip(rows, data_):
            gi = base + int(j)
            if final_of[gi] < 0:
                continue
            tids.append(final_of[gi])
            tbox.append((bx, by))
            tcen.append((col["x"][gi], col["y"][gi]))
            tshape.append((int(sy), int(sx)))
            toff.append(off)
            tdata.append(d)
            off += d.size
        base += r["n"]
    thumbs = out_dir / "deep_catalog_thumbs.npz"
    if tids:
        tc = np.array(tcen, float)
        np.savez(thumbs, ids=np.array(tids, int), box=np.array(tbox, float), center=tc, shape=np.array(tshape, int),
                 offset=np.array(toff, int), data=np.concatenate(tdata).astype(np.float32),
                 jac=local_jacobians(fits.Header(header), tc[:, 0], tc[:, 1]))
    # segmentation: provisional labels -> final IDs
    mm = np.load(seg_path, mmap_mode="r+")
    lk = np.sort(lab[k])
    val = final_of[np.array([pos[int(v)] for v in lk], np.int64)] if len(lk) else np.zeros(0, np.int64)
    seg_out = mm                                     # relabelled in place (int32)
    for j in range(0, shape[0], 2048):
        s = np.asarray(mm[j:j + 2048])
        idx = np.searchsorted(lk, s)
        idx = np.clip(idx, 0, max(len(lk) - 1, 0))
        hit = (s > 0) & (lk[idx] == s) if len(lk) else np.zeros(s.shape, bool)
        seg_out[j:j + 2048] = np.where(hit, val[idx] if len(lk) else 0, 0)
        seg_out.flush()
    asdf.AsdfFile({"seg": seg_out.view(np.ndarray), "wcs": header,
                   "meta": {"content": "deep detection segmentation (catalogue IDs; 0 = sky)", "field_tag": tag}}
                  ).write_to(out_dir / "deep_segmentation.asdf")
    del seg_out
    (out_dir / ".deep_seg32.npy").unlink(missing_ok=True)
    seg_path.unlink(missing_ok=True)
    if cfg.get("save_detection", True):
        dm = np.load(det_path, mmap_mode="r")
        asdf.AsdfFile({"data": dm[0].view(np.ndarray), "noise": dm[1].view(np.ndarray), "wcs": header,
                       "meta": {"content": f"deep detection stack ({cfg['combine']} of {', '.join(det_bands)}), uJy/px; "
                                           "noise = per-pixel 1 sigma (pixel rms, 0 = no coverage; apertures: deep_photometry.json)",
                                "units": "uJy per pixel", "field_tag": tag}}).write_to(out_dir / "deep_detection.asdf")
        del dm
        det_path.unlink(missing_ok=True)
    if cfg.get("replace_direct", True):
        import shutil

        direct = out_dir / "direct_catalog.ecsv"
        if direct.exists() and not (out_dir / "direct_catalog_merged.ecsv").exists():
            shutil.copy2(direct, out_dir / "direct_catalog_merged.ecsv")
            if (out_dir / "direct_catalog_thumbs.npz").exists():
                shutil.copy2(out_dir / "direct_catalog_thumbs.npz", out_dir / "direct_catalog_merged_thumbs.npz")
        shutil.copy2(cat_path, direct)
        if thumbs.exists():
            shutil.copy2(thumbs, out_dir / "direct_catalog_thumbs.npz")
    return {"catalog": str(cat_path), "n": len(t), "n_detected": int(N), "field_tag": tag, **files,
            "apcor": {b: cogs[b]["apcor"] for b in pbands}}

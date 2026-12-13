"""Hot-pixel and spike masking for rate images (SAPPHIRES ``imaging/artifacts.py``, Roman version).

SAPPHIRES masks compact high-significance islands that recur at the same
detector pixel in several exposures (``make_hotpixel_mask``), and jump pixels
from shifted differences.  Roman's PSF is undersampled (FWHM ~ 1-1.5 px), so a
faint star can also be a 1-4 pixel island at 5 sigma; compactness alone does not
separate it from a hot pixel.  Two tests are used here:

* **spikes** (any number of exposures): islands above ``sigma`` with at most
  ``max_area`` pixels whose peak exceeds ``sharpness`` times (the mean of its 4
  direct neighbours + 1 sigma).  Even a star centred on a pixel corner, whose light
  falls in 2 x 2 pixels, has two bright direct neighbours (sharpness < 3); a hot
  pixel leaves them at the sky (sharpness >> 5).  A single exposure cannot tell a
  multi-pixel cosmic ray from a compact star; romancal's ramp fitting removes
  most cosmic rays before L2.
* **recurring hot pixels** (two or more exposures of one SCA, as in SAPPHIRES):
  compact islands found at the same detector pixel in at least ``num_shot``
  exposures, whatever their sharpness -- sources move between dithers.

Masked pixels become NaN with ``DQ |= 1``; detection and extraction ignore them.
The NIRCam wisp and jump-threshold steps have no Roman equivalent and are not ported.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ..skyproj import project_to_frame

DQ_DO_NOT_USE = 1


def _islands(img, good, sigma, max_area):
    from astropy.stats import sigma_clipped_stats
    from scipy import ndimage

    _, med, rms = sigma_clipped_stats(img[good][::7])
    lab, n = ndimage.label(np.where(good, img - med, 0.0) > sigma * rms)
    if n == 0:
        return lab, np.array([], int), rms, med
    area = ndimage.sum(np.ones(img.shape), lab, index=np.arange(1, n + 1))
    return lab, np.where(area <= max_area)[0] + 1, rms, med


def spike_mask(img, good=None, sigma: float = 5.0, max_area: int = 4, sharpness: float = 5.0, grow: int = 1) -> np.ndarray:
    """Isolated, sharp, compact islands (hot pixels, cosmic rays) in one image."""

    from scipy import ndimage

    img = np.asarray(img, float)
    good = np.isfinite(img) if good is None else (np.asarray(good, bool) & np.isfinite(img))
    lab, small, rms, med = _islands(img, good, sigma, max_area)
    mask = np.zeros(img.shape, bool)
    if small.size == 0:
        return mask
    cross = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float) / 4.0
    ring = ndimage.convolve(np.where(good, img - med, 0.0), cross, mode="nearest")
    peaks = ndimage.maximum_position(np.where(good, img - med, -np.inf), lab, index=small)
    sharp = np.array([(img[p] - med) / (max(ring[p], 0.0) + rms) for p in peaks])
    flagged = small[sharp > sharpness]
    mask = np.isin(lab, flagged)
    return ndimage.binary_dilation(mask, iterations=int(grow)) if grow else mask


def recurring_hot_pixels(images, goods=None, sigma: float = 5.0, max_area: int = 4, num_shot: int | None = None) -> np.ndarray:
    """Compact islands at the same detector pixel in at least ``num_shot`` exposures (default min(3, N))."""

    n = len(images)
    num_shot = int(num_shot or min(3, n))
    count = np.zeros(np.shape(images[0]), np.int16)
    for k, img in enumerate(images):
        img = np.asarray(img, float)
        good = np.isfinite(img) if goods is None else (np.asarray(goods[k], bool) & np.isfinite(img))
        lab, small, _, _ = _islands(img, good, sigma, max_area)
        count += np.isin(lab, small)
    return count >= num_shot if n >= 2 else np.zeros_like(count, bool)


def apply_mask(exposure, mask) -> int:
    """Set masked pixels of an :class:`romanxyz.io.Exposure` to NaN and flag them; returns the pixel count."""

    mask = np.asarray(mask, bool)
    exposure.sci = np.where(mask, np.nan, exposure.sci).astype(np.float32)
    exposure.dq = np.where(mask, exposure.dq | DQ_DO_NOT_USE, exposure.dq)
    return int(mask.sum())


#: L2 DQ flags whose pixels are not used (roman_datamodels names): bad pixels a slope cannot be trusted at.
#: Saturated and jump-corrected pixels keep valid slopes and are not listed.
DEFAULT_DQ_MASK = ["DO_NOT_USE", "DEAD", "HOT", "WARM", "TELEGRAPH", "LOW_QE", "PERSISTENCE", "UNRELIABLE_SLOPE",
                   "NO_GAIN_VALUE", "OTHER_BAD_PIXEL", "NON_SCIENCE", "REFERENCE_PIXEL"]


def mask_dq_flags(exposure, names=None) -> int:
    """Set pixels carrying any DQ flag in ``names`` (default :data:`DEFAULT_DQ_MASK`) to NaN; returns the count."""

    from ..imaging.catalog import dq_bad

    names = DEFAULT_DQ_MASK if names is None else names
    bad = dq_bad(exposure.dq, names)
    return apply_mask(exposure, bad) if bad is not None else 0


def hot_islands(img, good=None, sigma: float = 5.0, max_area: int = 5, box: int = 50) -> np.ndarray:
    """SAPPHIRES ``hot_island_mask``: islands of fewer than 6 px (4-connected) above ``sigma`` x the background rms,
    after subtracting a local background (``box`` px cells, 3x3 filtered)."""

    import sep
    from scipy import ndimage

    img = np.asarray(img, float)
    good = np.isfinite(img) if good is None else (np.asarray(good, bool) & np.isfinite(img))
    data = np.ascontiguousarray(np.where(good, img, 0.0), dtype=np.float32)
    bkg = sep.Background(data, mask=~good, bw=box, bh=box, fw=3, fh=3)
    lab, n = ndimage.label(np.where(good, data - bkg.back(), 0.0) > sigma * bkg.globalrms)
    if n == 0:
        return np.zeros(img.shape, bool)
    area = ndimage.sum(np.ones(img.shape), lab, index=np.arange(1, n + 1))
    return np.isin(lab, np.where(area <= max_area)[0] + 1)


def common_hot_pixels(images, kinds=None, goods=None, sigma: float = 5.0, max_area: int = 5, num_shot: int | None = None,
                      both_kinds: bool = True) -> np.ndarray:
    """SAPPHIRES common hot-pixel mask over all exposures of one detector: a hot island in >= ``num_shot``
    (default min(3, N)) of them; with ``both_kinds`` and direct + grism exposures, in at least one of each kind too
    (a line knot is not at the same pixel in the direct image, a star not compact at it in the grism).
    Needs two or more exposures."""

    n = len(images)
    if n < 2:
        return np.zeros(np.shape(images[0]), bool)
    hits = [hot_islands(img, None if goods is None else goods[k], sigma, max_area) for k, img in enumerate(images)]
    mask = np.sum(hits, axis=0) >= int(num_shot or min(3, n))
    if both_kinds and kinds is not None:
        kinds = ["direct" if str(k) == "direct" else "spectral" for k in kinds]
        for kind in set(kinds):
            if len(set(kinds)) > 1:
                mask &= np.any([h for h, k in zip(hits, kinds) if k == kind], axis=0)
    return mask


def jump_pixel_mask(img, kernel: int = 7, positive: float = 9000.0, negative: float = -5000.0) -> np.ndarray:
    """SAPPHIRES ``make_jump_pixel_mask``: pixels whose left and upper differences are extreme compared with the
    ``kernel`` x ``kernel`` box-smoothed differences (isolated jumps, cosmic rays, hot pixels)."""

    from scipy.ndimage import shift, uniform_filter

    image = np.nan_to_num(np.asarray(img, float))
    masks = []
    for axis in (1, 0):
        nb = np.roll(image, -1, axis=axis)
        if axis == 1:
            nb[:, -1] = 0.0
        else:
            nb[-1, :] = 0.0
        diff = image - nb
        conv = uniform_filter(diff, size=kernel, mode="nearest")
        ratio = np.divide(diff, conv, out=np.zeros_like(diff), where=conv != 0)
        m = ((ratio > positive) | (ratio < negative)).astype(float)
        m = m + shift(m, [0, 1], order=0) + shift(m, [0, -1], order=0) + shift(m, [1, 0], order=0) + shift(m, [-1, 0], order=0)
        masks.append(m)
    return (masks[0] + masks[1]) > 1


# ---------------------------------------------------------------------------------------------------------------
# Detector-fixed dots, strings and streaks from per-SCA detector-frame stacks (v0.3)
# ---------------------------------------------------------------------------------------------------------------
#
# Per SCA, from the prepared (background-subtracted) direct exposures of all bands:
#   * each exposure / its sky, its own SEP segments (1.5 sigma) grown with source size masked;
#   * ``fixed``: pixels inside a segment in >= ``fixed_frac`` of the *pointings* covering them (>= 3).  The pointings
#     are far apart on the sky, so a galaxy is never at one detector pixel in most of them (counting exposures instead
#     let the repeated F146 exposures at one pointing mark galaxy cores, the prototype's failure); detector-fixed
#     features (strings, bright dots) are, and stay unmasked in the stack;
#   * stack = median over pointings of the per-pointing means (sky units) (optionally only where
#     >= ``stack_min_pointings`` pointings contribute);
#   * candidates: Gaussian(1.5 px)-smoothed stack > ``dot_nsig`` (>= ``dot_min_pix`` px) or unsmoothed > ``pix_nsig``,
#     or ``fixed`` with smoothed > 3 sigma; grown 1 px;
#   * STRING: candidate groups (linked within 3 px) at least ``string_min_length`` px long and ``string_min_elong``
#     elongated, grown ``string_grow`` px; DOT: the other candidates, plus the whole envelope of dense dot groups
#     (15x15 px density of dots + already-masked pixels > 15 %, closed, >= ``cluster_min_pix`` px, grown 3 px);
#   * STREAK: per-SCA detector regions from the config (variable streaks / claws): |smoothed| > ``region_nsig``
#     components (either sign: some vary in sign) and ``fixed`` pixels inside the box, grown ``region_grow`` px, or the
#     whole box with ``fill: true``.
#   * COLD (optional, ``cold_nsig``; v0.3b): unsmoothed stack below -``cold_nsig`` pixel sigma (detector-fixed cold /
#     strongly negative pixels: the stack is a median over pointings), grown ``cold_grow`` px.  Masked like the others;
#     informational in ``artifact_flag`` (never a cut).
# The map (uint8 bits) is applied to every direct exposure of the SCA as NaN + DO_NOT_USE; the catalogue gets
# ``artifact_flag`` (OR of the bits within the source's radius in any covering exposure).

ART_DOT, ART_STRING, ART_STREAK, ART_COLD = 1, 2, 4, 8
ART_NAMES = {ART_DOT: "dot", ART_STRING: "string", ART_STREAK: "streak", ART_COLD: "cold"}

DETECTOR_STACK_DEFAULTS = {"fixed_frac": 0.6, "min_pointings": 3, "dot_nsig": 8.0, "dot_min_pix": 5, "pix_nsig": 8.0,
                           "string_min_length": 50.0, "string_min_elong": 4.0, "string_grow": 3, "cluster_density": 0.15,
                           "cluster_min_pix": 2000, "region_nsig": 4.0, "region_min_pix": 40, "region_grow": 4,
                           "pointing_tol_deg": 0.005, "grow_k": 2.5, "grow_r0": 3.0,
                           "cold_nsig": None, "cold_grow": 0, "stack_min_pointings": 1}


def _robust_sigma(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else np.nan


def _nan_gauss(a, s):
    from scipy import ndimage

    f = np.isfinite(a)
    num = ndimage.gaussian_filter(np.where(f, a, 0.0), s)
    den = ndimage.gaussian_filter(f.astype(float), s)
    return np.where(den > 0.3, num / np.maximum(den, 1e-6), np.nan)


def cluster_pointings(ra, dec, tol_deg: float = 0.005) -> np.ndarray:
    """Pointing index per exposure: exposures within ``tol_deg`` of each other on the sky share one."""

    ra = np.asarray(ra, float) * np.cos(np.radians(np.asarray(dec, float)))
    dec = np.asarray(dec, float)
    lab = -np.ones(len(ra), int)
    k = 0
    for i in range(len(ra)):
        if lab[i] < 0:
            lab[(np.hypot(ra - ra[i], dec - dec[i]) < tol_deg) & (lab < 0)] = k
            k += 1
    return lab


def _shape(lab, idx):
    """(npix, length = 4 sqrt(major second moment), elongation = sqrt(major/minor)) of labelled regions."""

    from scipy import ndimage

    yy, xx = np.indices(lab.shape)
    one = np.ones(lab.shape)
    npix = ndimage.sum(one, lab, idx)
    mx, my = ndimage.mean(xx, lab, idx), ndimage.mean(yy, lab, idx)
    sxx = ndimage.mean(xx * xx, lab, idx) - mx ** 2
    syy = ndimage.mean(yy * yy, lab, idx) - my ** 2
    sxy = ndimage.mean(xx * yy, lab, idx) - mx * my
    tr, det = sxx + syy, np.sqrt(np.maximum(((sxx - syy) / 2) ** 2 + sxy ** 2, 0))
    l1, l2 = tr / 2 + det, np.maximum(tr / 2 - det, 0.08)
    return npix, 4 * np.sqrt(l1), np.sqrt(l1 / l2)


def classify_detector_stack(stack, fixed=None, cfg: dict | None = None, regions=None, bad=None) -> tuple[np.ndarray, dict]:
    """Artifact bit map (uint8) of one SCA from its normalised detector-frame ``stack``, the ``fixed`` (detector-fixed
    detection) map, the SCA's config ``regions`` and ``bad`` (already masked in most exposures: hot pixels, DQ);
    returns ``(map, info)``."""

    from scipy import ndimage

    c = {**DETECTOR_STACK_DEFAULTS, **(cfg or {})}
    a = np.asarray(stack, float)
    a = a - np.nanmedian(a)
    nan = ~np.isfinite(a) if bad is None else np.asarray(bad, bool)
    fixed = np.zeros(a.shape, bool) if fixed is None else np.asarray(fixed, bool)
    sm = _nan_gauss(a, 1.5)
    ss, sp = _robust_sigma(sm[::3, ::3]), _robust_sigma(a[::3, ::3])
    smz = np.nan_to_num(sm / ss)
    lab, n = ndimage.label(smz > c["dot_nsig"])
    comp = np.zeros(a.shape, bool)
    if n:
        size = ndimage.sum(np.ones(a.shape), lab, np.arange(1, n + 1))
        comp = np.isin(lab, np.flatnonzero(size >= c["dot_min_pix"]) + 1)
    cand = comp | (np.nan_to_num(a / sp) > c["pix_nsig"]) | (fixed & (smz > 3.0))
    cand = ndimage.binary_dilation(cand, iterations=1)
    out = np.zeros(a.shape, np.uint8)
    info = {"sigma_smooth": ss, "sigma_pix": sp}
    # strings: long, elongated candidate groups
    glab, ng = ndimage.label(ndimage.binary_dilation(cand, iterations=3), structure=np.ones((3, 3)))
    strings = np.zeros(a.shape, bool)
    info["strings"] = []
    if ng:
        idx = np.arange(1, ng + 1)
        npix, length, elong = _shape(glab, idx)
        is_str = (length >= c["string_min_length"]) & (elong >= c["string_min_elong"])
        if is_str.any():
            strings = ndimage.binary_dilation(cand & np.isin(glab, idx[is_str]), iterations=int(c["string_grow"]))
            com = ndimage.center_of_mass(cand, glab, idx[is_str])
            info["strings"] = [{"x": float(x), "y": float(y), "length": float(L), "elong": float(e)}
                               for (y, x), L, e in zip(com, length[is_str], elong[is_str])]
    dots = cand & ~strings
    dens = ndimage.uniform_filter((dots | nan).astype(np.float32), 15) > c["cluster_density"]
    env = ndimage.binary_fill_holes(ndimage.binary_closing(dens, iterations=3))
    elab, ne = ndimage.label(env)
    if ne:
        esize = ndimage.sum(env, elab, np.arange(1, ne + 1))
        big = np.flatnonzero(esize >= c["cluster_min_pix"]) + 1
        env = ndimage.binary_dilation(np.isin(elab, big), iterations=3) if big.size else np.zeros(a.shape, bool)
        info["n_clusters"] = int(big.size)
    else:
        env[:] = False
        info["n_clusters"] = 0
    out[dots | env] |= ART_DOT
    out[strings] |= ART_STRING
    for reg in regions or []:
        x0, x1, y0, y1 = (int(v) for v in reg["box"])
        box = np.zeros(a.shape, bool)
        box[max(y0, 0):y1, max(x0, 0):x1] = True
        bit = ART_STRING if str(reg.get("kind", "streak")) == "string" else ART_STREAK
        if reg.get("fill", False):
            m = box
        else:
            rl, nr = ndimage.label(box & (np.abs(smz) > float(reg.get("nsig", c["region_nsig"]))))
            m = np.zeros(a.shape, bool)
            if nr:
                rs = ndimage.sum(np.ones(a.shape), rl, np.arange(1, nr + 1))
                m = np.isin(rl, np.flatnonzero(rs >= c["region_min_pix"]) + 1)
            m = ndimage.binary_dilation(m | (box & fixed), iterations=int(reg.get("grow", c["region_grow"]))) & box
        out[m] |= np.uint8(bit)
    if c.get("cold_nsig"):
        cold = (np.nan_to_num(a / sp) < -float(c["cold_nsig"])) & ~nan
        if int(c.get("cold_grow", 0)):
            cold = ndimage.binary_dilation(cold, iterations=int(c["cold_grow"]))
        out[cold] |= ART_COLD
    info.update({ART_NAMES[b] + "_px": int(((out & b) > 0).sum()) for b in ART_NAMES})
    info["masked_px"] = int((out > 0).sum())
    info["new_px"] = int(((out > 0) & ~nan).sum())
    info["new_frac"] = info["new_px"] / out.size
    return out, info


def _sky_level(header0) -> float:
    import re

    hist = " ".join(str(x) for x in header0.get("HISTORY", []))
    m = re.findall(r"median level ([-0-9.eE]+)", hist)
    return float(m[-1]) if m else np.nan


def detector_stack(frames: list[dict], cfg: dict | None = None):
    """``(stack, fixed, bad, n_pointings)`` of one SCA from ``frames`` = ``[{"path": prepared FITS, "pointing": int}]``
    (optionally ``"deep_mask"``: bit-packed deep mask(s), :func:`romanxyz.imaging.srcmask.project_deep_mask`).

    ``bad``: input pixels already masked (NaN) in at least half of the exposures."""

    import warnings

    from astropy.io import fits
    from astropy.wcs import WCS
    from scipy import ndimage

    from .srcmask import grow_by_size, own_segmentation, project_deep_mask

    c = {**DETECTOR_STACK_DEFAULTS, **(cfg or {})}
    pts = sorted({int(f["pointing"]) for f in frames})
    imgs, segs, deeps, pidx = [], [], [], []
    det_n = valid_n = None
    for f in frames:
        with fits.open(f["path"], memmap=False) as h:
            sci = np.asarray(h["SCI"].data, np.float32)
            sky = _sky_level(h[0].header)
            hdr = h["SCI"].header.copy()
        good = np.isfinite(sci)
        if not np.isfinite(sky) or sky <= 0:
            sky = 1.0
        seg = own_segmentation(sci, good)
        deep = None
        dms = f.get("deep_mask") or []
        if dms:
            dm = np.zeros(sci.shape, bool)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for path in [dms] if isinstance(dms, str) else dms:
                    dm |= project_deep_mask(path, WCS(hdr).celestial, sci.shape)
            deep = np.packbits(dm, axis=1)
        if det_n is None:
            det_n = np.zeros((len(pts),) + sci.shape, bool)
            valid_n = np.zeros((len(pts),) + sci.shape, bool)
        k = pts.index(int(f["pointing"]))
        det_n[k] |= seg > 0
        valid_n[k] |= good
        imgs.append((sci / sky).astype(np.float32))
        segs.append(seg.astype(np.int32))
        deeps.append(deep)
        pidx.append(k)
    nvalid = valid_n.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = det_n.sum(0) / np.maximum(nvalid, 1)
    del det_n, valid_n
    fixed = (frac >= c["fixed_frac"]) & (nvalid >= int(c["min_pointings"]))
    shape = imgs[0].shape
    bad = np.mean([~np.isfinite(i) for i in imgs], axis=0) >= 0.5
    sums = [np.zeros(shape, np.float32) for _ in pts]
    cnts = [np.zeros(shape, np.uint8) for _ in pts]
    for img, seg, deep, k in zip(imgs, segs, deeps, pidx):
        # segments that are mostly detector-fixed pixels (strings, bright dots) are not sky sources: keep them
        n_lab = int(seg.max())
        if n_lab:
            area = np.bincount(seg.ravel(), minlength=n_lab + 1)
            infix = np.bincount(seg.ravel(), weights=fixed.ravel(), minlength=n_lab + 1)
            drop = infix >= 0.5 * np.maximum(area, 1)
            drop[0] = False
            seg = np.where(drop[seg], 0, seg)
        src = grow_by_size(seg, float(c["grow_k"]), float(c["grow_r0"]))
        if deep is not None:
            src |= np.unpackbits(deep, axis=1, count=shape[1]).astype(bool)
        src &= ~ndimage.binary_dilation(fixed, iterations=2)
        use = np.isfinite(img) & ~src
        sums[k][use] += img[use]
        cnts[k] += use
    del imgs, segs
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.stack([np.where(n > 0, s / np.maximum(n, 1), np.nan).astype(np.float32) for s, n in zip(sums, cnts)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        stack = np.nanmedian(means, axis=0).astype(np.float32)
    # optional: classify only where >= stack_min_pointings pointings contribute (default 1 = v0.3 behaviour; a higher
    # value guards against features seen in too few pointings)
    npt_used = np.isfinite(means).sum(0)
    stack[npt_used < int(c["stack_min_pointings"])] = np.nan
    return stack, fixed, bad, len(pts)


def apply_artifact_map(prepared_path, amap) -> int:
    """NaN + DO_NOT_USE at the map's pixels in a prepared FITS (once: header ``RG_ARTM``); returns the pixel count."""

    from astropy.io import fits

    with fits.open(prepared_path, mode="update", memmap=False) as h:
        if h[0].header.get("RG_ARTM", False):
            return 0
        m = np.asarray(amap) > 0
        h["SCI"].data = np.where(m, np.nan, h["SCI"].data).astype(np.float32)
        if "DQ" in h:
            h["DQ"].data = np.where(m, h["DQ"].data | DQ_DO_NOT_USE, h["DQ"].data).astype(h["DQ"].data.dtype)
        h[0].header["RG_ARTM"] = (True, "detector dot/string/streak(/cold) map applied")
        h[0].header.add_history(f"detector artifact map: {int(m.sum())} px masked (dots, strings, streaks)")
        h.flush()
    return int(m.sum())


def artifact_flags(ra, dec, radius_pix, frames: list[tuple[str, int]], maps: dict) -> np.ndarray:
    """Per source: OR of the artifact bits within ``radius_pix`` of its position in any frame covering it.
    ``frames``: ``(prepared FITS, sca)``; ``maps``: ``{sca: artifact map FITS}``."""

    import warnings

    from astropy.io import fits
    from astropy.wcs import WCS
    from scipy import ndimage

    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    r = np.asarray(radius_pix, float)
    flag = np.zeros(ra.size, np.uint8)
    by_sca = {}
    for path, sca in frames:
        by_sca.setdefault(int(sca), []).append(path)
    for sca, paths in by_sca.items():
        if sca not in maps or not Path(maps[sca]).exists():
            continue
        amap = fits.getdata(maps[sca])
        dist = {b: ndimage.distance_transform_edt((amap & b) == 0) for b in ART_NAMES if (amap & b).any()}
        if not dist:
            continue
        ny, nx = amap.shape
        for path in paths:
            if not Path(path).exists():
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w = WCS(fits.getheader(path, "SCI")).celestial
            x, y = project_to_frame(w, ra, dec, shape=amap.shape, margin_pix=100.0)       # NaN: not on this frame
            ix, iy = np.rint(x), np.rint(y)
            inside = np.isfinite(ix) & np.isfinite(iy) & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            k = np.flatnonzero(inside)
            for b, d in dist.items():
                hit = d[iy[k].astype(int), ix[k].astype(int)] <= r[k]
                flag[k[hit]] |= np.uint8(b)
    return flag

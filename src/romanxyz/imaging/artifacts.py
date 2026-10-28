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

import numpy as np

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

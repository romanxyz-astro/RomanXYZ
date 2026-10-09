"""Continuum filtering -> ``EMLINE`` line-only map (port of SAPPHIRES wfss/continuum.py).

SAPPHIRES's two-pass median filter along the dispersion axis, using the
GRISMC branch (Roman disperses along columns, axis 0):

1. a gapped running median (``l_box`` either side, ``l_mask`` gap) removes the
   continuum; row/column medians clean residual stripes;
2. pixels above 2 sigma in that first line map are replaced by a long
   (``long_box``) median, and a ``short_box`` median of the cleaned image is
   the final continuum model.

Box lengths are in pixels along y (~10.8 A/px).
"""

from __future__ import annotations

import numpy as np

from .background import one_over_f_subtraction


def emline_map(img: np.ndarray, config: dict | None = None) -> np.ndarray:
    from astropy.stats import sigma_clipped_stats
    from scipy import ndimage

    config = config or {}
    l_box = int(config.get("l_box", 25))
    l_mask = int(config.get("l_mask", 5))
    long_box = int(config.get("long_box", 150))
    short_box = int(config.get("short_box", 51))
    img = np.asarray(img, dtype=np.float32)

    footprint = np.ones((l_box * 2 + 1, 1))
    footprint[l_box - l_mask : l_box + l_mask + 1, :] = 0
    img_median = ndimage.median_filter(np.nan_to_num(img), footprint=footprint, mode="reflect")
    line_old = _destripe(img - img_median)

    high_sn = np.abs(line_old / sigma_clipped_stats(line_old[::4, ::4])[-1]) > 2.0
    has_data = np.where(np.sum(np.isnan(img), axis=0) != img.shape[0])[0]
    img_copy = img.copy()
    medflt = img_copy.copy()
    medflt[:, has_data] = ndimage.median_filter(img_copy[:, has_data], size=(long_box, 1), mode="reflect")
    img_copy[high_sn] = medflt[high_sn]
    medflt_new = medflt.copy()
    medflt_new[:, has_data] = ndimage.median_filter(img_copy[:, has_data], size=(short_box, 1), mode="reflect")
    return _destripe(img - np.nan_to_num(medflt_new)).astype(np.float32)


def _destripe(image):
    row_sub, _ = one_over_f_subtraction(image)
    col_sub, _ = one_over_f_subtraction(row_sub.T)
    return col_sub.T

"""Direct-image background subtraction (ported from SAPPHIRES imaging/background.py).

Two-pass Background2D: a first mesh, a 3-sigma source mask dilated by a
circular footprint, then a second mesh with the mask.  Falls back to a
sigma-clipped constant when the mesh cannot be built.  Optionally removes
correlated read noise (``one_over_f_channels``, ``one_over_f_columns``; see
:mod:`romanxyz.destripe`) and folds it into the background model.
"""

from __future__ import annotations

import numpy as np

#: Tried in order; the first value is photutils' default, the rest tolerate blanker boxes.
_EXCLUDE_PERCENTILES = (10.0, 60.0, 90.0, 99.0)


def background_subtract(image: np.ndarray, config: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(background_model, image - background_model)``."""

    from astropy.stats import SigmaClip
    from photutils.background import Background2D, MedianBackground
    from photutils.segmentation import detect_sources
    from photutils.utils import circular_footprint

    config = config or {}
    box = tuple(config.get("box_size", (128, 128)))
    filter_size = tuple(config.get("filter_size", (5, 5)))
    sigma_clip = SigmaClip(sigma=float(config.get("sigma", 3.0)), maxiters=int(config.get("maxiters", 10)))
    image = np.asarray(image, dtype=float)
    coverage = ~np.isfinite(image)

    def _bkg2d(mask=None):
        last = None
        for pct in _EXCLUDE_PERCENTILES:
            try:
                return Background2D(image, box, filter_size=filter_size, mask=mask, coverage_mask=coverage,
                                    sigma_clip=sigma_clip, bkg_estimator=MedianBackground(), exclude_percentile=pct)
            except Exception as exc:  # noqa: BLE001 - photutils raises bare ValueError
                last = exc
        raise last

    try:
        bkg = _bkg2d()
    except Exception:
        return _constant_background(image, sigma_clip)
    threshold = bkg.background_median + 3.0 * bkg.background_rms_median
    segment = detect_sources(np.where(coverage, 0.0, image), threshold, n_pixels=int(config.get("npixels", 10)))
    mask = None
    if segment is not None:
        mask = segment.make_source_mask(footprint=circular_footprint(radius=int(config.get("mask_radius", 5))))
    try:
        bkg = _bkg2d(mask)
    except Exception:
        return _constant_background(image, sigma_clip, mask=mask)
    model = np.asarray(bkg.background, dtype=float)
    n_channels = int(config.get("one_over_f_channels", 0) or 0)
    if n_channels > 0 or config.get("one_over_f_columns", False):
        from ..destripe import destripe

        _, stripes, _ = destripe(image - model, good=~coverage, n_channels=max(n_channels, 1),
                                 columns=bool(config.get("one_over_f_columns", False)))
        model = model + stripes
    return model, image - model


def _constant_background(image, sigma_clip, mask=None):
    from astropy.stats import sigma_clipped_stats

    data = image if mask is None else np.where(mask, np.nan, image)
    _, median, _ = sigma_clipped_stats(data, sigma=sigma_clip.sigma, maxiters=sigma_clip.maxiters)
    level = float(median) if np.isfinite(median) else 0.0
    return np.full_like(image, level), image - level

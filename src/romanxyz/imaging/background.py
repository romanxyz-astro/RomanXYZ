"""Direct-image background subtraction (ported from SAPPHIRES imaging/background.py).

Two-pass Background2D: a first mesh, a 3-sigma source mask dilated by a
circular footprint, then a second mesh with the mask.  Falls back to a
sigma-clipped constant when the mesh cannot be built.  Optionally removes
correlated read noise (``one_over_f_channels``, ``one_over_f_columns``; see
:mod:`romanxyz.destripe`) and folds it into the background model.

v0.3: ``extra_mask`` (a source mask grown with source
size, :func:`romanxyz.imaging.srcmask.grow_by_size`, optionally with the deep-mosaic segmentation projected in) is
OR'd into the second pass *and* excluded from the 1/f fit; ``method: poly`` replaces the second mesh by an
order-``poly_order`` 2-D Legendre surface fitted to clipped ``poly_block``-px block medians (one surface per SCA).
The 128-px mesh with the 5-px mask over-subtracts the halos of bright extended galaxies (square patches); the
grown mask + surface is markedly flatter around them.
"""

from __future__ import annotations

import numpy as np

#: Tried in order; the first value is photutils' default, the rest tolerate blanker boxes.
_EXCLUDE_PERCENTILES = (10.0, 60.0, 90.0, 99.0)


def background_subtract(image: np.ndarray, config: dict | None = None, extra_mask=None, stripe_mask=None) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(background_model, image - background_model)``.

    ``extra_mask``: pixels never used for the background (OR'd into the second pass); ``stripe_mask``: pixels not used
    by the 1/f fit (default ``extra_mask``; a mask covering most of the detector leaves the row medians too few pixels)."""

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
    if extra_mask is not None:
        extra_mask = np.asarray(extra_mask, bool)
        mask = extra_mask if mask is None else (mask | extra_mask)
    model = None
    if str(config.get("method", "mesh")) == "poly":
        model = poly_background(image, ~coverage & (~mask if mask is not None else True), order=int(config.get("poly_order", 2)),
                                block=int(config.get("poly_block", 64)), sigma_clip=sigma_clip)
    if model is None:
        try:
            bkg = _bkg2d(mask)
        except Exception:
            return _constant_background(image, sigma_clip, mask=mask)
        model = np.asarray(bkg.background, dtype=float)
    n_channels = int(config.get("one_over_f_channels", 0) or 0)
    if n_channels > 0 or config.get("one_over_f_columns", False):
        from ..destripe import destripe

        smask = extra_mask if stripe_mask is None else np.asarray(stripe_mask, bool)
        good = ~coverage if smask is None else (~coverage & ~smask)
        _, stripes, _ = destripe(image - model, good=good, n_channels=max(n_channels, 1),
                                 columns=bool(config.get("one_over_f_columns", False)),
                                 method=str(config.get("one_over_f_method", "median")),
                                 window=int(config.get("one_over_f_window", 65)))
        model = model + stripes
    return model, image - model


def poly_background(image, good, order: int = 2, block: int = 64, sigma_clip=None, min_fill: float = 0.25):
    """Order-``order`` 2-D Legendre surface fitted to the sigma-clipped medians of ``block``-px blocks (blocks with
    >= ``min_fill`` usable pixels), with 3 rounds of 3-sigma block rejection; None if too few blocks."""

    from astropy.stats import sigma_clipped_stats
    from numpy.polynomial import legendre as L

    ny, nx = image.shape
    nby, nbx = ny // block, nx // block
    if nby * nbx == 0:
        return None
    sub = np.where(good, image, np.nan)[:nby * block, :nbx * block]
    cube = sub.reshape(nby, block, nbx, block).transpose(0, 2, 1, 3).reshape(nby, nbx, block * block)
    fill = np.isfinite(cube).mean(axis=2)
    sig = 3.0 if sigma_clip is None else float(sigma_clip.sigma)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, med, _ = sigma_clipped_stats(cube, sigma=sig, maxiters=5, axis=2)
    med = np.asarray(med, float)
    yy, xx = np.mgrid[:nby, :nbx]
    ok = (fill >= min_fill) & np.isfinite(med)
    if ok.sum() < 3 * (order + 1) ** 2:
        return None
    u, v, val = 2 * (xx[ok] + 0.5) * block / nx - 1, 2 * (yy[ok] + 0.5) * block / ny - 1, med[ok]
    A = L.legvander2d(u, v, [order, order])
    keep = np.ones(val.size, bool)
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(A[keep], val[keep], rcond=None)
        res = val - A @ coef
        s = 1.4826 * np.median(np.abs(res[keep])) or 1e-12
        keep = np.abs(res) < 3 * s
    U, V = np.meshgrid(2 * (np.arange(nx) + 0.5) / nx - 1, 2 * (np.arange(ny) + 0.5) / ny - 1)
    return L.legval2d(U, V, coef.reshape(order + 1, order + 1))


def _constant_background(image, sigma_clip, mask=None):
    from astropy.stats import sigma_clipped_stats

    data = image if mask is None else np.where(mask, np.nan, image)
    _, median, _ = sigma_clipped_stats(data, sigma=sigma_clip.sigma, maxiters=sigma_clip.maxiters)
    level = float(median) if np.isfinite(median) else 0.0
    return np.full_like(image, level), image - level

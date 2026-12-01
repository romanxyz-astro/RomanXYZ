"""Grism sky, 2-D background and correlated-noise cleanup (port of SAPPHIRES wfss/background.py).

Order of operations is SAPPHIRES's:

1. subtract a sigma-clipped median sky built from all grism exposures of the
   same SCA (needs ``median_min_frames`` exposures; Roman sky flats will
   replace this once delivered),
2. subtract a SExtractor-estimator Background2D, with traces masked,
3. optionally remove row stripes per readout channel ("1/f", :mod:`romanxyz.destripe`).
   Roman H4RGs read out in 32 channels of 128 columns (boundaries at x = 128 k - 4 in
   the science array); dispersion runs along columns, so a per-channel row median
   (traces masked) leaves the spectra untouched.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def median_sky_path(output_dir: str | Path, sca: int) -> Path:
    return Path(output_dir) / f"median_sky_SCA{int(sca):02d}.fits"


def create_median_sky(arrays, sca: int, output_dir: str | Path) -> Path:
    """Sigma-clipped median of a stack of grism SCI arrays for one SCA (SAPPHIRES ``create_median_background``)."""

    from astropy.io import fits
    from astropy.stats import sigma_clipped_stats

    output_path = median_sky_path(output_dir, sca)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ny = np.shape(arrays[0])[0]
    med = np.empty(np.shape(arrays[0]), dtype=float)
    for r0 in range(0, ny, 256):                # row blocks: each pixel is clipped on its own, so this is exact
        block = np.dstack([np.asarray(a[r0:r0 + 256], dtype=float) for a in arrays])
        med[r0:r0 + 256] = sigma_clipped_stats(block, axis=-1, sigma_upper=2.0, maxiters=10)[1]
    hdu = fits.PrimaryHDU(np.asarray(med, dtype=np.float32))
    hdu.header["OBJECT"] = f"SKY_GRISM_SCA{int(sca):02d}"
    hdu.header["NCOMBINE"] = len(arrays)
    hdu.writeto(output_path, overwrite=True)
    return output_path


def one_over_f_subtraction(sci_data, backg_mask=None, n_channels: int = 1):
    """Row-median removal, optionally per readout channel (column block)."""

    sci_data = np.asarray(sci_data, dtype=float)
    if backg_mask is None:
        backg_mask = np.ones(sci_data.shape, dtype=bool)
    backg_mask = np.asarray(backg_mask, dtype=bool)
    model = np.zeros_like(sci_data)
    from ..destripe import channel_edges

    edges = channel_edges(sci_data.shape[1], int(n_channels))
    for c0, c1 in zip(edges[:-1], edges[1:]):
        block = np.where(backg_mask[:, c0:c1], sci_data[:, c0:c1], np.nan)
        with np.errstate(all="ignore"):
            row_med = np.nanmedian(block, axis=1)
        model[:, c0:c1] = np.nan_to_num(row_med)[:, None]
    return sci_data - model, model


#: RomanXYZ DQ flag for pixels under a bright star's halo or reflection ghost (bit 14, unused by Roman L2):
#: kept, not masked, so lines there are found; spectra and lines touching them are labelled
SCATTERED_LIGHT = 1 << 14


def subtract_background(sci: np.ndarray, median_sky: np.ndarray | None = None, config: dict | None = None):
    """Return ``(clean_sci, notes, scattered)``; ``scattered`` marks halo/ghost pixels (or is None)."""

    from astropy.stats import SigmaClip, sigma_clipped_stats
    from photutils.background import Background2D, SExtractorBackground
    from photutils.segmentation import detect_sources
    from photutils.utils import circular_footprint

    config = config or {}
    img = np.asarray(sci, dtype=float).copy()
    notes = []
    if median_sky is not None:
        img = img - median_sky
        notes.append("median sky subtracted")

    _, med, rms = sigma_clipped_stats(img[200:-200:4, 200:-200:4])
    segment = detect_sources(np.nan_to_num(img - med), rms * float(config.get("mask_sigma", 1.0)),
                             n_pixels=int(config.get("mask_npixels", 100)))
    mask = None
    if segment is not None:
        mask = segment.make_source_mask(footprint=circular_footprint(radius=int(config.get("mask_radius", 2))))
    box = tuple(config.get("box_size", (128, 128)))
    bkg = Background2D(img, box, filter_size=tuple(config.get("filter_size", (5, 5))), mask=mask,
                       sigma_clip=SigmaClip(sigma=2.5), bkg_estimator=SExtractorBackground(),
                       exclude_percentile=float(config.get("exclude_percentile", 80.0)))
    img = img - bkg.background
    notes.append(f"Background2D subtracted (median {np.nanmedian(bkg.background):.4f} e-/s)")
    large = config.get("large_scale") or {}
    scattered = None
    if large.get("enabled", False):
        img, note, scattered = subtract_large_scale(img, block=int(large.get("block", 16)), size=int(large.get("size", 5)),
                                                    flag_sigma=float(large.get("flag_sigma", 3.0)), mask=bool(large.get("mask", False)),
                                                    grow_pix=int(large.get("grow_pix", 150)))
        notes.append(note)

    n_channels = int(config.get("one_over_f_channels", 0) or 0)
    if n_channels > 0:
        from ..destripe import destripe

        img, _, note = destripe(img, n_channels=n_channels, columns=False,   # never columns: they are the spectra
                                method=str(config.get("one_over_f_method", "median")), window=int(config.get("one_over_f_window", 65)))
        notes.append(note)
    return img.astype(np.float32), "; ".join(notes), scattered


def row_median(z, width: int) -> np.ndarray:
    """``scipy.ndimage.median_filter(z, size=(1, width))`` (its default 'reflect' edges), the same values from
    bottleneck's running median when it is installed (an odd window; ~10x faster on a 4088^2 frame)."""

    try:
        import bottleneck as bn
    except ImportError:
        bn = None
    if bn is None or width % 2 == 0 or not np.isfinite(z).all():
        from scipy import ndimage

        return ndimage.median_filter(z, size=(1, width))
    h = width // 2
    return bn.move_median(np.pad(z, ((0, 0), (h, h)), mode="symmetric"), window=width, axis=1)[:, width - 1:]


def trace_mask(img, good, width: int = 41, smooth: int = 25, nsigma: float = 2.0, npixels: int = 40, grow=(12, 3)) -> np.ndarray:
    """Pixels of dispersed traces: narrow across the dispersion (x), long along it (y).  A median over ``width``
    columns is removed first, so broad structures (halos, ghosts, sky gradients) are not traces; then
    SAPPHIRES ``segmentation_mask``: smooth along the dispersion, threshold, drop components under ``npixels``,
    dilate (more along than across)."""

    from scipy import ndimage

    z = np.where(good, img, 0.0)
    narrow = z - row_median(z, int(width))
    sm = ndimage.uniform_filter1d(narrow, int(smooth), axis=0)
    v = sm[good][:: max(1, int(good.sum()) // 500_000)]
    med = np.median(v)
    sig = 1.4826 * np.median(np.abs(v - med))
    labels, n = ndimage.label(sm - med > nsigma * sig)
    if n == 0:
        return np.zeros(img.shape, dtype=bool)
    keep = np.bincount(labels.ravel()) >= npixels
    keep[0] = False
    # = binary_dilation with a (2 grow[0] + 1) x (2 grow[1] + 1) box, as a separable maximum filter (~20x faster)
    return ndimage.maximum_filter(keep[labels].view(np.uint8), size=(2 * grow[0] + 1, 2 * grow[1] + 1),
                                  mode="constant", cval=0).astype(bool)


def coarse_background(image, good, block: int = 16, size: int = 5) -> np.ndarray:
    """Very smooth background: block medians, median-filtered, bilinear upsample (SAPPHIRES wfss/sky.py)."""

    import warnings

    from scipy import ndimage

    ny, nx = image.shape
    by, bx = ny // block, nx // block
    work = np.where(good, image, np.nan)[: by * block, : bx * block]
    blocks = work.reshape(by, block, bx, block).transpose(0, 2, 1, 3).reshape(by, bx, -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(blocks, axis=-1)
    fill = np.nanmedian(med) if np.isfinite(med).any() else 0.0
    med = ndimage.median_filter(np.where(np.isfinite(med), med, fill), size=size, mode="nearest")
    yy = (np.arange(ny) + 0.5) / block - 0.5
    xx = (np.arange(nx) + 0.5) / block - 0.5
    return ndimage.map_coordinates(med, np.meshgrid(yy, xx, indexing="ij"), order=1, mode="nearest")


def subtract_large_scale(img, block: int = 16, size: int = 5, flag_sigma: float = 3.0, mask: bool = False, grow_pix: int = 150):
    """Halos and reflection ghosts of very bright stars: structures much wider than a trace.

    The traces are masked (:func:`trace_mask`), the rest modelled by block medians (:func:`coarse_background`)
    and subtracted.  The ghosts also have sharp edges a smooth model leaves behind: where the model exceeds
    ``flag_sigma`` times the pixel noise, grown by ``grow_pix`` (their arcs and edges reach beyond the smooth
    model), the pixels are returned as ``scattered`` (flagged :data:`SCATTERED_LIGHT` in DQ by the caller), so
    the spectra and lines there are labelled; ``mask`` also sets the core region to NaN off the traces.
    Returns ``(img, note, scattered)``."""

    good = np.isfinite(img)
    traces = trace_mask(img, good)
    model = coarse_background(img, good & ~traces, block=block, size=size)
    sky = img[good & ~traces][::50]
    noise = 1.4826 * float(np.median(np.abs(sky - np.median(sky)))) if sky.size else np.nan
    out = img - model
    note = f"large-scale model subtracted (max {np.nanmax(model):.3f} e-/s)"
    core = model > flag_sigma * noise if np.isfinite(noise) else np.zeros(img.shape, bool)
    scattered = core
    if grow_pix and core.any():                  # the ghosts' sharp arcs and edges reach beyond the smooth model
        from scipy import ndimage

        b = 8
        small = core[: core.shape[0] // b * b, : core.shape[1] // b * b].reshape(core.shape[0] // b, b, core.shape[1] // b, b).any(axis=(1, 3))
        small = ndimage.binary_dilation(small, structure=np.ones((3, 3), bool), iterations=max(int(grow_pix) // b, 1))
        scattered = np.zeros(core.shape, bool)
        scattered[: small.shape[0] * b, : small.shape[1] * b] = np.repeat(np.repeat(small, b, 0), b, 1)
        scattered |= core
    note += f"; scattered light (model > {flag_sigma:g} x noise, grown {grow_pix} px) on {scattered.mean():.2%} of the frame"
    if mask:
        out[core & ~traces] = np.nan
        note += ", masked off the traces"
    else:
        note += ", flagged in DQ"
    return out, note, scattered

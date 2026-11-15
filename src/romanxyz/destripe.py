"""Correlated read-noise ("1/f") removal for Roman WFI rate images (SAPPHIRES's 1/f cleanup, Roman geometry).

An H4RG-10 is read out in 32 channels of 128 columns of the 4096-pixel frame;
L2 science arrays drop the 4 reference pixels on each side, so in the 4088-pixel
array the channel boundaries sit at x = 128 k - 4.  Uncorrected 1/f noise
leaves two patterns:

* a different offset per channel, slowly varying along the columns, and
* row-to-row stripes within each channel (only weakly correlated between channels).

Subtracting the sigma-clipped median of each row within each channel, with
sources masked, removes both.  In grism frames the dispersion runs along the
columns, so a row median over 128 columns leaves the spectra intact (SAPPHIRES
does the same for NIRCam GRISMC).  Direct images may also take a column pass
(SAPPHIRES ``imaging/artifacts.remove_one_over_f``); grism frames must not, since a
column is a spectrum.
"""

from __future__ import annotations

import numpy as np

CHANNEL_WIDTH = 128
REFERENCE_PIXELS = 4


def channel_edges(nx: int, n_channels: int = 32) -> np.ndarray:
    """Column edges of the readout channels in a science array of width ``nx``.

    For the Roman geometry (``nx = 4088``, 32 channels) these are 0, 124, 252, ..., 3964, 4088;
    otherwise ``n_channels`` equal blocks.
    """

    n_channels = int(n_channels)
    if nx == 32 * CHANNEL_WIDTH - 2 * REFERENCE_PIXELS and n_channels == 32:
        return np.r_[0, np.arange(1, 32) * CHANNEL_WIDTH - REFERENCE_PIXELS, nx]
    return np.linspace(0, nx, n_channels + 1).astype(int)


def stripe_mask(img, good=None, nsigma: float = 3.0, npixels: int = 10, dilate: int = 2) -> np.ndarray:
    """Pixels usable for the stripe medians: finite, ``good``, and outside a dilated source mask."""

    from astropy.stats import sigma_clipped_stats
    from photutils.segmentation import detect_sources
    from photutils.utils import circular_footprint

    img = np.asarray(img, float)
    ok = np.isfinite(img) if good is None else (np.asarray(good, bool) & np.isfinite(img))
    _, med, rms = sigma_clipped_stats(img[ok][::7])
    seg = detect_sources(np.where(ok, img - med, 0.0), nsigma * rms, n_pixels=int(npixels))
    if seg is not None:
        ok &= ~seg.make_source_mask(footprint=circular_footprint(radius=int(dilate)))
    return ok


def _clipped_median(block, axis, nsigma=3.0):
    from astropy.stats import sigma_clip

    clipped = sigma_clip(block, sigma=nsigma, axis=axis, maxiters=5, masked=True)
    out = np.ma.median(clipped, axis=axis)
    return np.ma.filled(out.astype(float), 0.0)


def remove_channel_stripes(img, good=None, n_channels: int = 32, min_pixels: int = 20):
    """Subtract each row's clipped median within each readout channel; returns ``(clean, model)``.

    Rows with fewer than ``min_pixels`` usable pixels in a channel get no correction.
    """

    img = np.asarray(img, float)
    good = np.isfinite(img) if good is None else np.asarray(good, bool)
    model = np.zeros_like(img)
    for c0, c1 in zip(channel_edges(img.shape[1], n_channels)[:-1], channel_edges(img.shape[1], n_channels)[1:]):
        block = np.ma.masked_array(img[:, c0:c1], mask=~good[:, c0:c1])
        med = _clipped_median(block, axis=1)
        enough = (~block.mask).sum(axis=1) >= min_pixels
        model[:, c0:c1] = np.where(enough, med, 0.0)[:, None]
    return img - model, model


def _highpass(r, enough, window):
    """r minus its running median over the usable entries (interpolated over the unusable ones); 0 where unusable."""

    from scipy.ndimage import median_filter

    idx = np.flatnonzero(enough)
    if idx.size < max(5, window // 2):
        return np.zeros_like(r)
    smooth = np.interp(np.arange(r.size), idx, median_filter(r[idx], size=int(window), mode="nearest"))
    return np.where(enough, r - smooth, 0.0)


def remove_channel_stripes_highpass(img, good=None, n_channels: int = 32, window: int = 65, min_pixels: int = 20,
                                    offsets: bool = True):
    """High-pass 1/f (v0.4): per readout channel, the row medians minus their running median along the columns
    (``window`` rows), plus one robust offset per channel relative to the detector; returns ``(clean, model)``.

    The per-row median of :func:`remove_channel_stripes` takes the light of a large galaxy or bright-star halo that
    reaches beyond the source mask as a stripe and over-subtracts it in channel-wide boxes with straight edges (and
    leaves rows with < ``min_pixels`` usable pixels uncorrected); a halo is smooth over hundreds of rows, so the running
    median keeps it while the row-to-row 1/f stripes are removed.  In grism frames (dispersion along the columns) a
    spectrum's continuum is smooth along the columns too."""

    img = np.asarray(img, float)
    good = np.isfinite(img) if good is None else np.asarray(good, bool)
    model = np.zeros_like(img)
    edges = channel_edges(img.shape[1], n_channels)
    offs = []
    for c0, c1 in zip(edges[:-1], edges[1:]):
        block = np.ma.masked_array(img[:, c0:c1], mask=~good[:, c0:c1])
        med = _clipped_median(block, axis=1)
        enough = (~block.mask).sum(axis=1) >= min_pixels
        model[:, c0:c1] = _highpass(np.where(enough, med, np.nan), enough, window)[:, None]
        offs.append(float(np.ma.median(block)) if (~block.mask).any() else np.nan)
    if offsets and np.isfinite(offs).any():
        ref = np.nanmedian(offs)
        for (c0, c1), o in zip(zip(edges[:-1], edges[1:]), offs):
            if np.isfinite(o):
                model[:, c0:c1] += o - ref
    return img - model, model


def remove_column_stripes_highpass(img, good=None, window: int = 65, min_pixels: int = 100):
    """Column pass of the high-pass 1/f (direct images only): column medians minus their running median along x."""

    img = np.asarray(img, float)
    good = np.isfinite(img) if good is None else np.asarray(good, bool)
    block = np.ma.masked_array(img, mask=~good)
    med = _clipped_median(block, axis=0)
    enough = (~block.mask).sum(axis=0) >= min_pixels
    hp = _highpass(np.where(enough, med, np.nan), enough, window)
    return img - hp[None, :], np.broadcast_to(hp[None, :], img.shape).copy()


def remove_column_stripes(img, good=None, min_pixels: int = 100):
    """Subtract each column's clipped median (direct images only); returns ``(clean, model)``."""

    img = np.asarray(img, float)
    good = np.isfinite(img) if good is None else np.asarray(good, bool)
    block = np.ma.masked_array(img, mask=~good)
    med = _clipped_median(block, axis=0)
    enough = (~block.mask).sum(axis=0) >= min_pixels
    model = np.broadcast_to(np.where(enough, med, 0.0)[None, :], img.shape).copy()
    return img - model, model


def destripe(img, good=None, n_channels: int = 32, columns: bool = False, mask_cfg: dict | None = None,
             method: str = "median", window: int = 65):
    """Channel row stripes, then (optionally) column stripes, with sources masked; returns ``(clean, model, note)``.

    ``method``: ``median`` (per-row median per channel, the SAPPHIRES recipe) or ``highpass`` (v0.4: only the
    row-to-row / column-to-column part, :func:`remove_channel_stripes_highpass`; keeps large galaxy halos)."""

    mask_cfg = mask_cfg or {}
    ok = stripe_mask(img, good, **mask_cfg)
    hp = str(method).lower() == "highpass"
    if hp:
        clean, model = remove_channel_stripes_highpass(img, ok, n_channels, window=int(window))
    else:
        clean, model = remove_channel_stripes(img, ok, n_channels)
    note = f"1/f: row stripes removed per readout channel ({n_channels}{', high-pass %d rows' % int(window) if hp else ''})"
    if columns:
        clean, cmodel = (remove_column_stripes_highpass(clean, ok, window=int(window)) if hp else remove_column_stripes(clean, ok))
        model = model + cmodel
        note += " + column stripes"
    return clean, model, note

"""Grism sky, 2-D background and correlated-noise cleanup (port of SAPPHIRES wfss/background.py).

Order of operations is SAPPHIRES's:

1. subtract a sigma-clipped median sky built from all grism exposures of the
   same SCA (needs ``median_min_frames`` exposures; Roman sky flats will
   replace this once delivered),
2. subtract a SExtractor-estimator Background2D, with traces masked,
3. optionally remove row stripes per readout channel ("1/f").  Roman H4RGs read
   out in 32 channels of 128 columns; dispersion runs along columns, so a
   per-channel row median (traces masked) leaves the spectra untouched.  The
   NIRCam ``amplifiers=4`` branch of ``one_over_f_subtraction`` generalises to
   ``n_channels``.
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
    med = sigma_clipped_stats(np.dstack(arrays), axis=-1, sigma_upper=2.0, maxiters=10)[1]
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
    edges = np.linspace(0, sci_data.shape[1], int(n_channels) + 1).astype(int)
    for c0, c1 in zip(edges[:-1], edges[1:]):
        block = np.where(backg_mask[:, c0:c1], sci_data[:, c0:c1], np.nan)
        with np.errstate(all="ignore"):
            row_med = np.nanmedian(block, axis=1)
        model[:, c0:c1] = np.nan_to_num(row_med)[:, None]
    return sci_data - model, model


def subtract_background(sci: np.ndarray, median_sky: np.ndarray | None = None, config: dict | None = None):
    """Return ``(clean_sci, notes)``."""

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

    n_channels = int(config.get("one_over_f_channels", 0) or 0)
    if n_channels > 0:
        _, _, rms = sigma_clipped_stats(img[200:-200:4, 200:-200:4])
        segment = detect_sources(np.nan_to_num(img), rms * 5.0, n_pixels=20)
        good = np.ones(img.shape, bool) if segment is None else (segment.data == 0)
        img, _ = one_over_f_subtraction(img, backg_mask=good, n_channels=n_channels)
        notes.append(f"row stripes removed in {n_channels} channels")
    return img.astype(np.float32), "; ".join(notes)

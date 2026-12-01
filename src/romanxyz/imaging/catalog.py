"""Direct-image source catalogs for the grism handoff (ported from SAPPHIRES).

Detection is done with SEP (the Source Extractor library) so blended systems are
split into individual components; a photutils backend is kept as a fallback.
The detection, Kron photometry and table builder are carried over from
SAPPHIRES ``imaging/catalog.py`` unchanged; only the NIRCam SW/LW channel logic
is dropped and an AB magnitude column is added.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.table import Table


CATALOG_COLUMNS = ["ID", "RA", "DEC", "x", "y", "segment_flux", "area"]

#: Shape/size columns added on top of the historical minimum set.
SHAPE_COLUMNS = ["a", "b", "theta", "kron_radius", "kron_flux", "kron_fluxerr", "snr", "flux_radius", "peak", "flag"]

DEFAULT_DETECTION = {
    "backend": "sep",
    "bkg_box": (64, 64),
    "filter_size": (3, 3),
    # Calibrated in SAPPHIRES on a pure-noise field: 2.5 sigma / 8 px with the
    # matched filter gives ~24 spurious detections per 1024^2.
    "threshold_sigma": 2.5,
    "npixels": 8,
    # Roman PSF FWHM at 1.6 um is ~1.4 native pixels (0.11"/px).
    "kernel_fwhm": 1.5,
    "kernel_size": 5,
    "deblend_nthresh": 32,
    "deblend_cont": 0.001,
    "clean": False,
    "clean_param": 1.0,
    "min_snr": 5.0,
    "min_area": 0,
    # Hot pixels, cosmic rays: SEP's minarea counts pixels of the *smoothed* image, which spreads one
    # bright pixel over the kernel.  Require pixels above threshold in the unsmoothed image, and reject
    # sources whose 3x3 light sits mostly in one pixel (a star's centre pixel holds ~35-45 %).
    "min_raw_pixels": 2,          # 3 removes a third more noise but also ~1 % of real faint sources (Wang+22)
    "max_peak_fraction": 0.7,
    # Both cuts are for small sources only: SEP reports tnpix = 0 for large objects with masked
    # (saturated) cores, and the brightest stars must stay in the catalog (their traces dominate the grism).
    "junk_max_area": 32,
    # DQ flags never used for detection (L2 / romancal names).  Saturated and jump-corrected pixels keep
    # valid slopes and stay.
    "dq_mask": ["DO_NOT_USE", "DEAD", "HOT", "WARM", "TELEGRAPH", "OTHER_BAD_PIXEL", "NON_SCIENCE", "REFERENCE_PIXEL"],
    "edge_margin": 0,
    "save_segmap": False,
    # Segmentation-masked cutouts of every source (for the morphology contamination model).
    "save_thumbnails": True,
    "pixstack": 10_000_000,
    "mask_neighbours": True,           # leave other detections' pixels out of the Kron / circular apertures (test bed: blends fixed)
    "sub_object_limit": 4096,
    # AB zero point for e-/s (F158 in the Wang et al. sims, measured against MOT magnitudes).
    "zeropoint_ab": None,
}


def dq_bad(dq, names) -> np.ndarray | None:
    """True where ``dq`` carries any of the flags ``names`` (roman_datamodels pixel flag names)."""

    if dq is None or not names:
        return None
    from roman_datamodels.dqflags import pixel

    bits = 0
    for name in names:
        bits |= int(pixel[str(name).upper()].value)
    return (np.asarray(dq).astype(np.uint32) & np.uint32(bits)) > 0


def build_direct_catalog(sci: np.ndarray, header, output_path: str | Path, config: dict | None = None,
                         overwrite: bool = False, dq=None) -> Path:
    """Detect sources on a background-subtracted direct image and write an ECSV catalog.

    ``dq``: the image's data-quality array; pixels with a flag in ``dq_mask`` are ignored.
    """

    from astropy import wcs
    from astropy.io import fits

    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        return output_path
    cfg = {**DEFAULT_DETECTION, **(config or {})}
    # saturated cores: flagged SATURATED (without a DQ array: NaN; prepared images also hold masked bad pixels as NaN)
    sat_mask = dq_bad(dq, ["SATURATED"]) if dq is not None else ~np.isfinite(np.asarray(sci, dtype=float))
    flagged = dq_bad(dq, cfg.get("dq_mask"))
    if flagged is not None:
        sci = np.where(flagged, np.nan, np.asarray(sci, dtype=float))
    backend = str(cfg.get("backend", "sep")).lower()
    if backend == "sep":
        try:
            detection = _detect_with_sep(np.asarray(sci, dtype=float), cfg)
        except ImportError:
            detection = _detect_with_photutils(np.asarray(sci, dtype=float), cfg)
    elif backend == "photutils":
        detection = _detect_with_photutils(np.asarray(sci, dtype=float), cfg)
    else:
        raise ValueError(f"Unknown source-detection backend: {backend!r}")
    detection["sat_mask"] = sat_mask
    catalog = _build_table(detection, header, wcs)
    zp = cfg.get("zeropoint_ab")
    if zp is not None and len(catalog):
        with np.errstate(invalid="ignore", divide="ignore"):
            catalog["mag_ab"] = -2.5 * np.log10(np.asarray(catalog["kron_flux"], float)) + float(zp)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    catalog.write(output_path, format="ascii.ecsv", overwrite=True)
    if cfg.get("save_thumbnails") and detection.get("segmap") is not None and len(catalog):
        write_thumbnails(thumbnail_path(output_path), detection, catalog, header)
    if cfg.get("save_segmap") and detection.get("segmap") is not None:
        _write_segmap(output_path, detection["segmap"], header, fits)
    return output_path


def _finite_mask(sci: np.ndarray) -> np.ndarray:
    """True where the mosaic has no valid data (outside coverage, NaN, inf)."""

    return ~np.isfinite(sci)


def _gaussian_kernel(fwhm: float, size: int) -> np.ndarray:
    """Normalised 2-D Gaussian used as the detection matched filter."""

    size = int(size)
    if size % 2 == 0:
        size += 1
    sigma = float(fwhm) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    if sigma <= 0:
        kernel = np.zeros((size, size), dtype=np.float32)
        kernel[size // 2, size // 2] = 1.0
        return kernel
    axis = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    gy, gx = np.meshgrid(axis, axis, indexing="ij")
    kernel = np.exp(-(gx**2 + gy**2) / (2.0 * sigma**2))
    return (kernel / kernel.sum()).astype(np.float32)


def _detect_with_sep(sci: np.ndarray, cfg: dict) -> dict:
    """Detect and deblend with SEP, returning objects plus a segmentation map."""

    import sep

    sep.set_extract_pixstack(int(cfg["pixstack"]))
    try:
        sep.set_sub_object_limit(int(cfg["sub_object_limit"]))
    except AttributeError:
        # Older SEP builds do not expose this knob.
        pass

    bad = _finite_mask(sci)
    # SEP requires a native-byte-order contiguous array; FITS data is big-endian.
    data = np.ascontiguousarray(np.where(bad, 0.0, sci), dtype=np.float32)

    box = _as_pair(cfg["bkg_box"])
    filt = _as_pair(cfg["filter_size"])
    bkg = sep.Background(data, mask=bad, bw=box[0], bh=box[1], fw=filt[0], fh=filt[1])
    data_sub = data - bkg.back()
    rms = bkg.rms()

    kernel = _gaussian_kernel(cfg["kernel_fwhm"], cfg["kernel_size"])
    objects, segmap = sep.extract(
        data_sub,
        float(cfg["threshold_sigma"]),
        err=rms,
        mask=bad,
        minarea=int(cfg["npixels"]),
        filter_kernel=kernel,
        filter_type="matched",
        deblend_nthresh=int(cfg["deblend_nthresh"]),
        deblend_cont=float(cfg["deblend_cont"]),
        clean=bool(cfg["clean"]),
        clean_param=float(cfg["clean_param"]),
        segmentation_map=True,
    )

    x = np.asarray(objects["x"], dtype=float)
    y = np.asarray(objects["y"], dtype=float)
    a = np.asarray(objects["a"], dtype=float)
    b = np.asarray(objects["b"], dtype=float)
    theta = np.asarray(objects["theta"], dtype=float)
    npix = np.asarray(objects["npix"], dtype=float)

    kron_radius, kron_flux, kron_fluxerr, snr, flux_radius = _sep_photometry(
        sep, data_sub, rms, bad, objects, x, y, a, b, theta,
        segmap=np.ascontiguousarray(segmap, dtype=np.int32) if cfg.get("mask_neighbours", False) else None,
    )

    return {
        "x": x,
        "y": y,
        "flux": np.asarray(objects["flux"], dtype=float),
        "area": npix,
        "a": a,
        "b": b,
        "theta": theta,
        "kron_radius": kron_radius,
        "kron_flux": kron_flux,
        "kron_fluxerr": kron_fluxerr,
        "snr": snr,
        "flux_radius": flux_radius,
        "peak": np.asarray(objects["peak"], dtype=float),
        "raw_npix": np.asarray(objects["tnpix"], dtype=float),
        "flag": np.asarray(objects["flag"], dtype=int),
        "segmap": np.asarray(segmap, dtype=np.int32),
        "data_sub": data_sub,
        "label": np.arange(1, len(x) + 1),
        "shape": sci.shape,
        "cfg": cfg,
    }


#: SExtractor FLUX_AUTO conventions: the Kron aperture is 2.5 Kron radii, with
#: a circular floor for sources too small for the ellipse to be meaningful.
KRON_SCALE = 2.5
MIN_KRON_RADIUS = 1.75
CIRCULAR_FLOOR_RADIUS = 3.5


def _sep_photometry(sep, data_sub, rms, bad, objects, x, y, a, b, theta, segmap=None):
    """Kron flux, its uncertainty, SNR, Kron radius and half-light radius.

    The SNR is what the bright-source cut is applied to, so the flux has to be
    a real aperture measurement with a propagated error, not the raw segment
    sum (which has no uncertainty attached).

    With ``segmap`` (source_detection ``mask_neighbours``) the pixels of other detections are left out of every
    aperture (SExtractor's neighbour masking): a faint galaxy beside a bright star otherwise gets the star's light.
    """

    n = len(x)
    nan = lambda: np.full(n, np.nan)  # noqa: E731 - terse on purpose
    kron_radius, flux, fluxerr, flux_radius = nan(), nan(), nan(), nan()
    if n == 0:
        return kron_radius, flux, fluxerr, nan(), flux_radius
    ids = np.arange(1, n + 1, dtype=np.int32)          # sep.extract labels objects 1..n in its segmentation map

    def seg(sel=None):
        if segmap is None:
            return {}
        return {"segmap": segmap, "seg_id": ids if sel is None else ids[sel]}

    try:
        kron_radius, _ = sep.kron_radius(data_sub, x, y, a, b, theta, 6.0, mask=bad, **seg())
        kron_radius = np.asarray(kron_radius, dtype=float)
    except Exception:
        kron_radius = nan()

    radii = KRON_SCALE * kron_radius
    elliptical = np.isfinite(radii) & (kron_radius > MIN_KRON_RADIUS)
    if np.any(elliptical):
        try:
            f, fe, _ = sep.sum_ellipse(
                data_sub, x[elliptical], y[elliptical], a[elliptical], b[elliptical], theta[elliptical],
                radii[elliptical], err=rms, mask=bad, subpix=1, **seg(elliptical),
            )
            flux[elliptical], fluxerr[elliptical] = f, fe
        except Exception:
            elliptical[:] = False

    # Everything else gets the circular floor aperture.
    circular = ~elliptical
    if np.any(circular):
        try:
            f, fe, _ = sep.sum_circle(
                data_sub, x[circular], y[circular], CIRCULAR_FLOOR_RADIUS, err=rms, mask=bad, subpix=1, **seg(circular),
            )
            flux[circular], fluxerr[circular] = f, fe
        except Exception:
            pass

    with np.errstate(invalid="ignore", divide="ignore"):
        snr = np.where(np.isfinite(fluxerr) & (fluxerr > 0), flux / fluxerr, np.nan)

    try:
        flux_radius, _ = sep.flux_radius(data_sub, x, y, 6.0 * a, 0.5, normflux=objects["flux"], subpix=5, **seg())
        flux_radius = np.asarray(flux_radius, dtype=float)
    except Exception:
        flux_radius = nan()

    return kron_radius, flux, fluxerr, snr, flux_radius


def _detect_with_photutils(sci: np.ndarray, cfg: dict) -> dict:
    """Fallback backend: photutils detection *with* convolution and deblending."""

    from astropy.convolution import Gaussian2DKernel, convolve
    from photutils.background import Background2D, MedianBackground
    from photutils.segmentation import SourceCatalog, deblend_sources, detect_sources

    bad = _finite_mask(sci)
    data = np.where(bad, 0.0, sci)

    bkg = Background2D(
        data,
        _as_pair(cfg["bkg_box"]),
        filter_size=_as_pair(cfg["filter_size"]),
        bkg_estimator=MedianBackground(),
        coverage_mask=bad,
        fill_value=0.0,
    )
    data_sub = data - bkg.background
    threshold = float(cfg["threshold_sigma"]) * bkg.background_rms

    sigma = float(cfg["kernel_fwhm"]) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    kernel = Gaussian2DKernel(sigma, x_size=int(cfg["kernel_size"]), y_size=int(cfg["kernel_size"]))
    convolved = convolve(data_sub, kernel, mask=bad)

    segment = _call_compat(detect_sources, convolved, threshold, mask=bad, n_pixels=int(cfg["npixels"]))
    if segment is None:
        return {"x": np.array([]), "y": np.array([]), "flux": np.array([]), "area": np.array([]), "segmap": None, "shape": sci.shape, "cfg": cfg}

    segment = _call_compat(
        deblend_sources,
        convolved,
        segment,
        progress_bar=False,
        n_pixels=int(cfg["npixels"]),
        n_levels=int(cfg["deblend_nthresh"]),
        contrast=float(cfg["deblend_cont"]),
    )
    cat = SourceCatalog(data_sub, segment, convolved_data=convolved, mask=bad, error=bkg.background_rms)
    xc = np.asarray(_attr_compat(cat, "x_centroid", "xcentroid"), dtype=float)
    yc = np.asarray(_attr_compat(cat, "y_centroid", "ycentroid"), dtype=float)
    if str(cfg.get("centroid", "barycenter")) == "win":
        # v0.4: windowed centroid (SExtractor XWIN): a bright star's segment stretched along its spikes can put the
        # barycentre several px off the core; fall back to the barycentre where the windowed centroid fails
        try:
            cw = np.asarray(cat.centroid_win, dtype=float).reshape(-1, 2)
            ok = np.isfinite(cw).all(axis=1) & (np.hypot(cw[:, 0] - xc, cw[:, 1] - yc) < 20)
            xc, yc = np.where(ok, cw[:, 0], xc), np.where(ok, cw[:, 1], yc)
        except Exception:  # noqa: BLE001
            pass

    return {
        "x": xc,
        "y": yc,
        "flux": np.asarray(cat.segment_flux, dtype=float),
        "area": np.asarray(cat.area.value, dtype=float),
        "a": np.asarray(_unitless(_attr_compat(cat, "semimajor_axis", "semimajor_sigma")), dtype=float),
        "b": np.asarray(_unitless(_attr_compat(cat, "semiminor_axis", "semiminor_sigma")), dtype=float),
        "theta": np.asarray(cat.orientation.to("rad").value, dtype=float),
        "kron_radius": np.asarray(cat.kron_radius, dtype=float),
        "kron_flux": np.asarray(_unitless(cat.kron_flux), dtype=float),
        "kron_fluxerr": np.asarray(_unitless(cat.kron_fluxerr), dtype=float),
        "snr": _safe_ratio(_unitless(cat.kron_flux), _unitless(cat.kron_fluxerr)),
        "flux_radius": np.asarray(_unitless(_flux_radius_compat(cat)), dtype=float),
        "peak": np.asarray(cat.max_value, dtype=float),
        "flag": np.zeros(len(cat), dtype=int),
        "segmap": np.asarray(segment.data, dtype=np.int32),
        "data_sub": data_sub,
        "label": np.asarray(cat.label, dtype=int),
        "shape": sci.shape,
        "cfg": cfg,
    }


def peak_fraction(data_sub, x, y) -> np.ndarray:
    """Share of each source's 3x3 light (around its brightest pixel within +-2 px) in that one pixel."""

    n = len(x)
    out = np.full(n, np.nan)
    if data_sub is None or n == 0:
        return out
    ny, nx = data_sub.shape
    for i, (xi, yi) in enumerate(zip(np.asarray(x, float), np.asarray(y, float))):
        if not (np.isfinite(xi) and np.isfinite(yi)):
            continue
        cx, cy = int(round(xi)), int(round(yi))
        y0, x0 = max(cy - 2, 1), max(cx - 2, 1)
        win = data_sub[y0:min(cy + 3, ny - 1), x0:min(cx + 3, nx - 1)]
        if win.size == 0:
            continue
        jy, jx = np.unravel_index(int(np.nanargmax(win)), win.shape)
        py, px = y0 + jy, x0 + jx
        box = data_sub[py - 1:py + 2, px - 1:px + 2]
        tot = float(np.nansum(np.clip(box, 0, None)))
        out[i] = float(data_sub[py, px]) / tot if tot > 0 else np.nan
    return out


def saturated_core(sat_mask, x, y, radius: int = 2) -> np.ndarray:
    """True for sources with a saturated (NaN or SATURATED-flagged) pixel within ``radius`` of their centre;
    their Kron fluxes are lower limits."""

    out = np.zeros(len(x), dtype=bool)
    if sat_mask is None:
        return out
    ny, nx = sat_mask.shape
    for i, (xi, yi) in enumerate(zip(np.asarray(x, float), np.asarray(y, float))):
        if np.isfinite(xi) and np.isfinite(yi):
            cx, cy = int(round(xi)), int(round(yi))
            out[i] = bool(sat_mask[max(cy - radius, 0):min(cy + radius + 1, ny), max(cx - radius, 0):min(cx + radius + 1, nx)].any())
    return out


def saturated_pixels(sat_mask, segmap, labels, n: int) -> np.ndarray:
    """Saturated pixels in each source's segment: grows monotonically with a saturated star's flux."""

    if sat_mask is None or segmap is None or labels is None:
        return np.zeros(n)
    counts = np.bincount(segmap[sat_mask].ravel(), minlength=int(segmap.max()) + 1)
    return counts[np.asarray(labels, int)].astype(float)


def _fill_saturated_photometry(detection: dict) -> None:
    """A saturated star's Kron aperture can come out NaN (masked core): use its segment flux, a lower limit,
    with the noise of ``area`` background pixels, so that it is not dropped by the S/N cut."""

    if not detection["saturated"].any() or detection.get("data_sub") is None:
        return
    sat = detection["saturated"] & ~np.isfinite(np.asarray(detection["snr"], float))
    if not sat.any():
        return
    d = detection["data_sub"]
    v = d[::8, ::8][np.isfinite(d[::8, ::8])]
    rms = 1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size else np.nan
    flux = np.asarray(detection["flux"], float)[sat]
    err = rms * np.sqrt(np.asarray(detection["area"], float)[sat])
    for key, val in (("kron_flux", flux), ("kron_fluxerr", err), ("snr", flux / err)):
        arr = np.asarray(detection[key], float).copy()
        arr[sat] = val
        detection[key] = arr


def _build_table(detection: dict, header, wcs) -> Table:
    """Assemble the ECSV catalog, applying area and edge cuts."""

    cfg = detection["cfg"]
    x = detection["x"]
    y = detection["y"]

    keep = np.isfinite(x) & np.isfinite(y)
    min_area = int(cfg.get("min_area", 0))
    if min_area > 0 and len(detection.get("area", [])):
        keep &= np.asarray(detection["area"], dtype=float) >= min_area
    detection["saturated"] = saturated_core(detection.get("sat_mask"), x, y)
    detection["sat_npix"] = saturated_pixels(detection.get("sat_mask"), detection.get("segmap"), detection.get("label"), len(x))
    _fill_saturated_photometry(detection)
    # Bright-source cut. WFSS extraction costs seconds per source, so a
    # low-SNR tail dominates the run for spectra that are not usable anyway.
    min_snr = float(cfg.get("min_snr", 0.0) or 0.0)
    if min_snr > 0 and "snr" in detection:
        snr = np.asarray(detection["snr"], dtype=float)
        keep &= np.isfinite(snr) & (snr >= min_snr)
    margin = int(cfg.get("edge_margin", 0))
    if margin > 0:
        ny, nx = detection["shape"]
        keep &= (x >= margin) & (x < nx - margin) & (y >= margin) & (y < ny - margin)
    detection["peak_frac"] = peak_fraction(detection.get("data_sub"), x, y)
    small = np.asarray(detection.get("area", np.zeros(len(x))), dtype=float) < float(cfg.get("junk_max_area", 32))
    n_before = int(keep.sum())
    max_pf = cfg.get("max_peak_fraction")
    if max_pf is not None and np.isfinite(detection["peak_frac"]).any():
        keep &= ~(small & (detection["peak_frac"] > float(max_pf)))
    n_after_peak = int(keep.sum())
    min_raw = int(cfg.get("min_raw_pixels", 0) or 0)
    if min_raw > 0 and "raw_npix" in detection:
        keep &= ~small | (np.asarray(detection["raw_npix"], dtype=float) >= min_raw)
    rejected = {"single_pixel_peak": n_before - n_after_peak, "few_raw_pixels": n_after_peak - int(keep.sum())}

    columns = CATALOG_COLUMNS + [name for name in SHAPE_COLUMNS if name in detection]
    if not np.any(keep):
        dtypes = [int] + [float] * (len(columns) - 1)
        return Table(names=columns, dtype=dtypes)

    x = x[keep]
    y = y[keep]
    image_wcs = wcs.WCS(header)
    sky = wcs.utils.pixel_to_skycoord(x, y, image_wcs)

    catalog = Table()
    # IDs are 1-based, contiguous, and integer: they are matched as strings
    # downstream and parsed back out of filenames, so they must not contain
    # underscores or be floats.
    catalog["ID"] = np.arange(1, len(x) + 1, dtype=int)
    catalog["RA"] = sky.ra.deg
    catalog["DEC"] = sky.dec.deg
    catalog["x"] = x
    catalog["y"] = y
    catalog["segment_flux"] = np.asarray(detection["flux"], dtype=float)[keep]
    catalog["area"] = np.asarray(detection["area"], dtype=float)[keep]
    catalog["peak_frac"] = np.asarray(detection["peak_frac"], dtype=float)[keep]
    if "raw_npix" in detection:
        catalog["raw_npix"] = np.asarray(detection["raw_npix"], dtype=float)[keep]
    for name in SHAPE_COLUMNS:
        if name in detection:
            catalog[name] = np.asarray(detection[name])[keep]
    catalog["saturated"] = np.asarray(detection["saturated"], dtype=bool)[keep]
    catalog["sat_npix"] = np.asarray(detection["sat_npix"], dtype=float)[keep]
    if "label" in detection:
        catalog["seg_id"] = np.asarray(detection["label"], dtype=int)[keep]

    catalog.meta["detection"] = {
        key: value for key, value in cfg.items() if key not in ("pixstack", "sub_object_limit")
    }
    catalog.meta["n_detected"] = int(len(detection["x"]))
    catalog.meta["n_kept"] = int(len(x))
    catalog.meta["n_rejected"] = rejected
    return catalog


def thumbnail_path(catalog_path) -> Path:
    return Path(catalog_path).with_name(Path(catalog_path).stem + "_thumbs.npz")


def write_thumbnails(path, detection: dict, catalog: Table, header) -> Path:
    """Segmentation-masked, background-subtracted cutout of every catalogued source, with the local Jacobian.

    Arrays: ``ids`` (catalog ID), ``box`` (x, y of the cutout corner), ``center``
    (source x, y), ``shape``, ``offset`` into the flat ``data``, ``jac`` (dE/dx,
    dE/dy, dN/dx, dN/dy in arcsec/px).
    """

    from scipy import ndimage

    from ..grism.extract2d import local_jacobians

    seg = detection["segmap"]
    data = np.asarray(detection["data_sub"], np.float32)
    slices = ndimage.find_objects(seg)
    rows, flat, off = [], [], 0
    for r in catalog:
        sl = slices[int(r["seg_id"]) - 1] if int(r["seg_id"]) - 1 < len(slices) else None
        if sl is None:
            continue
        ys, xs = slice(max(sl[0].start - 1, 0), sl[0].stop + 1), slice(max(sl[1].start - 1, 0), sl[1].stop + 1)
        cut = np.where(seg[ys, xs] == int(r["seg_id"]), data[ys, xs], 0.0).clip(0.0)
        rows.append((int(r["ID"]), xs.start, ys.start, float(r["x"]), float(r["y"]), cut.shape[0], cut.shape[1], off))
        flat.append(cut.ravel())
        off += cut.size
    if not rows:
        return Path(path)
    r = np.array(rows, dtype=float)
    jac = local_jacobians(header, r[:, 3], r[:, 4])
    np.savez(path, ids=r[:, 0].astype(int), box=r[:, 1:3], center=r[:, 3:5], shape=r[:, 5:7].astype(int),
             offset=r[:, 7].astype(int), data=np.concatenate(flat).astype(np.float32), jac=jac)
    return Path(path)


def merge_thumbnails(merged: Table, catalogs: dict, out_path) -> Path | None:
    """Thumbnails of the merged catalog: each source's cutout from its detecting exposure, keyed by the merged ID.

    ``catalogs`` maps ``src_exposure`` (pair key) to that exposure's catalog path.
    """

    parts, n = {}, 0
    ids, box, center, shape, offset, jac, data = [], [], [], [], [], [], []
    for row in merged:
        key = str(row["src_exposure"])
        if key not in parts:
            tp = thumbnail_path(catalogs.get(key, ""))
            parts[key] = None
            if catalogs.get(key) and tp.exists():
                with np.load(tp) as f:   # read every array once: indexing the lazy archive re-reads it each time
                    z = {name: f[name] for name in f.files}
                parts[key] = {"npz": z, "index": {int(v): k for k, v in enumerate(z["ids"])}}
        part = parts[key]
        if part is None or int(row["exp_id"]) not in part["index"]:
            continue
        k = part["index"][int(row["exp_id"])]
        z = part["npz"]
        ny, nx = (int(v) for v in z["shape"][k])
        a = int(z["offset"][k])
        ids.append(int(row["ID"]))
        box.append(z["box"][k])
        center.append(z["center"][k])
        shape.append((ny, nx))
        offset.append(n)
        jac.append(z["jac"][k])
        data.append(z["data"][a:a + ny * nx])
        n += ny * nx
    if not ids:
        return None
    np.savez(out_path, ids=np.array(ids), box=np.array(box), center=np.array(center), shape=np.array(shape),
             offset=np.array(offset), data=np.concatenate(data).astype(np.float32), jac=np.array(jac))
    return Path(out_path)


def _write_segmap(output_path: Path, segmap: np.ndarray, header, fits) -> Path:
    """Save the segmentation map next to the catalog for visual inspection."""

    segmap_path = output_path.with_name(output_path.stem + "_segmap.fits")
    hdu = fits.PrimaryHDU(data=np.asarray(segmap, dtype=np.int32))
    for key in ("CTYPE1", "CTYPE2", "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "CDELT1", "CDELT2"):
        if key in header:
            hdu.header[key] = header[key]
    hdu.header["EXTNAME"] = "SEGMAP"
    hdu.writeto(segmap_path, overwrite=True)
    return segmap_path


def _call_compat(func, *args, **kwargs):
    """Call a photutils function, renaming args across the 2.x/3.x boundary.

    photutils 3.0 renamed ``npixels``->``n_pixels`` and ``nlevels``->``n_levels``
    and deprecated the old spellings; older releases only accept the old ones.
    """

    renames = {"n_pixels": "npixels", "n_levels": "nlevels"}
    try:
        return func(*args, **kwargs)
    except TypeError:
        legacy = {renames.get(key, key): value for key, value in kwargs.items()}
        return func(*args, **legacy)


def _attr_compat(obj, *names):
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    raise AttributeError(f"none of {names} found on {type(obj).__name__}")


def _flux_radius_compat(cat):
    """Half-light radius across the photutils 2.x/3.x method rename."""

    for name in ("flux_radius", "fluxfrac_radius"):
        method = getattr(cat, name, None)
        if callable(method):
            return method(0.5)
    return np.full(len(cat), np.nan)


def _unitless(value):
    return value.value if hasattr(value, "value") else value


def _safe_ratio(numerator, denominator) -> np.ndarray:
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isfinite(denominator) & (denominator > 0), numerator / denominator, np.nan)


def _as_pair(value) -> tuple[int, int]:
    if np.isscalar(value):
        return int(value), int(value)
    seq = tuple(int(v) for v in value)
    return (seq[0], seq[0]) if len(seq) == 1 else (seq[0], seq[1])


# --------------------------------------------------------------------------
# tiled mosaics
# --------------------------------------------------------------------------


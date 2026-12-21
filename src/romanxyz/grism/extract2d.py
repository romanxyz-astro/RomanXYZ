"""2-D spectral extraction and coaddition (port of SAPPHIRES wfss/extract2d.py).

Kept from SAPPHIRES: per-frame aperture cutouts interpolated along the trace
(``extract_2d_spec``), the vectorised interior gather, flux calibration, the
cumulative-sum resampling onto a common wavelength grid, and the sigma-clipped
inverse-variance coadd (``_combine_2d_source``).  Products keep the SAPPHIRES
layout: ``SPEC2D / WHT2D / COV2D / LINE2D / STATS``.

Roman specifics:
* only the GRISMC branch is used -- dispersion runs along detector columns;
* the detector is 4088 px (no hard-coded 2047);
* traces come from :mod:`romanxyz.grism.trace` instead of DISP/DISPL tables;
* flux is f_lambda in units of 1e-17 erg/s/cm^2/A:
  ``f = C / (S(lambda) * dlambda/dpix)`` with S in e-/s per (erg/s/cm^2/A).
"""

from __future__ import annotations

import contextlib
import os
import time
import traceback
import warnings
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .. import __version__, run_user
from ..parallel import pool_context, worker_pool_initializer
from .contamination import relative_error2_of

_STATE: dict = {}

#: Grism frames kept open per worker (LRU; ``extraction.frame_cache_frames``).  Entries are memory maps (plus the
# frame's contamination-spectra table, memory-mapped from the plane cache), so a worker's resident size grows with
# the pages it has touched in every open frame: the bound keeps it at a few hundred MB.  A source on more frames
# than this re-opens them, which is cheap with the plane cache (memory maps; header and WCS are kept separately).
FRAME_CACHE_FRAMES = 24
#: Frame headers + celestial WCS kept per worker (small; building a WCS costs ~30 ms).
FRAME_META_MAX_ENTRIES = 2048
SOURCES_PER_TASK = 64


def extract_2d_spec(img, wrange, x0, y0, dxs, dys, wave, img_wht, img_dq, img_line=None, aper: int = 10, npix: int = 4088,
                    edge: int = 4, img_contam=None, continuum: dict | None = None, filter_continuum: bool = True,
                    img_contam_err=None, img_err=None):
    """Extract a single-frame 2-D spectrum along a precomputed trace (GRISMC branch).

    Each detector row ``y0 + dys`` gives one sample; across the trace the
    aperture ``x_on - aper ... x_on + aper`` is sampled by linear interpolation
    between neighbouring detector columns with fractional weight ``w`` (the
    SAPPHIRES gather).  Noise is propagated exactly for that operation:

    * ``WHT2D = 1 / VAR`` with ``VAR = (1 - w)^2 v_lo + w^2 v_hi``;
    * ``COVX2D[k] = w (1 - w) v_shared`` -- the covariance between aperture
      rows ``k`` and ``k + 1``, which share one detector pixel.

    ``LINE2D`` comes from ``img_line`` (an image-level EMLINE map) when given;
    otherwise SAPPHIRES's gapped median is applied along wavelength in the
    rectified cutout, which follows tilted Roman traces (``filter_continuum=False``
    leaves that to :func:`apply_sensitivity`, which filters the flux-calibrated
    cutout instead).  ``img_contam`` (the contamination model) is cut out with
    the same weights.

    ``img_contam_err`` (the model's 1-sigma uncertainty) is cut out with the
    same weights into ``CONTAMERR2D``: within one contaminating source the model
    error is systematic, so it is interpolated, not added in quadrature.

    ``img_wht=None`` with ``img_err`` takes the variance from the 1-sigma ERR plane instead.  Only the sampled
    pixels of each plane are read, so memory-mapped full frames cost a few rows of I/O per source.

    Returns an HDUList with ``SPEC2D, WHT2D, COVX2D, DQ2D, LINE2D, CONTAM2D, CONTAMERR2D``
    (shape ``aperture x n_rows``) and a ``WAVE`` table (one row per sample).
    """

    from astropy.io import fits
    from astropy.table import Table

    filter_in_trace = img_line is None
    img_line = img if img_line is None else img_line
    w_min, w_max = wrange
    x_on = np.asarray(dxs) + x0
    y_on = np.asarray(dys) + y0
    wave = np.asarray(wave)
    aper_pix = int(aper)
    sel = np.where((wave >= w_min) & (wave <= w_max) & (x_on >= aper_pix + 1) & (x_on <= npix - 2 - aper_pix)
                   & (y_on >= edge) & (y_on <= npix - 1 - edge))[0]
    if len(sel) <= 20:
        raise ValueError("No spectrum can be extracted from the 2D image")

    aperture_len = aper_pix * 2 + 1
    xs = x_on[sel]
    rows = np.rint(y_on[sel]).astype(int)[:, None]
    floor = np.floor(xs)
    frac = (xs - floor)[:, None]
    base = (floor.astype(int) - aper_pix)[:, None] + np.arange(aperture_len)[None, :]

    def gather(plane, fill):
        ncol = plane.shape[1]
        lo_ok = (base >= 0) & (base < ncol)
        hi_ok = (base + 1 >= 0) & (base + 1 < ncol)
        lo = np.where(lo_ok, plane[rows, np.clip(base, 0, ncol - 1)], fill)
        hi = np.where(hi_ok, plane[rows, np.clip(base + 1, 0, ncol - 1)], fill)
        return lo.astype(float), hi.astype(float)

    def blend(plane, fill=np.nan):
        if plane is None:
            return np.zeros(base.shape)
        lo, hi = gather(plane, fill)
        return (1.0 - frac) * lo + frac * hi

    # only the sampled pixels are read (``img`` and friends may be memory-mapped full frames)
    spec, line, contam, contam_err = blend(img), blend(img_line), blend(img_contam, 0.0), blend(img_contam_err, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        if img_wht is None:          # variance from the ERR plane
            v_lo, v_hi = (np.where(np.isfinite(e) & (e > 0), e * e, np.inf) for e in gather(img_err, np.nan))
        else:
            v_lo, v_hi = (np.where(np.isfinite(w) & (w > 0), 1.0 / w, np.inf) for w in gather(img_wht, 0.0))
    var = (1.0 - frac) ** 2 * v_lo + frac ** 2 * v_hi
    covx = np.zeros_like(var)
    covx[:, :-1] = frac * (1.0 - frac) * v_hi[:, :-1]  # rows k and k+1 share detector pixel base_k + 1
    covx[~np.isfinite(covx)] = 0.0
    d_lo, d_hi = gather(img_dq, 1)
    # keep any flagged neighbour's bits (bitwise); off-detector = DO_NOT_USE; bit 31 does not fit int32
    dq = ((d_lo.astype(np.int64) | d_hi.astype(np.int64)) & 0x7FFFFFFF).astype(np.int32)
    with np.errstate(divide="ignore"):
        wht = np.where(np.isfinite(var) & (var > 0), 1.0 / var, 0.0)

    if filter_in_trace:
        line = spec - trace_continuum(spec, continuum) if filter_continuum else spec.copy()

    hdu = fits.PrimaryHDU()
    hdu.header["x0"] = (round(float(x0), 4), "source x in grism frame (0-indexed)")
    hdu.header["y0"] = (round(float(y0), 4), "source y in grism frame (0-indexed)")
    hdu_sci = fits.ImageHDU(np.float32(spec.T), name="SPEC2D")
    hdu_sci.header["aperture"] = (aper, "aperture half-width [pix]")
    hdu_sci.header["diff_x"] = (round(float(xs[0]), 4), "detector x of first sample")
    hdu_sci.header["diff_y"] = (round(float(y_on[sel][0]), 4), "detector y of first sample")
    dlam = np.abs(np.gradient(wave[sel])) * 1e4
    tb_wave = Table(data=[wave[sel], xs, y_on[sel], np.asarray(dxs)[sel], np.asarray(dys)[sel], frac[:, 0], dlam],
                    names=["wavelength", "xs", "ys", "dxs", "dys", "frac", "dlam"])
    tb_wave["wavelength"].unit, tb_wave["dlam"].unit = "um", "Angstrom/pix"
    return fits.HDUList([hdu, hdu_sci, fits.ImageHDU(np.float32(wht.T), name="WHT2D"), fits.ImageHDU(np.float32(covx.T), name="COVX2D"),
                         fits.ImageHDU(np.int32(dq.T), name="DQ2D"), fits.ImageHDU(np.float32(line.T), name="LINE2D"),
                         fits.ImageHDU(np.float32(contam.T), name="CONTAM2D"),
                         fits.ImageHDU(np.float32(contam_err.T), name="CONTAMERR2D"), fits.BinTableHDU(tb_wave, name="WAVE")])


def trace_continuum(spec, config: dict | None = None, mask=None):
    """SAPPHIRES's gapped running median, along wavelength in the rectified frame.

    ``spec`` is (n_wave, aperture).  Two passes as in ``continuum.emline_map``:
    a gapped median, then a short median of the image with >2 sigma line pixels
    replaced by a long median.

    ``mask`` (n_wave,): samples known to hold lines (:func:`romanxyz.grism.linevet.stack_line_mask`) -- in-painted
    first (straight line through the medians of ``inpaint_side`` unmasked samples either side), so the medians never see
    them (a line at per-pixel S/N ~1 otherwise lifts the running median and loses 10-30% of its flux).
    """

    from scipy import ndimage

    config = config or {}
    l_box, l_mask = int(config.get("l_box", 25)), int(config.get("l_mask", 5))
    long_box, short_box = int(config.get("long_box", 150)), int(config.get("short_box", 51))
    data = np.array(spec, dtype=float)
    # Missing samples (band edges, flagged pixels) are filled from their finite
    # neighbours, constant beyond the ends, so they do not pull the medians to zero.
    idx = np.arange(data.shape[0])
    for k in range(data.shape[1]):
        good = np.isfinite(data[:, k])
        if not good.any():
            data[:, k] = 0.0
        elif not good.all():
            data[:, k] = np.interp(idx, idx[good], data[good, k])
    if mask is not None and np.any(mask):
        from .linevet import inpaint_runs

        data = inpaint_runs(data, np.asarray(mask, bool), int(config.get("inpaint_side", 25)))
    footprint = np.ones((2 * l_box + 1, 1))
    footprint[l_box - l_mask:l_box + l_mask + 1] = 0
    first = data - ndimage.median_filter(data, footprint=footprint, mode="reflect")
    mad = 1.4826 * np.median(np.abs(first - np.median(first)))
    high = np.abs(first) > 2.0 * (mad if mad > 0 else np.inf)
    ms = float(config.get("line_mask_sigma", 0) or 0)
    if ms > 0:
        # Faint lines: per-pixel S/N ~1-3, so the 2-sigma pixel test misses them and the running median rides up under
        # the line -- a small bias per sample that, summed over a resolved line, removes ~1/4 of its flux.  Flag them
        # in the spectrum collapsed over the central rows and smoothed over a line width, and mask whole columns.
        q = int(config.get("line_mask_rows", 4))
        c = data.shape[1] // 2
        col = np.sum(first[:, max(c - q, 0):c + q + 1], axis=1)
        sm = ndimage.uniform_filter1d(col, max(int(config.get("line_mask_width", 5)), 1), mode="reflect")
        noise = 1.4826 * np.median(np.abs(sm - np.median(sm)))
        if noise > 0:
            lines = ndimage.binary_dilation(sm > ms * noise, iterations=max(int(config.get("line_mask_grow", l_mask)), 1))
            high |= lines[:, None]
    long_med = _column_median(data, long_box)
    cleaned = np.where(high, long_med, data)
    return _column_median(cleaned, short_box)


def _column_median(data, size: int):
    """``ndimage.median_filter(data, size=(size, 1), mode="reflect")``, column by column: scipy's 1-D rank filter
    is a running median (about 20x faster for these boxes) and gives the same values."""

    from scipy import ndimage

    out = np.empty_like(data)
    for k in range(data.shape[1]):
        out[:, k] = ndimage.median_filter(data[:, k], size=size, mode="reflect")
    return out


def apply_sensitivity(hdul, sens_values, flux_scale: float = 1e-17, min_relative: float = 0.05,
                      continuum: dict | None = None):
    """Counts -> f_lambda in ``flux_scale`` erg/s/cm^2/A per pixel.

    Samples where the sensitivity is below ``min_relative`` of its peak (band
    edges) are masked: dividing by a vanishing curve only amplifies noise.
    With ``continuum`` (the ``grism.continuum`` settings), ``LINE2D`` is
    recomputed as ``SPEC2D - trace_continuum(SPEC2D)`` on the calibrated
    cutout.  In f_lambda the continuum is smooth; in counts it carries the
    sensitivity curve, whose knees a running median does not follow.
    """

    wave = np.asarray(hdul["WAVE"].data["wavelength"], dtype=float)
    dlam = np.abs(np.gradient(wave)) * 1e4  # A per pixel along the trace
    sens_values = np.asarray(sens_values, dtype=float)
    peak = np.nanmax(sens_values) if sens_values.size else 0.0
    sens_values = np.where(sens_values >= min_relative * peak, sens_values, 0.0)
    conv = sens_values * dlam * flux_scale
    with np.errstate(invalid="ignore", divide="ignore"):
        inv = np.where(conv > 0, 1.0 / conv, np.nan)
    hdul["SPEC2D"].data = (hdul["SPEC2D"].data * inv).astype(np.float32)
    hdul["LINE2D"].data = (hdul["LINE2D"].data * inv).astype(np.float32)
    for ext in ("CONTAM2D", "CONTAMERR2D"):
        if ext in hdul:
            hdul[ext].data = (hdul[ext].data * inv).astype(np.float32)
    if continuum is not None:
        filter_line2d(hdul, continuum)
    hdul["WHT2D"].data = np.nan_to_num(hdul["WHT2D"].data * np.where(conv > 0, conv, 0.0) ** 2).astype(np.float32)
    if "COVX2D" in hdul:
        hdul["COVX2D"].data = np.nan_to_num(hdul["COVX2D"].data * np.where(conv > 0, inv, 0.0) ** 2).astype(np.float32)
    for ext in ("SPEC2D", "LINE2D", "CONTAM2D", "CONTAMERR2D"):
        if ext in hdul:
            hdul[ext].header["BUNIT"] = (f"{flux_scale:g} erg/s/cm2/A", "f_lambda per pixel")


def filter_line2d(hdul, continuum: dict, intervals=()):
    """``LINE2D = SPEC2D (- CONTAM2D) - trace_continuum(...)`` on a flux-calibrated exposure cutout, with the samples
    inside ``intervals`` ((lo_A, hi_A): the source's line mask) in-painted before the medians."""

    spec = np.asarray(hdul["SPEC2D"].data, dtype=float).T  # (n_wave, aperture)
    if continuum.get("decontaminate", False) and "CONTAM2D" in hdul:
        # filter the decontaminated spectrum: neighbours' traces starting / ending in the window otherwise bend the
        # running-median continuum under the line (the model removes ~90% of the contamination per exposure)
        spec = spec - np.nan_to_num(np.asarray(hdul["CONTAM2D"].data, dtype=float).T)
    mask = None
    if intervals:
        from .linevet import intervals_mask

        mask = intervals_mask(np.asarray(hdul["WAVE"].data["wavelength"], float) * 1e4, intervals)
    hdul["LINE2D"].data = (spec - trace_continuum(spec, continuum, mask=mask)).T.astype(np.float32)


def source_line_mask(fits_list, continuum: dict, source_id=None) -> dict:
    """The source's line mask (:func:`romanxyz.grism.linevet.stack_line_mask`) from its flux-calibrated exposures,
    with the ``mask_redshifts`` of ``source_id`` (loaded once per worker into ``_STATE``)."""

    from .linevet import MASK_DEFAULTS, exposure_columns, load_redshift_tables, stack_line_mask

    c = {**MASK_DEFAULTS, **(continuum or {})}
    zs = ()
    if c.get("mask_redshifts"):
        if "mask_z" not in _STATE:
            _STATE["mask_z"] = load_redshift_tables(c["mask_redshifts"])
        zs = _STATE["mask_z"].get(int(source_id), ()) if source_id is not None else ()
    cols = [exposure_columns(h, int(c["stack_mask_rows"]), bool(c.get("decontaminate", False))) for h in fits_list]
    return stack_line_mask(cols, c, zs)


def stack_mask_enabled(continuum: dict | None) -> bool:
    from .linevet import MASK_DEFAULTS

    return bool(continuum) and bool({**MASK_DEFAULTS, **continuum}.get("stack_mask")) and str(continuum.get("mode", "trace")) != "image"


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def source_output_path(output_dir: Path, target: str, source_id) -> Path:
    return Path(output_dir) / f"spec_2d_{target}_GRISM_ID{source_id}_comb.fits"


def source_frame_map(source_lists: dict[str, Path]) -> dict[str, list[dict]]:
    """``{source_id: [{grism_file, x0, y0, sca}, ...]}`` from per-frame source lists."""

    from astropy.table import Table

    out: dict[str, list[dict]] = {}
    for grism_file, list_path in source_lists.items():
        table = Table.read(list_path, format="ascii.ecsv")
        sca = int(table.meta.get("sca", -1))
        for row in table:
            out.setdefault(str(int(row["ID"])), []).append(
                {"grism_file": str(grism_file), "x0": float(row["x0"]), "y0": float(row["y0"]), "sca": sca})
    return out


def extract_2d_sources(source_lists: dict[str, Path], catalog, output_dir, config, trace_config: dict, sens_config: dict,
                       target: str = "group", overwrite: bool = False, n_workers: int = 1, logs_dir=None,
                       continuum_cfg: dict | None = None, zeropoint_ab: float = 26.435, frame_info: dict | None = None,
                       sed_uncertainty: float = 0.2, thumbnails: str | None = None, plane_cache: bool = True,
                       keep_plane_cache: bool = False, only_ids=None, force_frame_planes: bool = False) -> list[dict]:
    """Extract and coadd 2-D spectra for every source that lands on at least one grism frame.

    ``frame_info`` maps each grism file to ``{"roll": deg}``; frames are coadded
    per roll as well as all together, a roll being the frames whose sky dispersion
    direction at the source agrees within ``config.roll_group_tol_deg``
    (:func:`roll_groups`; the telescope roll only when a frame has no WCS).
    Each worker keeps ``config.frame_cache_frames`` frames open (:func:`_load_frame`).

    ``plane_cache``: first write each frame's planes transposed (``<grism>/extract2d_cache``, ~0.3 GB per frame), so
    a trace -- a strip of ~20 detector columns along y -- is contiguous on disk instead of spanning ~900 full rows;
    removed afterwards unless ``keep_plane_cache``.

    ``config.storage = "zarr"``: the products go to the group's run store (:mod:`romanxyz.grism.store`), one block per
    worker flush; ``frame_planes_max_mag`` / ``frame_planes_ids_file`` keep the per-exposure planes of some sources only
    (:func:`keep_frame_planes`).  ``only_ids``: extract these sources only (with ``force_frame_planes``, with their
    per-exposure planes: the frame-planes step).
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = Path(logs_dir or output_dir / "logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    frames = source_frame_map(source_lists)
    rows_by_id = {str(int(r["ID"])): {name: (r[name].item() if hasattr(r[name], "item") else r[name]) for name in catalog.colnames}
                  for r in catalog}
    storage = str(getattr(config, "storage", "fits")).lower()
    store_dir = None
    done_in_store: set = set()
    if storage == "zarr":
        from .store import STORE_2D, init_store, store_2d

        store_dir = output_dir / STORE_2D
        if overwrite and only_ids is None and (store_dir / "blocks").is_dir():
            import shutil                     # the whole step is redone: the old blocks go

            old = store_dir.with_name(f".{STORE_2D}.old")
            shutil.rmtree(old, ignore_errors=True)
            os.replace(store_dir, old)
            shutil.rmtree(old, ignore_errors=True)
        init_store(store_dir, target)
        if not overwrite:
            done_in_store = set(store_2d(store_dir).index())
    wanted = None if only_ids is None else {str(int(i)) for i in only_ids}
    results, todo = [], []
    for source_id in sorted(frames, key=int):
        if wanted is not None and source_id not in wanted:
            continue
        out = source_output_path(output_dir, target, source_id)
        if not overwrite and (_is_complete(out) or int(source_id) in done_in_store):
            results.append({"source_id": source_id, "output_file": str(out), "status": "skipped_existing", "notes": ""})
        elif source_id not in rows_by_id:
            results.append({"source_id": source_id, "output_file": str(out), "status": "skipped_missing_catalog_source", "notes": ""})
        else:
            todo.append(source_id)
    # Batch sources that fall on the same frames (neighbours on the sky), so each worker's open-frame cache and the
    # shared page cache stay warm.
    batch_key = {sid: (tuple(sorted(f["grism_file"] for f in frames[sid])), int(sid)) for sid in todo}
    todo.sort(key=batch_key.__getitem__)
    del batch_key
    # each task carries only its own sources' frames and catalog rows (a global map of 1e5 sources x 80 frames,
    # inherited by every worker, costs GBs per worker once reference counting touches it)
    tasks = [{"source_ids": ids, "frames": {sid: frames[sid] for sid in ids}, "rows": {sid: rows_by_id[sid] for sid in ids},
              "log_file": str(logs_dir / f"extract2d_batch{i // SOURCES_PER_TASK:05d}.log"), "task_index": i // SOURCES_PER_TASK}
             for i in range(0, len(todo), SOURCES_PER_TASK) for ids in [todo[i:i + SOURCES_PER_TASK]]]
    cache_dir = None
    if plane_cache and todo:
        from ..parallel import map_workers

        cache_dir = output_dir.parent / "extract2d_cache"
        needed = sorted({f["grism_file"] for sid in todo for f in frames[sid]})
        line = str((continuum_cfg or {}).get("mode", "trace")) == "image"
        map_workers(_build_plane_cache, [{"path": p, "cache_dir": str(cache_dir), "line": line} for p in needed], n_workers)
    del frames
    state = {"config": config, "trace_config": trace_config, "cache_dir": str(cache_dir) if cache_dir else None,
             "sens_config": sens_config, "output_dir": str(output_dir), "target": target,
             "continuum_cfg": continuum_cfg or {}, "continuum_mode": str((continuum_cfg or {}).get("mode", "trace")),
             "zeropoint_ab": zeropoint_ab, "astrometry_sigma_pix": float(getattr(config, "astrometry_sigma_pix", 0.0)),
             "frame_info": {str(k): dict(v) for k, v in (frame_info or {}).items()}, "sed_uncertainty": float(sed_uncertainty),
             "thumbnails": thumbnails, "frame_cache_max": int(getattr(config, "frame_cache_frames", FRAME_CACHE_FRAMES)),
             "storage": storage, "store_dir": str(store_dir) if store_dir else None,
             "run_stamp": time.strftime("%Y%m%d%H%M%S") + f"{os.getpid() % 10000:04d}",
             "force_frame_planes": bool(force_frame_planes)}
    if n_workers <= 1 or len(tasks) <= 1:
        _init_worker(state)
        for task in tasks:
            results.extend(_worker(task))
    else:
        with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks)), initializer=_init_worker, initargs=(state,),
                                 mp_context=pool_context()) as pool:
            for future in as_completed([pool.submit(_worker, task) for task in tasks]):
                results.extend(future.result())
    if cache_dir is not None and not keep_plane_cache:
        import shutil

        shutil.rmtree(cache_dir, ignore_errors=True)
    if store_dir is not None:
        from .store import write_index

        write_index(store_dir)
    return results


def keep_frame_planes(source_id, source_row, config, zeropoint_ab: float = 26.435, ids: set | None = None) -> bool:
    """Does this source keep its per-exposure planes?  Every source unless ``frame_planes = "candidates"`` or
    ``frame_planes_max_mag`` / ``frame_planes_ids_file`` is set; then only those brighter (catalogue Kron magnitude) or
    listed (the line candidates get theirs in the frame-planes step)."""

    max_mag = getattr(config, "frame_planes_max_mag", None)
    only_selected = str(getattr(config, "frame_planes", "all")).lower() == "candidates"
    if max_mag is None and not ids and not getattr(config, "frame_planes_ids_file", "") and not only_selected:
        return True
    if ids and int(source_id) in ids:
        return True
    if max_mag is not None:
        try:
            flux = float(source_row.get("kron_flux", np.nan))
        except (TypeError, ValueError):
            flux = np.nan
        if np.isfinite(flux) and flux > 0 and -2.5 * np.log10(flux) + float(zeropoint_ab) < float(max_mag):
            return True
    return False


def read_id_list(path) -> set:
    """IDs from a file: an ECSV / table with an ``ID`` column, or one ID per line (``#`` comments)."""

    if not path:
        return set()
    path = Path(path)
    try:
        from astropy.table import Table

        t = Table.read(path, format="ascii.ecsv")
        return {int(i) for i in t["ID"]}
    except Exception:  # noqa: BLE001 - a plain list
        out = set()
        for line in path.read_text().splitlines():
            line = line.split("#")[0].strip()
            if line:
                out.add(int(line.split()[0]))
        return out


_CACHE_PLANES = ("image", "err", "dq", "contam", "contam_err", "line")


def _contam_path(path) -> Path:
    return Path(path).with_name(Path(path).name.replace("_prep.fits", "_contam.fits"))


def _build_plane_cache(task: dict) -> str:
    """Write one frame's planes transposed (C order of the transpose: detector columns contiguous) as .npy."""

    from astropy.io import fits

    path, contam = Path(task["path"]), _contam_path(task["path"])
    out = Path(task["cache_dir"]) / path.stem
    done = out / "done"
    newest = max(path.stat().st_mtime, contam.stat().st_mtime if contam.exists() else 0.0)
    if done.exists() and done.stat().st_mtime >= newest:
        return "kept"
    out.mkdir(parents=True, exist_ok=True)
    done.unlink(missing_ok=True)

    def save(name, arr, dtype):
        tmp = out / f"{name}.tmp.npy"
        np.save(tmp, np.ascontiguousarray(np.asarray(arr, dtype).T))
        os.replace(tmp, out / f"{name}.npy")

    with fits.open(path, memmap=False) as h:
        save("image", h["SCI"].data, np.float32)
        save("err", h["ERR"].data, np.float32)
        save("dq", h["DQ"].data, np.uint32)
        if task.get("line") and "EMLINE" in h:
            save("line", h["EMLINE"].data, np.float32)
    if contam.exists():
        with fits.open(contam, memmap=False) as ch:
            save("contam", ch[0].data if ch[0].data is not None else ch[1].data, np.float32)
            if "ERR" in ch:
                save("contam_err", ch["ERR"].data, np.float32)
    if _spectra_path(path).exists():          # the contamination spectra as arrays: memory-mapped, not parsed per open
        spectra = _ContamSpectra(_spectra_path(path))
        for name in _ContamSpectra.FIELDS:
            np.save(out / f"spectra_{name}.npy", getattr(spectra, name))
    done.touch()
    return "built"


def _is_complete(path: Path) -> bool:
    """An existing, fully written 2-D product (a run stopped mid-write leaves a truncated file, which is redone)."""

    # One stat per file (cheap on 1e5 files): a FITS file is a whole number of 2880-byte blocks, and a buffered
    # write cut off mid-way almost never is.  New products are written atomically (spec2d.write_2d_product; a v2
    # sidecar before its coadd file).
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return False
    return size > 0 and size % 2880 == 0


def _write_atomic(hdul, output: Path):
    from .spec2d import write_atomic

    write_atomic(hdul, output)


def _init_worker(state: dict):
    global _STATE
    worker_pool_initializer()
    from .sensitivity import Sensitivity
    from .trace import build_trace_model

    _STATE = dict(state)
    _STATE["frame_cache"] = OrderedDict()
    _STATE["frame_meta"] = OrderedDict()
    _STATE["trace_model"] = build_trace_model(state["trace_config"])
    _STATE["sensitivity"] = Sensitivity(state["sens_config"])
    from .contamination import load_thumbnails

    _STATE["thumbs"] = load_thumbnails(state.get("thumbnails"))
    from ..imaging.cutouts import Mosaics

    _STATE["mosaics"] = Mosaics(Path(state["output_dir"]).parent.parent)     # <group>/imaging/mosaics, if built
    _STATE["frame_ids"] = read_id_list(getattr(state["config"], "frame_planes_ids_file", ""))


class _UnsignedView:
    """Index-on-demand view of an unsigned-integer FITS image stored as signed + BZERO, so a memory-mapped DQ plane
    is never read (and rescaled) whole."""

    def __init__(self, raw, bzero):
        self.raw, self.bzero, self.shape = raw, int(bzero), raw.shape

    def __getitem__(self, key):
        return np.asarray(self.raw[key], np.int64) + self.bzero


class _TransposedView:
    """A frame plane stored transposed (``t[x, y]``), indexed as the frame (``[rows, cols]``)."""

    def __init__(self, t):
        self.t, self.shape = t, (t.shape[1], t.shape[0])

    def __getitem__(self, key):
        rows, cols = key
        return self.t[cols, rows]


class _ContamSpectra:
    """``*_contam_spectra.ecsv`` as sorted arrays (``.get(ID, default)`` -> ``(morph, coeffs or None, eps2)``, as
    :func:`read_contam_spectra`) -- a few bytes per source instead of a Python tuple + array each."""

    FIELDS = ("ids", "morph", "refined", "eps2", "coef")

    @classmethod
    def from_cache(cls, cache: Path):
        """The arrays :func:`_build_plane_cache` saved (``spectra_<field>.npy``), memory-mapped."""

        self = cls.__new__(cls)
        for name in cls.FIELDS:
            f = cache / f"spectra_{name}.npy"
            try:
                setattr(self, name, np.load(f, mmap_mode="r"))
            except ValueError:               # an empty array cannot be memory-mapped
                setattr(self, name, np.load(f))
        return self

    def __init__(self, path):
        from astropy.table import Table

        t = Table.read(path, format="ascii.ecsv")
        cols = sorted((c for c in t.colnames if c.startswith("c") and c[1:].isdigit()), key=lambda c: int(c[1:]))
        ids = np.asarray(t["ID"], np.int64)
        order = np.argsort(ids, kind="stable")
        self.ids = ids[order]
        self.morph = np.asarray(t["morph"], bool)[order]
        # "refined": the source has coefficients (a frame refinement, or its photometric SED) -- used as stored
        self.refined = (np.asarray(t["refined"], bool) | (np.asarray(t["sed"], bool) if "sed" in t.colnames else False))[order]
        self.eps2 = np.asarray(t["eps2"], float)[order]
        self.coef = (np.column_stack([np.asarray(t[c], float) for c in cols])[order] if cols
                     else np.zeros((len(ids), 0)))

    def get(self, key, default=None):
        i = int(np.searchsorted(self.ids, int(key)))
        if i >= self.ids.size or self.ids[i] != int(key):
            return default
        return bool(self.morph[i]), (self.coef[i].copy() if self.refined[i] else None), float(self.eps2[i])


def _spectra_path(path) -> Path:
    return Path(path).with_name(Path(path).name.replace("_prep.fits", "_contam_spectra.ecsv"))


def _open_cached_planes(path, cache: Path):
    """Planes from the transposed cache (memory-mapped .npy); None if the cache is incomplete."""

    from astropy.io import fits

    if not (cache / "done").exists():
        return None
    use_image_emline = str(_STATE.get("continuum_mode", "trace")) == "image"
    planes = {"header": fits.getheader(path, "SCI"), "spectra": {}}
    for name in _CACHE_PLANES:
        f = cache / f"{name}.npy"
        planes[name] = _TransposedView(np.load(f, mmap_mode="r")) if f.exists() else None
    if planes["image"] is None or planes["err"] is None or planes["dq"] is None:
        return None
    if not use_image_emline:
        planes["line"] = None
    if (cache / "spectra_ids.npy").exists():
        planes["spectra"] = _ContamSpectra.from_cache(cache)
    elif _spectra_path(path).exists():
        planes["spectra"] = _ContamSpectra(_spectra_path(path))
    return planes, []


def _open_frame_planes(path, contam_path):
    """Memory-mapped planes of one prepared grism frame (and its contamination model); ``(planes, open_files)``."""

    from astropy.io import fits

    use_image_emline = str(_STATE.get("continuum_mode", "trace")) == "image"
    hdul = fits.open(path, memmap=True, do_not_scale_image_data=True)
    files = [hdul]
    dq_hdu = hdul["DQ"]
    bzero = dq_hdu.header.get("BZERO", 0)
    planes = {"image": hdul["SCI"].data, "err": hdul["ERR"].data,
              "dq": _UnsignedView(dq_hdu.data, bzero) if bzero else dq_hdu.data,
              "line": hdul["EMLINE"].data if (use_image_emline and "EMLINE" in hdul) else None,
              "header": hdul["SCI"].header.copy(), "contam": None, "contam_err": None, "spectra": {}}
    if contam_path.exists():
        ch = fits.open(contam_path, memmap=True, do_not_scale_image_data=True)
        files.append(ch)
        planes["contam"] = ch[0].data if ch[0].data is not None else ch[1].data
        planes["contam_err"] = ch["ERR"].data if "ERR" in ch else None
        if _spectra_path(path).exists():
            planes["spectra"] = _ContamSpectra(_spectra_path(path))
    return planes, files


def _load_frame(path: str) -> dict:
    """One grism frame's planes, memory-mapped (only the pixels a source samples are read; the OS page cache is
    shared by all workers), kept in an LRU of ``frame_cache_max`` open frames (``extraction.frame_cache_frames``).
    The frame's header and celestial WCS are kept in a larger LRU of their own, so a re-opened frame does not
    rebuild its WCS."""

    cache = _STATE["frame_cache"]
    if path in cache:
        cache.move_to_end(path)
        return cache[path][0]
    opened = None
    if _STATE.get("cache_dir"):
        opened = _open_cached_planes(path, Path(_STATE["cache_dir"]) / Path(path).stem)
    cache[path] = opened or _open_frame_planes(path, _contam_path(path))
    meta = _STATE.setdefault("frame_meta", OrderedDict())
    planes = cache[path][0]
    if path in meta:
        meta.move_to_end(path)
        planes["header"], planes["_wcs"] = meta[path]
    else:
        meta[path] = (planes["header"], _frame_wcs(planes))
        while len(meta) > FRAME_META_MAX_ENTRIES:
            meta.popitem(last=False)
    while len(cache) > max(int(_STATE.get("frame_cache_max", FRAME_CACHE_FRAMES)), 1):
        _, (_, files) = cache.popitem(last=False)
        for f in files:
            f.close()
    return planes


def _worker(task: dict) -> list[dict]:
    _STATE["frames"], _STATE["rows"] = task["frames"], task["rows"]
    out_rows = []
    config = _STATE["config"]
    writer = None
    if _STATE.get("storage") == "zarr":
        from .store import BlockWriter

        writer = BlockWriter(_STATE["store_dir"], f"r{_STATE['run_stamp']}_t{int(task.get('task_index', 0)):05d}",
                             str(getattr(config, "frame_plane_dtype", "float32")),
                             float(getattr(config, "store_block_mb", 512.0)) * 1e6,
                             float(getattr(config, "frame_plane_quantize", 1000.0)),
                             tuple(getattr(config, "frame_plane_float16", ()) or ()))
    with open(task["log_file"], "a", encoding="utf-8") as handle, contextlib.redirect_stdout(handle), \
            contextlib.redirect_stderr(handle), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for source_id in task["source_ids"]:
            output = source_output_path(Path(_STATE["output_dir"]), _STATE["target"], source_id)
            try:
                t0 = time.time()
                frames = _extract_source_frames(source_id)
                config = _STATE["config"]
                if len(frames["fits"]) < int(config.min_frames):
                    out_rows.append({"source_id": source_id, "output_file": str(output), "status": "skipped_too_few_frames",
                                     "notes": f"{len(frames['fits'])} frames"})
                    continue
                hdul = _combine_2d_source(source_id, _STATE["rows"][source_id], frames, config)
                keep = _STATE.get("force_frame_planes") or keep_frame_planes(
                    source_id, _STATE["rows"][source_id], config, _STATE.get("zeropoint_ab", 26.435), _STATE.get("frame_ids"))
                if writer is not None:
                    writer.add(source_id, hdul, keep_exposures=keep)
                else:
                    from .spec2d import write_2d_product

                    write_2d_product(hdul, output, int(getattr(config, "product_format", 2)),
                                     str(getattr(config, "sidecar_compression", "GZIP_2")), keep_exposures=keep)
                print(f"ID{source_id}: {len(frames['fits'])} frames in {time.time() - t0:.3f}s")
                out_rows.append({"source_id": source_id, "output_file": str(output), "status": "completed",
                                 "notes": f"{len(frames['fits'])} frames coadded", **roll_row(hdul[0].header)})
            except Exception as exc:  # noqa: BLE001 - recorded per source
                handle.write(traceback.format_exc())
                out_rows.append({"source_id": source_id, "output_file": str(output), "status": "error", "notes": str(exc)})
        if writer is not None:
            writer.flush()
    return out_rows


def read_contam_spectra(path) -> dict:
    """``{ID: (morph, coeffs, eps2)}`` from a frame's ``*_contam_spectra.ecsv`` ({} if absent)."""

    from astropy.table import Table

    if not Path(path).exists():
        return {}
    t = Table.read(path, format="ascii.ecsv")
    cols = sorted((c for c in t.colnames if c.startswith("c") and c[1:].isdigit()), key=lambda c: int(c[1:]))
    has = lambda r: bool(r["refined"]) or ("sed" in t.colnames and bool(r["sed"]))  # noqa: E731  (refined or photometric SED)
    return {int(r["ID"]): (bool(r["morph"]), np.array([r[c] for c in cols], float) if has(r) else None, float(r["eps2"]))
            for r in t}


def own_source_model(source_id, source_row, frame, data, trace_model=None, sens=None, thumbs=None, zeropoint=None,
                     sed_uncertainty=None, sources=None):
    """The source's own order-1 model exactly as the contamination step built it: ``((r0, c0, local) or None, eps2)``.

    With the run's :class:`contam_sources.ContamSources` (``sources``, else found beside the frame's prepared file)
    the model uses its normalisation, spectrum, extended light and sky-oriented Gaussian width; a source the step did
    not model (absent, or fainter than its magnitude limit) has no own model."""

    from .contamination import cross_sigma, cross_sigma_frame, morphology_kernel, source_model

    trace_model = (trace_model or _STATE["trace_model"]).for_frame(frame.get("grism_file", ""))
    from .sensitivity import bind_frame

    sens = bind_frame(sens or _STATE["sensitivity"], frame.get("grism_file", ""))      # the exposure's epoch set
    thumbs = _STATE.get("thumbs", {}) if thumbs is None else thumbs
    zp = float(_STATE.get("zeropoint_ab", 26.435) if zeropoint is None else zeropoint)
    sed = float(_STATE.get("sed_uncertainty", 0.2) if sed_uncertainty is None else sed_uncertainty)
    flux = float(source_row.get("kron_flux", np.nan))
    eps2 = float(relative_error2_of(flux, source_row.get("kron_fluxerr", np.nan), sed))
    sources = sources if sources is not None else _sources_for(frame)
    if sources is not None:
        from .contam_sources import source_eps2

        j = int(sources.index(int(source_id))[0])
        if j < 0 or not (float(sources.mag[j]) < float(sources.meta.get("mag_limit", 99.0))):
            return None, eps2
        morph, coeffs, e2 = data.get("spectra", {}).get(int(source_id), (False, None, source_eps2(sources, j)))
        jac = sky_orientation(data["header"], frame["x0"], frame["y0"], _frame_wcs(data))["jacobian"]
        kernel = None
        if morph and int(source_id) in thumbs:
            kernel = morphology_kernel(sources.extended_thumb(j, thumbs[int(source_id)]), jac)
        if sources.meta.get("theta_sky") and np.isfinite(float(source_row.get("theta_sky", np.nan))) and np.all(np.isfinite(jac)):
            sigma = float(cross_sigma_frame(float(source_row.get("a", 0.0)), float(source_row.get("b", 0.0)),
                                            float(source_row["theta_sky"]), np.asarray(jac, float),
                                            float(sources.meta.get("pixscale_arcsec", 0.11))))
        else:
            sigma = float(cross_sigma(source_row.get("a", 0.0), source_row.get("b", 0.0), source_row.get("theta", 0.0)))
        return source_model(trace_model, sens, frame["sca"], frame["x0"], frame["y0"], float(sources.mag[j]), sigma=sigma,
                            kernel=kernel, coeffs=coeffs, sed=sources.spectrum(j)), e2
    if not np.isfinite(flux) or flux <= 0:
        return None, eps2
    morph, coeffs, e2 = data.get("spectra", {}).get(int(source_id), (False, None, eps2))
    kernel = None
    if morph and int(source_id) in thumbs:
        kernel = morphology_kernel(thumbs[int(source_id)], sky_orientation(data["header"], frame["x0"], frame["y0"], _frame_wcs(data))["jacobian"])
    sigma = float(cross_sigma(source_row.get("a", 0.0), source_row.get("b", 0.0), source_row.get("theta", 0.0)))
    mag = -2.5 * np.log10(flux) + zp
    return source_model(trace_model, sens, frame["sca"], frame["x0"], frame["y0"], mag, sigma=sigma, kernel=kernel, coeffs=coeffs), e2


def _sources_for(frame):
    """The run's contamination-source table beside the frame's prepared file (None if absent / no file)."""

    path = frame.get("grism_file")
    if not path:
        return None
    from .contam_sources import load_sources, sources_path

    return load_sources(sources_path(path))


def own_model_rectified(source_id, source_row, frame, data, wave_table, aperture_len):
    """:func:`own_source_model` sampled onto the cutout (n_rows, aperture_len) and its eps^2."""

    from .contamination import rectify_local

    m, eps2 = own_source_model(source_id, source_row, frame, data)
    if m is None:
        return np.zeros((len(wave_table), aperture_len)), eps2
    return rectify_local(*m, wave_table, aperture_len), eps2


def _own_model(source_row, wave_table, aperture_len, sens_values, half: int = 4):
    """The source's own flat-f_nu trace in the rectified cutout (counts), to remove from CONTAM2D.

    Built exactly as the frame-level model is (Gaussian deposited on detector
    columns ``rint(x) +- half``, see :func:`contamination.deposit`) and then
    sampled with the same two-pixel interpolation as the cutout, so the
    subtraction cancels the source's own contribution exactly.
    """

    from .contamination import cross_sigma, flat_fnu_flambda

    zp = float(_STATE.get("zeropoint_ab", 26.435))
    flux = float(source_row.get("kron_flux", np.nan))
    if not np.isfinite(flux) or flux <= 0:
        return 0.0
    mag = -2.5 * np.log10(flux) + zp
    sigma = float(cross_sigma(source_row.get("a", 0.0), source_row.get("b", 0.0), source_row.get("theta", 0.0)))
    wavs = np.asarray(wave_table["wavelength"], float)
    xs = np.asarray(wave_table["xs"], float)[:, None]
    floor = np.floor(xs)
    frac = xs - floor
    centre = np.rint(xs)
    norm = np.exp(-0.5 * ((centre + np.arange(-half, half + 1)[None, :] - xs) / sigma) ** 2).sum(axis=1, keepdims=True)

    def model_at(cols):
        g = np.exp(-0.5 * ((cols - xs) / sigma) ** 2) / norm
        return np.where(np.abs(cols - centre) <= half, g, 0.0)

    base = floor - (aperture_len - 1) // 2 + np.arange(aperture_len)[None, :]
    prof = (1.0 - frac) * model_at(base) + frac * model_at(base + 1)
    counts = flat_fnu_flambda(mag, wavs) * sens_values * np.abs(np.gradient(wavs)) * 1e4
    return counts[:, None] * prof


def position_sigma_pix(source_row, floor_pix: float = 0.0) -> float:
    """1-sigma centroid uncertainty of the source position along one axis (pixels).

    For a Gaussian-like profile of width ``sigma`` the centroid error is about
    ``sqrt(2) sigma / SNR``; ``sigma`` comes from the catalog half-flux radius
    (``r_50 = 1.1774 sigma``).  ``floor_pix`` adds the direct-to-grism
    astrometric uncertainty in quadrature.
    """

    r50 = float(source_row.get("flux_radius", np.nan))
    snr = float(source_row.get("snr", np.nan))
    if not (np.isfinite(r50) and np.isfinite(snr) and snr > 0):
        return float(np.hypot(1.0, floor_pix))
    sigma = max(r50, 0.5) / 1.1774
    return float(np.hypot(np.sqrt(2.0) * sigma / snr, floor_pix))


def _extract_source_frames(source_id: str) -> dict:
    from .sensitivity import bind_frame

    config = _STATE["config"]
    sens = _STATE["sensitivity"]
    source_row = _STATE["rows"][source_id]
    sigma_pos = position_sigma_pix(source_row, float(_STATE.get("astrometry_sigma_pix", 0.0)))
    fits_list, paths, scas, meta = [], [], [], []
    cont_cfg = _STATE.get("continuum_cfg") or {}
    masked, deferred = stack_mask_enabled(cont_cfg), []
    for frame in _STATE["frames"][source_id]:
        data = _load_frame(frame["grism_file"])
        trace_model = _STATE["trace_model"].for_frame(frame["grism_file"])     # + this exposure's pointing offset
        dxs, dys, wavs = trace_model.trace(frame["sca"], frame["x0"], frame["y0"])
        if dxs.size == 0:
            continue
        try:
            hdul = extract_2d_spec(data["image"], config.wavelength_range, frame["x0"], frame["y0"], dxs, dys, wavs,
                                   None, data["dq"], data["line"], aper=int(config.trace_aperture_pix),
                                   npix=int(config.detector_npix), edge=int(config.edge_pix), img_contam=data["contam"],
                                   continuum=_STATE.get("continuum_cfg"), filter_continuum=False, img_contam_err=data["contam_err"],
                                   img_err=data["err"])
        except ValueError as exc:
            if "No spectrum can be extracted" in str(exc):
                continue
            raise
        wl = np.asarray(hdul["WAVE"].data["wavelength"], dtype=float)
        fsens = bind_frame(sens, frame["grism_file"])        # the exposure's epoch set (sensitivity.epochs)
        if getattr(fsens, "position_term", None):                              # (1 + p(x, y)): source column, trace row at each wavelength
            o = np.argsort(wavs)
            sens_values = fsens(frame["sca"], wl, x=frame["x0"], y=frame["y0"] + np.interp(wl, wavs[o], dys[o]))
        else:
            sens_values = fsens(frame["sca"], wl)
        if data["contam"] is not None:
            own, eps2 = own_model_rectified(source_id, source_row, frame, data, hdul["WAVE"].data, hdul["CONTAM2D"].data.shape[0])
            # not clipped at 0: a background-matched model is negative where the background step removed more
            hdul["CONTAM2D"].data = (hdul["CONTAM2D"].data - np.asarray(own).T).astype(np.float32)
            if data["contam_err"] is not None:  # remove the source's own term from the quadrature sum
                own_var = eps2 * np.asarray(own).T ** 2
                hdul["CONTAMERR2D"].data = np.sqrt(np.clip(hdul["CONTAMERR2D"].data.astype(float) ** 2 - own_var, 0.0, None)).astype(np.float32)
        refilter = (_STATE.get("continuum_cfg") or {}) if data["line"] is None else None
        # with the stack line mask, every exposure is filtered after all are calibrated (below)
        apply_sensitivity(hdul, sens_values, float(config.flux_scale), continuum=None if (refilter is not None and masked) else refilter)
        if refilter is not None and masked:
            deferred.append(len(fits_list))
        _add_wavelength_errors(hdul, trace_model.sigma_dy(frame["sca"]), sigma_pos,
                               jac=trace_jacobian(trace_model, frame["sca"], frame["x0"], frame["y0"], wl))
        fits_list.append(hdul)
        paths.append(frame["grism_file"])
        scas.append(frame["sca"])
        roll = _STATE.get("frame_info", {}).get(frame["grism_file"], {}).get("roll", data["header"].get("RG_ROLL", np.nan))
        meta.append({"roll": float(roll), **sky_orientation(data["header"], frame["x0"], frame["y0"], _frame_wcs(data))})
    line_mask = None
    if deferred:
        # find the lines in the stack of all exposures (where they are significant) and in-paint them before
        # each exposure's running median
        line_mask = source_line_mask([fits_list[i] for i in deferred], cont_cfg, source_id)
        for i in deferred:
            filter_line2d(fits_list[i], cont_cfg, line_mask["intervals"])
    return {"fits": fits_list, "paths": paths, "scas": scas, "meta": meta, "line_mask": line_mask}


def sky_orientation(header, x0: float, y0: float, wcs=None) -> dict:
    """Local detector-to-sky Jacobian at ``(x0, y0)`` and the position angle of the dispersion direction.

    ``jacobian`` = (dE/dx, dE/dy, dN/dx, dN/dy) in arcsec per pixel (E = RA*cos(Dec)
    towards east); ``pa_disp`` is the position angle of detector +y, east of north.
    Kinematic fits use them to map a sky-plane velocity field into each exposure.  ``wcs``: the header's
    celestial WCS, if already built (one per frame instead of one per source and frame).
    """

    from astropy.wcs import WCS

    try:
        if wcs is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                wcs = WCS(header).celestial
        pts = wcs.all_pix2world(np.array([[x0, y0], [x0 + 1.0, y0], [x0, y0 + 1.0]]), 0)
    except Exception:  # noqa: BLE001 - frames without a celestial WCS
        return {"jacobian": (np.nan,) * 4, "pa_disp": np.nan}
    cosd = np.cos(np.deg2rad(pts[0, 1]))
    de = ((pts[1:, 0] - pts[0, 0] + 180.0) % 360.0 - 180.0) * cosd * 3600.0
    dn = (pts[1:, 1] - pts[0, 1]) * 3600.0
    pa = float(np.degrees(np.arctan2(de[1], dn[1])) % 360.0)
    return {"jacobian": (float(de[0]), float(de[1]), float(dn[0]), float(dn[1])), "pa_disp": pa}


def _frame_wcs(data: dict):
    """The celestial WCS of a cached frame (built once, kept with its planes); None if the header has none."""

    if "_wcs" not in data:
        from astropy.wcs import WCS

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                data["_wcs"] = WCS(data["header"]).celestial
        except Exception:  # noqa: BLE001 - frames without a celestial WCS
            data["_wcs"] = None
    return data["_wcs"]


def local_jacobians(header, x, y) -> np.ndarray:
    """(n, 4) local detector-to-sky Jacobians (dE/dx, dE/dy, dN/dx, dN/dy) in arcsec/px, vectorised :func:`sky_orientation`."""

    from astropy.wcs import WCS

    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wcs = WCS(header).celestial
    r0, d0 = wcs.all_pix2world(x, y, 0)
    r1, d1 = wcs.all_pix2world(x + 1.0, y, 0)
    r2, d2 = wcs.all_pix2world(x, y + 1.0, 0)
    cosd = np.cos(np.deg2rad(d0))
    dE = lambda ra: ((ra - r0 + 180.0) % 360.0 - 180.0) * cosd * 3600.0  # noqa: E731
    return np.stack([dE(r1), dE(r2), (d1 - d0) * 3600.0, (d2 - d0) * 3600.0], axis=1)


def _add_wavelength_errors(hdul, sigma_trace_pix: float, sigma_pos_pix: float, jac=None):
    """Attach 1-sigma wavelength uncertainties of each row to the ``WAVE`` table.

    ``wave_err_sys``: trace-model / self-calibration zero point, common to every
    source on the SCA.  ``wave_err_pos``: this source's position uncertainty
    along the dispersion direction.  Both are ``|dlambda/dy| x sigma_y`` in um.  With ``jac``, the trace
    Jacobian columns of :func:`_add_trace_jacobian` are added in the same pass (the table is rebuilt once).
    """

    from astropy.io import fits

    old = hdul["WAVE"]
    dldy = np.abs(np.gradient(np.asarray(old.data["wavelength"], float)))
    cols = [fits.Column(c.name, c.format, unit=c.unit, array=np.asarray(old.data[c.name])) for c in old.columns]
    cols += [fits.Column("wave_err_sys", "D", unit="um", array=dldy * float(sigma_trace_pix)),
             fits.Column("wave_err_pos", "D", unit="um", array=dldy * float(sigma_pos_pix))]
    if jac is not None:
        cols += [fits.Column(name, "D", array=jac[:, i, k]) for name, (i, k) in
                 (("t_xx", (0, 0)), ("t_xy", (0, 1)), ("t_yx", (1, 0)), ("t_yy", (1, 1)))]
    new = fits.BinTableHDU.from_columns(cols, name="WAVE")
    new.header["SIGDYSYS"] = (round(float(sigma_trace_pix), 5), "trace zero-point sigma along y [pix]")
    new.header["SIGDYPOS"] = (round(float(sigma_pos_pix), 5), "source position sigma along y [pix]")
    if jac is not None:
        new.header["COMMENT"] = "t_ij = d(trace position i)/d(source position j), i,j in (x, y)"
    hdul["WAVE"] = new


def trace_jacobian(trace_model, sca: int, x0: float, y0: float, wave_um, step: float = 2.0) -> np.ndarray:
    """``d(x, y)_trace / d(x0, y0)`` at each wavelength: shape (n, 2, 2).

    Light from a point offset by ``(dx0, dy0)`` from the catalog position lands
    at the trace position plus ``T @ (dx0, dy0)``.  ``T`` is close to the
    identity but not equal to it (for the roman_disperser model ``T_yy`` is
    about 1.04): an extended source is stretched along the dispersion, which
    a kinematic or shear fit must include.
    """

    wave_um = np.asarray(wave_um, float)
    c0 = trace_model.curve(sca, x0, y0)
    out = np.zeros((wave_um.size, 2, 2))
    for k, (ddx, ddy) in enumerate(((step, 0.0), (0.0, step))):
        c = trace_model.curve(sca, x0 + ddx, y0 + ddy)
        for i, (a0, a1) in enumerate(((c0.dx, c.dx), (c0.dy, c.dy))):
            pos0 = np.interp(wave_um, c0.wave, a0)
            pos1 = np.interp(wave_um, c.wave, a1)
            out[:, i, k] = (pos1 - pos0) / step + (1.0 if i == k else 0.0)
    return out


def _add_trace_jacobian(hdul, jac):
    """Store the trace Jacobian per row in the ``WAVE`` table (``t_xx, t_xy, t_yx, t_yy``)."""

    from astropy.table import Table

    hdul["WAVE"] = _jacobian_hdu(Table(hdul["WAVE"].data), hdul["WAVE"].header, jac)


def _jacobian_hdu(tab, header, jac):
    from astropy.io import fits

    for name, (i, k) in (("t_xx", (0, 0)), ("t_xy", (0, 1)), ("t_yx", (1, 0)), ("t_yy", (1, 1))):
        tab[name] = jac[:, i, k]
    new = fits.BinTableHDU(tab, name="WAVE")
    for key in ("SIGDYSYS", "SIGDYPOS"):
        if key in header:
            new.header[key] = (header[key], header.comments[key])
    new.header["COMMENT"] = "t_ij = d(trace position i)/d(source position j), i,j in (x, y)"
    return new


PLANES = ("SPEC2D", "LINE2D", "CONTAM2D", "CONTAMERR2D")


def _coadd(fits_list, wave_sample):
    """Inverse-variance coadd of frames on ``wave_sample`` bin edges, with propagated covariances.

    Returns ``(planes, W, coverage, covx, covl, arr_w)``: combined ``SPEC2D``,
    ``LINE2D``, ``CONTAM2D`` (n_bins x aperture), the inverse variance ``W``,
    the number of contributing frames, the row (``COVX``) and wavelength-bin
    (``COVL``) neighbour covariances, and the per-frame weights after clipping.
    """

    from astropy.stats import SigmaClip

    n_frames = len(fits_list)
    height = fits_list[0]["SPEC2D"].data.shape[0]
    shape = (len(wave_sample) - 1, n_frames, height)
    arr = {name: np.full(shape, np.nan) for name in PLANES}
    arr_w, arr_cx, arr_cl = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        for f, hdul in enumerate(fits_list):
            res = _resample_frame_to_grid(hdul, wave_sample)
            for name in PLANES:
                arr[name][:, f] = res[name]
            arr_w[:, f] = np.where(np.isfinite(res["VAR"]) & (res["VAR"] > 0), 1.0 / res["VAR"], 0.0)
            arr_cx[:, f], arr_cl[:, f] = res["COVX"], res["COVL"]
        if n_frames > 2:
            clip = SigmaClip(sigma=2.5, maxiters=5)
            arr["SPEC2D"] = clip(arr["SPEC2D"], axis=1, masked=False)
            arr["LINE2D"] = clip(arr["LINE2D"], axis=1, masked=False)
        arr_w[~np.isfinite(arr["SPEC2D"]) | ~np.isfinite(arr["LINE2D"])] = 0.0
        W = arr_w.sum(axis=1)
        combined = {name: np.nansum(np.nan_to_num(arr[name]) * arr_w, axis=1) / W for name in PLANES}
        # cross-dispersion: rows k, k+1 at the same wavelength bin
        covx = np.zeros_like(W)
        covx[:, :-1] = np.sum(arr_w[:, :, :-1] * arr_w[:, :, 1:] * arr_cx[:, :, :-1], axis=1) / (W[:, :-1] * W[:, 1:])
        # along wavelength: bins j, j+1 in the same row
        covl = np.zeros_like(W)
        covl[:-1] = np.sum(arr_w[:-1] * arr_w[1:] * arr_cl[:-1], axis=1) / (W[:-1] * W[1:])
        coverage = (arr_w > 0).sum(axis=1)
    return combined, W, coverage, np.nan_to_num(covx), np.nan_to_num(covl), arr_w


def roll_groups(angles, tol_deg: float = 2.0) -> list[list[int]]:
    """Frame indices grouped by angle (deg, on the circle), in order of first appearance.

    The sorted angles are split wherever two neighbours are more than ``tol_deg`` apart (single linkage, so the
    grouping does not depend on the frame order); NaN angles form one group.  extract2d groups by the sky dispersion
    direction at the source (``PA_DISP``): the telescope roll of a frame carries a per-SCA offset (of order a degree)
    and drifts across a mosaic (meridian convergence), which split one roll into several.
    """

    a = np.array([np.nan if x is None else float(x) for x in angles], float)
    label = np.full(a.size, -1)
    finite = np.flatnonzero(np.isfinite(a))
    if finite.size:
        v = a[finite] % 360.0
        order = np.argsort(v, kind="stable")
        s = v[order]
        cut = np.diff(np.r_[s, s[0] + 360.0]) > float(tol_deg)     # the gap after each sorted angle (last: wrap-around)
        cid = np.r_[0, np.cumsum(cut[:-1])]
        if not cut[-1]:                                              # no gap across 0/360: the last run joins the first
            cid[cid == cid[-1]] = 0
        label[finite[order]] = cid
    groups: dict = {}
    for i, lab in enumerate(label):
        groups.setdefault(int(lab), []).append(i)
    return list(groups.values())


def dispersion_angles(meta) -> list[float]:
    """The angle each frame is grouped by (:func:`roll_groups`): ``pa_disp`` at the source when every frame has one,
    else the telescope ``roll``."""

    pa = np.array([float(m.get("pa_disp", np.nan)) for m in meta], float)
    if pa.size and np.all(np.isfinite(pa)):
        return pa.tolist()
    return [float(m.get("roll", np.nan)) for m in meta]


def _combine_2d_source(source_id, source_row, frames, config):
    """Coadd frames on a common wavelength grid (SAPPHIRES ``_combine_2d_source``), overall and per roll angle.

    Each frame is resampled with :func:`_resample_frame_to_grid`, which
    propagates variance and nearest-neighbour covariances.  Frames are combined
    by inverse-variance weighting with 2.5-sigma clipping across frames when
    there are more than two; clipped pixels get zero weight.  For combined value
    ``S = sum_f w_f s_f / W`` with ``w_f = 1/var_f`` and ``W = sum_f w_f``:
    ``var = 1/W`` and ``cov(S_a, S_b) = sum_f w_fa w_fb cov_f(a, b) / (W_a W_b)``.

    The same coadd is made for the frames of each roll angle
    (``<PLANE>-ROLL<r>`` extensions); with ``save_frames`` every frame is also
    kept on its native sampling (``<PLANE>-<i>``).  Rolls are the groups of
    :func:`roll_groups` on the sky dispersion direction at the source
    (``pa_disp``, tolerance ``roll_group_tol_deg``); the -ROLL<r> coadds,
    ``ALIGNROLL_*``, STATS ``roll_index`` and the roll check share them.

    HDU order (header ``HDUORDER = META_FIRST``): primary, coadd planes, STATS,
    ``DIRECT_/ALIGN_/ALIGNROLL_`` cut-outs, every ``WAVE-k`` (with the
    exposure's metadata, :func:`frame_header`), every ``DQ2D-k``, the -ROLL<r>
    coadds, then the per-exposure planes, exposure by exposure.
    """

    from astropy.io import fits
    from astropy.table import Table

    step = config.wavelength_step_um
    wave_sample = np.arange(config.wavelength_min_um, config.wavelength_max_um + step / 2, step)
    wave_sample_c = wave_sample[:-1] + step / 2.0
    n_frames = len(frames["fits"])
    meta = frames.get("meta") or [{} for _ in range(n_frames)]
    rolls = [m.get("roll", np.nan) for m in meta]
    angles = dispersion_angles(meta)
    roll_tol = float(getattr(config, "roll_group_tol_deg", 2.0))
    groups = roll_groups(angles, roll_tol)
    roll_of = {idx: r for r, members in enumerate(groups) for idx in members}
    combined, W, coverage, covx, covl, arr_w = _coadd(frames["fits"], wave_sample)
    from .rollcheck import roll_consistency

    line_check, roll_summary = roll_consistency(frames["fits"], getattr(config, "roll_check", None), groups=groups)
    linechk = _line_check_hdu(source_id, frames, config)

    from .background import SCATTERED_LIGHT

    scat = []
    for hdul in frames["fits"]:              # share of the central +-3 rows on halo / ghost pixels (flagged in prepare)
        dq = np.asarray(hdul["DQ2D"].data).astype(np.int64)
        mid = dq.shape[0] // 2 if dq.shape[0] < dq.shape[1] else dq.shape[1] // 2
        core = dq[mid - 3:mid + 4] if dq.shape[0] < dq.shape[1] else dq[:, mid - 3:mid + 4]
        use = (core & 1) == 0
        scat.append(float(np.mean((core[use] & SCATTERED_LIGHT) > 0)) if use.any() else 0.0)
    stats_rows = []
    for idx, hdul in enumerate(frames["fits"]):
        valid = arr_w[:, idx].sum(axis=-1) > 0
        stats_rows.append((idx, Path(frames["paths"][idx]).name, int(frames["scas"][idx]), hdul[0].header["x0"], hdul[0].header["y0"],
                           hdul["SPEC2D"].header["DIFF_X"], hdul["SPEC2D"].header["DIFF_Y"],
                           np.round(wave_sample_c[valid][0], 4) if np.any(valid) else np.nan,
                           np.round(wave_sample_c[valid][-1], 4) if np.any(valid) else np.nan,
                           float(hdul["WAVE"].header.get("SIGDYSYS", np.nan)), float(hdul["WAVE"].header.get("SIGDYPOS", np.nan)),
                           float(rolls[idx]), int(roll_of[idx]), float(meta[idx].get("pa_disp", np.nan)),
                           line_check[idx]["line_shift_pix"], line_check[idx]["line_snr"], line_check[idx]["line_xcen_pix"], scat[idx]))
    stats = Table(rows=stats_rows, names=["index", "name", "sca", "x0", "y0", "DIFF_X", "DIFF_Y", "wave_0", "wave_1",
                                          "sigma_dy_sys", "sigma_dy_pos", "roll", "roll_index", "pa_disp",
                                          "line_shift_pix", "line_snr", "line_xcen_pix", "scat_frac"])

    hdu = fits.PrimaryHDU()
    hdu.header["RA0"] = (float(source_row["RA"]), "source RA [deg]")
    hdu.header["DEC0"] = (float(source_row["DEC"]), "source Dec [deg]")
    hdu.header["N_coadd"] = (n_frames, "Number of coadded frames")
    hdu.header["N_ROLL"] = (len(groups), "Number of roll angles (-ROLL<r> coadds)")
    hdu.header["ROLLTOL"] = (roll_tol, "rolls: PA_DISP within this is one roll [deg]")
    hdu.header["ROLLCHK"] = (roll_summary["status"], "exposures agree on the lines: ok/shift/missing/offtrace/none/single")
    hdu.header["ROLLSHFT"] = (_card_value(roll_summary["max_shift_pix"]), "max |line shift| between exposures [pix]")
    hdu.header["ROLLREF"] = (int(roll_summary["ref"]), "reference exposure of the line check (-1: none)")
    hdu.header["ROLLWAVE"] = (_card_value(roll_summary["wave_A"] / 1e4 if np.isfinite(roll_summary["wave_A"]) else np.nan),
                              "wavelength of the checked line [um]")
    hdu.header["SCATFRAC"] = (round(max(scat), 3) if scat else 0.0, "max share of the trace on bright-star halo/ghost pixels")
    hdu.header["PIPELINE"] = ("RomanXYZ", "reduction pipeline")
    hdu.header["PIPEVER"] = (__version__, "pipeline version")
    hdu.header["COMMENT"] = f"RomanXYZ: Roman eXtraction by {run_user()}"
    hdu.header["date"] = (time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()), "UTC creation time")
    hdu.header["filter"] = ("GRISM", "Dispersing element")
    _copy_source_row_to_header(hdu.header, source_row, source_id)
    bunit = f"{config.flux_scale:g} erg/s/cm2/A"

    def image(data, name, comment, unit=bunit):
        h = fits.ImageHDU(np.float32(data.T), name=name)
        h.header["wave_1"] = (round(float(wave_sample_c[0]), 6), "first-pixel wavelength [um]")
        h.header["d_wave"] = (float(step), "wavelength step [um]")
        h.header["COMMENT"] = comment
        h.header["pixscale"] = (0.11, "cross-dispersion pixel scale [arcsec]")
        h.header["aperture"] = (int(config.trace_aperture_pix), "aperture half-width [pix]")
        if unit:
            h.header["BUNIT"] = unit
        return h

    def coadd_hdus(planes, Wc, cov, cx, cl, suffix="", what="all frames"):
        return [image(planes["SPEC2D"], "SPEC2D" + suffix, f"Sky-subtracted 2-D spectrum, {what} (contamination not removed)"),
                image(np.nan_to_num(Wc), "WHT2D" + suffix, "Inverse variance; ERR = WHT^-0.5", f"({bunit})^-2"),
                image(cov.astype(float), "COV2D" + suffix, "Coverage: number of frames contributing", ""),
                image(cx, "COVX2D" + suffix, "Covariance between cross-dispersion rows k and k+1", f"({bunit})^2"),
                image(cl, "COVL2D" + suffix, "Covariance between wavelength bins j and j+1", f"({bunit})^2"),
                image(planes["LINE2D"], "LINE2D" + suffix, "Continuum-filtered 2-D spectrum (gapped median along the trace)"),
                image(planes["CONTAM2D"], "CONTAM2D" + suffix, "Flat-f_nu contamination model from neighbouring sources"),
                image(planes["SPEC2D"] - np.nan_to_num(planes["CONTAM2D"]), "DECONTAM2D" + suffix, "SPEC2D - CONTAM2D: decontaminated 2-D spectrum"),
                image(planes["CONTAMERR2D"], "CONTAMERR2D" + suffix, "1-sigma uncertainty of CONTAM2D (systematic, linear)")]

    extended = is_extended(source_row, config)
    hdu.header["EXTENDED"] = (extended, "r50 >= EXTMINR: per-roll coadds, all per-exposure planes, stamps")
    hdu.header["EXTMINR"] = (float(getattr(config, "extended_min_flux_radius", 0.0)), "extended-source r50 limit [pix]")
    save_frames = bool(getattr(config, "save_frames", True))
    hdu.header["NFRAMEHD"] = (n_frames if save_frames else 0, "exposures with per-exposure HDUs (WAVE-k, k=0..n-1)")
    hdu.header["HDUORDER"] = ("META_FIRST", "WAVE-k (+ exposure metadata), DQ2D-k before the planes")
    from .rollcheck import ROLL_PLANES

    roll_hdus = []
    # compact sources seen at two or more roll angles keep the per-roll planes the line search's per-line roll rule
    # reads (rollcheck.ROLL_PLANES: about 0.35 MB per roll for a 3-roll source, against 0.8 MB for every plane)
    for r, members in enumerate(groups if extended or len(groups) > 1 else []):
        planes, Wr, cov_r, cx_r, cl_r, _ = _coadd([frames["fits"][i] for i in members], wave_sample)
        part = coadd_hdus(planes, Wr, cov_r, cx_r, cl_r, suffix=f"-ROLL{r}", what=f"roll {r}")
        if not extended:
            part = [h for h in part if h.name.split("-ROLL")[0] in ROLL_PLANES]
        pa = np.array([angles[i] for i in members], float)
        for h in part:
            h.header["ROLL"] = (_card_value(rolls[members[0]]), "roll angle of this coadd's first frame [deg]")
            h.header["PA_DISP"] = (_card_value(_circular_mean(pa)), "mean grouping angle (PA_DISP) of the frames [deg]")
            h.header["FRAMES"] = (",".join(map(str, members)), "frame indices in this coadd")
        roll_hdus.extend(part)
    # Readers that walk the exposures (line search, ownership, selection) open lazily and need only the headers,
    # WAVE-k and DQ2D-k: those come first and contiguous, the large per-exposure planes last.
    hdus = [hdu, *coadd_hdus(combined, W, coverage, covx, covl), fits.BinTableHDU(stats, name="STATS")]
    hdus.extend(direct_cutout_hdus(source_row, frames, meta, groups if extended else [],
                                   _STATE.get("mosaics") if "_STATE" in globals() else None,
                                   int(config.trace_aperture_pix), half=int(getattr(config, "direct_cutout_half", 25))))
    if linechk is not None:
        hdus.append(linechk)
    frame_hdus = []
    if save_frames:
        keep = None if extended else (*tuple(getattr(config, "compact_frame_planes", ("LINE2D", "WHT2D", "DQ2D"))), "WAVE")
        frame_hdus = _frame_hdus(frames, keep)
    small = ("WAVE-", "DQ2D-")
    for prefix in small:
        hdus.extend(h for h in frame_hdus if h.name.startswith(prefix))
    hdus.extend(roll_hdus)
    hdus.extend(h for h in frame_hdus if not h.name.startswith(small))
    return fits.HDUList(hdus)


def _line_check_hdu(source_id, frames, config):
    """``LINECHK`` (:func:`romanxyz.grism.linevet.linechk_hdu`): the single-detector and contamination-blob checks
    of every line of the stack (the line mask's detections), on the exposures' filtered planes; None when off."""

    from .linevet import CHECK_DEFAULTS, line_checks, linechk_hdu

    c = {**CHECK_DEFAULTS, **(getattr(config, "line_check", None) or {})}
    if not c.get("enabled", True) or not frames["fits"]:
        return None
    lm = frames.get("line_mask")
    try:
        if lm is None:          # no stack mask in the filter: detect the stack lines for the checks only
            cont = dict((_STATE.get("continuum_cfg") if "_STATE" in globals() else None) or {})
            lm = source_line_mask(frames["fits"], {**cont, "stack_mask": True, "mask_redshifts": None}, source_id)
        lines = [d for d in lm["lines"] if d.get("kind") == "det"]
        exps = []
        for hdul, sca in zip(frames["fits"], frames["scas"]):
            W = np.asarray(hdul["WHT2D"].data, float)
            with np.errstate(divide="ignore"):
                var = np.where(W > 0, 1.0 / W, np.nan)
            exps.append({"wave_A": np.asarray(hdul["WAVE"].data["wavelength"], float) * 1e4,
                         "L": np.asarray(hdul["LINE2D"].data, float), "var": var,
                         "C": np.asarray(hdul["CONTAM2D"].data, float) if "CONTAM2D" in hdul else None, "sca": int(sca)})
        rows = line_checks(exps, lines, c)
        for r, d in zip(rows, lines):
            r.update(snr_stack=d["snr"], kind=d["kind"])
        rows += [{"center_A": d["center_A"], "snr_stack": np.nan, "kind": d["kind"]} for d in lm["lines"] if d.get("kind") != "det"]
        return linechk_hdu(rows, lm)
    except Exception:  # noqa: BLE001 - a failed check is no check, never a failed extraction
        traceback.print_exc()
        return None


def _circular_mean(deg) -> float:
    deg = np.asarray(deg, float)
    deg = deg[np.isfinite(deg)]
    if not deg.size:
        return np.nan
    r = np.deg2rad(deg)
    return float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360.0)


def is_extended(source_row, config) -> bool:
    """Direct-image half-light radius >= ``extended_min_flux_radius`` (0: every source is extended)."""

    limit = float(getattr(config, "extended_min_flux_radius", 0.0) or 0.0)
    if limit <= 0:
        return True
    try:
        r = float(source_row.get("flux_radius", np.nan))
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(r) and r >= limit)


def frame_count(h) -> int:
    """Number of exposures with per-exposure extensions (``WAVE-k`` for k = 0 .. n-1), from the primary header only.

    Readers of the 2-D products should loop ``for k in range(frame_count(h))`` on a file opened with
    ``memmap=True, lazy_load_hdus=True`` and look the extensions up by name (:func:`frame_hdu`): products written
    with ``HDUORDER = META_FIRST`` hold every WAVE-k (with the exposure metadata) and DQ2D-k before the large
    per-exposure planes, so such a reader never touches those.  ``len(h)``, iterating over ``h`` or ``name in h``
    for a missing name read every header in the file.  ``NFRAMEHD`` is written by the current extract2d; older
    products fall back to ``N_COADD`` (their frames were saved unless ``save_frames`` was off, which
    :func:`frame_hdu` tolerates).
    """

    hdr = h[0].header
    for key in ("NFRAMEHD", "N_COADD"):
        if key in hdr:
            return int(hdr[key] or 0)
    ks = [int(x.name[5:]) for x in h if x.name.startswith("WAVE-") and x.name[5:].isdigit()]   # not an extract2d product
    return max(ks) + 1 if ks else 0


def frame_hdu(h, name: str, k):
    """Extension ``<name>-<k>``, or None if the product has none (finding that out reads every header of a v1 file:
    look up only planes the product keeps -- compact sources, header ``EXTENDED = F``, keep ``compact_frame_planes``
    + WAVE).  Format v2 (:mod:`~romanxyz.grism.spec2d`): built from the sidecar."""

    from .spec2d import _v2

    try:
        st = _v2(h)
        return st.hdu(name, int(k)) if st is not None else h[f"{name}-{int(k)}"]
    except (KeyError, IndexError):
        return None


def frame_indices(h) -> list[int]:
    """Exposure indices ``k`` of the per-exposure extensions (``WAVE-k``) of a 2-D product (from the primary header;
    older products without per-exposure HDUs give those that exist)."""

    n = frame_count(h)
    if n and h[0].header.get("NFRAMEHD") is None and frame_hdu(h, "WAVE", 0) is None:
        return []                                                  # an older product written without save_frames
    return list(range(n))


def frame_header(h, k):
    """Exposure ``k``'s metadata header (X0, Y0, SCA, DATAPATH, ROLL, PA_DISP, JAC11..22), or None.

    On ``WAVE-k`` (current products, one of the small extensions at the front of the file); older products carry
    it on ``SPEC2D-k``, or on ``LINE2D-k`` for compact sources (which keep no per-exposure SPEC2D)."""

    from .spec2d import _v2, exposure_header

    if _v2(h) is not None:
        hdr = exposure_header(h, int(k), "WAVE")
        return hdr if hdr is not None and "DATAPATH" in hdr else None
    wave = frame_hdu(h, "WAVE", k)
    if wave is not None and "DATAPATH" in wave.header:
        return wave.header
    names = ("SPEC2D", "LINE2D") if h[0].header.get("EXTENDED", True) else ("LINE2D", "SPEC2D")
    for name in names:
        x = frame_hdu(h, name, k)
        if x is not None and "DATAPATH" in x.header:
            return x.header
    return None


def direct_cutout_hdus(source_row, frames, meta, groups, mosaics, aper: int, half: int = 25) -> list:
    """Direct-image cut-outs of the source from the group's band mosaics (empty without mosaics), per band:

    * ``DIRECT_<band>``: (2 half + 1)^2 px, north up, east left, with its WCS;
    * ``ALIGN_<band>``: cube (exposure, row, column) on each exposure's 2-D geometry -- rows the strip's
      cross-dispersion rows (2 aper + 1, one per strip row), columns along increasing wavelength on the sky
      (:meth:`romanxyz.imaging.cutouts.Mosaics.aligned`); ``ALIGNROLL_<band>``: the same per roll coadd (orientation
      of the roll's first exposure).  ``ROWPA<i>`` / ``COLPA<i>`` give the position angles used.
    """

    from astropy.io import fits

    from ..imaging.cutouts import strip_orientation

    if not mosaics:
        return []
    ra, dec = float(source_row["RA"]), float(source_row["DEC"])
    n = 2 * aper + 1
    orient = []
    for idx, hdul in enumerate(frames["fits"]):
        jac = (meta[idx] if meta else {}).get("jacobian", (np.nan,) * 4)
        orient.append(strip_orientation(dict(zip(("JAC11", "JAC12", "JAC21", "JAC22"), jac)), hdul["WAVE"].data))
    out = []
    for band in mosaics.bands:
        img, hdr = mosaics.northup(band, ra, dec, half)
        if not np.isfinite(img).any():
            continue
        h = fits.ImageHDU(img, header=hdr, name=f"DIRECT_{band}")
        h.header["BUNIT"] = "electron/s"
        h.header["COMMENT"] = f"{band} mosaic cut-out, north up, east left"
        out.append(h)
        for name, which in ((f"ALIGN_{band}", list(range(len(orient)))), (f"ALIGNROLL_{band}", [m[0] for m in groups])):
            cube = np.full((len(which), n, n), np.nan, np.float32)
            h = fits.ImageHDU(name=name)
            for k, idx in enumerate(which):
                o = orient[idx]
                if o is None:
                    continue
                a = mosaics.aligned(band, ra, dec, o[0], o[1], n_rows=n, pixel_arcsec=o[2])
                if a is not None:
                    cube[k] = a
                h.header[f"ROWPA{k}"] = (round(o[0], 3), "PA of +row (cross-dispersion) E of N [deg]")
                h.header[f"COLPA{k}"] = (round(o[1], 3), "PA of +column (increasing wavelength) E of N [deg]")
            h.data = cube
            h.header["BUNIT"] = "electron/s"
            h.header["COMMENT"] = ("per exposure (as SPEC2D-<i>)" if name.startswith("ALIGN_") else "per roll coadd (as -ROLL<r>)") \
                + ": rows = the 2-D rows, columns along increasing wavelength"
            out.append(h)
    return out


FRAME_EXTENSIONS = ("SPEC2D", "WHT2D", "COVX2D", "DQ2D", "LINE2D", "CONTAM2D", "CONTAMERR2D", "WAVE")


def roll_row(header) -> dict:
    """The roll-consistency summary of one 2-D product header, for ``roll_check.ecsv``."""

    def num(key):
        v = header.get(key)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan

    return {"n_frames": int(header.get("N_COADD", 0)), "roll_check": str(header.get("ROLLCHK", "")),
            "roll_shift_pix": num("ROLLSHFT"), "roll_wave_um": num("ROLLWAVE")}


def _card_value(value):
    """A float for a FITS card, or ``None`` (undefined) when missing or not finite."""

    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _frame_hdus(frames, keep=None):
    """Per-exposure 2-D cutouts before coadding (SAPPHIRES ``store_all_2d_spec``).

    Kept on the native trace sampling -- one column per detector row, with the
    wavelength, sub-pixel weight and wavelength uncertainties in ``WAVE-i`` --
    because kinematic lensing fits line tilts in individual exposures taken at
    different roll angles, which the coadd averages away.
    """

    from astropy.io import fits

    out = []
    meta = frames.get("meta") or [{} for _ in frames["fits"]]
    names = [n for n in FRAME_EXTENSIONS if keep is None or n in keep]
    # the exposure's metadata header (frame_header): on WAVE-k, and as before on SPEC2D-k (LINE2D-k when compact)
    meta_on = ("WAVE", "SPEC2D" if "SPEC2D" in names else "LINE2D")
    for idx, hdul in enumerate(frames["fits"]):
        for name in names:
            if name not in hdul:
                continue
            h = hdul[name].copy()
            h.header["EXTNAME"] = f"{name}-{idx}"
            if name in meta_on:
                h.header["X0"] = hdul[0].header["x0"]
                h.header["Y0"] = hdul[0].header["y0"]
                h.header["SCA"] = int(frames["scas"][idx])
                h.header["DATAPATH"] = Path(frames["paths"][idx]).name
                m = meta[idx]
                h.header["ROLL"] = (_card_value(m.get("roll")), "telescope roll angle [deg]")
                h.header["PA_DISP"] = (_card_value(m.get("pa_disp")), "PA of +y (dispersion) E of N [deg]")
                for key, val in zip(("JAC11", "JAC12", "JAC21", "JAC22"), m.get("jacobian", (np.nan,) * 4)):
                    h.header[key] = (_card_value(val), "d(E,N)/d(x,y) at source [arcsec/px]")
            out.append(h)
            if name == "CONTAM2D" and "SPEC2D" in hdul and "SPEC2D" in names:
                d = fits.ImageHDU(np.float32(hdul["SPEC2D"].data - np.nan_to_num(hdul["CONTAM2D"].data)), name=f"DECONTAM2D-{idx}")
                d.header["COMMENT"] = "SPEC2D - CONTAM2D: decontaminated 2-D spectrum of this exposure"
                out.append(d)
    return out


def _frame_arrays(hdul):
    """Frame planes as (n_rows, aperture) arrays plus variance, covariance and wavelength."""

    planes = {name: np.asarray(hdul[name].data, dtype=float).T for name in PLANES if name in hdul}
    planes.setdefault("CONTAM2D", np.zeros_like(planes["SPEC2D"]))
    planes.setdefault("CONTAMERR2D", np.zeros_like(planes["SPEC2D"]))
    wht = np.nan_to_num(np.asarray(hdul["WHT2D"].data, dtype=float).T, posinf=0.0, neginf=0.0)
    dq = np.asarray(hdul["DQ2D"].data).T
    covx = np.asarray(hdul["COVX2D"].data, dtype=float).T if "COVX2D" in hdul else np.zeros_like(wht)
    bad = (dq % 2 == 1) | ~np.isfinite(planes["SPEC2D"]) | (wht <= 0)
    with np.errstate(divide="ignore"):
        var = np.where(bad, np.inf, 1.0 / np.where(wht > 0, wht, 1.0))
    covx = np.where(bad, 0.0, np.nan_to_num(covx))
    wave = np.asarray(hdul["WAVE"].data["wavelength"], dtype=float)
    if wave.size and wave[0] > wave[-1]:
        wave, var, covx = wave[::-1], var[::-1], covx[::-1]
        planes = {k: v[::-1] for k, v in planes.items()}
    return wave, planes, var, covx


def _resample_frame_to_grid(hdul, wave_sample):
    """One frame on the common wavelength grid.

    Returns ``{SPEC2D, LINE2D, CONTAM2D, VAR, COVX, COVL}`` with shape
    ``(n_bins, aperture)``.  For a grid at or finer than the native ~10.5 A/px
    sampling, each output bin is the linear interpolation of the two bracketing
    native samples ``(1 - t) a_i + t a_{i+1}``; variance and covariances follow
    from those weights (``COVL`` is non-zero when neighbouring bins share a
    native sample).  For a coarser grid, native samples are inverse-variance
    averaged within each bin (SAPPHIRES's bin sums) and ``COVL = 0``.
    """

    wave, planes, var, covx = _frame_arrays(hdul)
    centers = 0.5 * (wave_sample[1:] + wave_sample[:-1])
    n_bins, height = centers.size, var.shape[1]
    out = {k: np.full((n_bins, height), np.nan) for k in PLANES}
    out.update({"VAR": np.full((n_bins, height), np.inf), "COVX": np.zeros((n_bins, height)), "COVL": np.zeros((n_bins, height))})
    if wave.size < 2:
        return out
    native = float(np.median(np.diff(wave)))
    if np.median(np.diff(wave_sample)) < 1.2 * native:
        inside = (centers >= wave[0]) & (centers <= wave[-1])
        j = np.where(inside)[0]
        i = np.clip(np.searchsorted(wave, centers[j]) - 1, 0, wave.size - 2)
        t = ((centers[j] - wave[i]) / (wave[i + 1] - wave[i]))[:, None]
        for k in PLANES:
            out[k][j] = (1 - t) * planes[k][i] + t * planes[k][i + 1]
        out["VAR"][j] = (1 - t) ** 2 * var[i] + t ** 2 * var[i + 1]
        out["COVX"][j] = (1 - t) ** 2 * covx[i] + t ** 2 * covx[i + 1]
        # bins j and j+1 (both inside) share native samples when their brackets overlap
        same = (i[1:] == i[:-1])[:, None]
        nxt = (i[1:] == i[:-1] + 1)[:, None]
        t0, t1 = t[:-1], t[1:]
        cl = np.where(same, (1 - t0) * (1 - t1) * var[i[:-1]] + t0 * t1 * var[i[:-1] + 1],
                      np.where(nxt, t0 * (1 - t1) * var[i[:-1] + 1], 0.0))
        cl[~np.isfinite(cl)] = 0.0
        out["COVL"][j[:-1]] = cl
        out["COVX"][~np.isfinite(out["COVX"])] = 0.0
        return out
    starts = np.searchsorted(wave, wave_sample[:-1], side="right")
    ends = np.searchsorted(wave, wave_sample[1:], side="right")
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(np.isfinite(var), 1.0 / var, 0.0)
        den = _bin_sums(w, starts, ends)
        for k in PLANES:
            out[k] = _bin_sums(np.nan_to_num(planes[k]) * w, starts, ends) / den
        out["VAR"] = np.where(den > 0, 1.0 / den, np.inf)
        wx = np.zeros_like(w)
        wx[:, :-1] = w[:, :-1] * w[:, 1:] * covx[:, :-1]
        dd = np.ones_like(den)
        dd[:, :-1] = den[:, :-1] * den[:, 1:]
        out["COVX"] = np.nan_to_num(_bin_sums(wx, starts, ends) / dd)
    return out


def _bin_sums(values, starts, ends):
    cumulative = np.zeros((values.shape[0] + 1, values.shape[1]), dtype=float)
    np.cumsum(values, axis=0, out=cumulative[1:])
    return cumulative[ends] - cumulative[starts]


def _copy_source_row_to_header(header, source_row, source_id):
    header["COMMENTS"] = "Below is information taken from the input catalog:"
    header["ID"] = int(source_id)
    for name, value in source_row.items():
        try:
            if isinstance(value, float) and not np.isfinite(value):
                value = str(value)
            header["HIERARCH " + name] = value
        except Exception:  # noqa: BLE001 - header-unfriendly values are skipped
            continue


_EXPOSURE_HDU = __import__("re").compile(r"^(WAVE|DQ2D|WHT2D|LINE2D|SPEC2D|CONTAM2D|CONTAMERR2D|DECONTAM2D|COV2D|COVX2D|COVL2D)-\d+$")


def prune_exposure_planes(path) -> int:
    """Strip the per-exposure planes from a 2-D product, in place: every ``<PLANE>-<i>`` extension and the per-exposure
    ``ALIGN_<band>`` cubes go; the coadd, ``STATS``, the direct cut-outs, the per-roll coadds (``-ROLL<r>``,
    ``ALIGNROLL_<band>``) and ``WAVE-0`` (the strip orientation of the first exposure) stay.  The primary header gets
    ``PRUNED = T`` and ``NFRAMEHD = 0``, so exposure loops skip the file.  Returns the number of extensions removed
    (0 if the file was already pruned).  Used by the ``prune`` step for sources without a line candidate."""
    from astropy.io import fits

    path = Path(path)
    if int(fits.getheader(path, 0).get("PRODVER", 1)) >= 2:
        from .spec2d import prune_v2

        return prune_v2(path)
    with fits.open(path) as h:
        if h[0].header.get("PRUNED", False):
            return 0
        keep, drop = [], 0
        for x in h:
            if (_EXPOSURE_HDU.match(x.name) and x.name != "WAVE-0") or x.name.startswith("ALIGN_"):
                drop += 1
                continue
            keep.append(x.copy())
        keep[0].header["PRUNED"] = (True, "per-exposure planes removed (no line candidate)")
        keep[0].header["NFRAMEHD"] = 0
        tmp = path.with_suffix(".pruning.fits")
        fits.HDUList(keep).writeto(tmp, overwrite=True)
    os.replace(tmp, path)
    return drop

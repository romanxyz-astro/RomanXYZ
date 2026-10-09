"""Trace self-calibration from the science data.

Pre-launch trace models (and simulations made with different ones) disagree
with the data by small, smoothly varying offsets; direct-to-grism astrometry
adds its own.  This step measures them on bright, compact, isolated sources in
the grism exposures themselves:

``dx`` (cross-dispersion)
    median offset of Gaussian centroids along the trace from the model trace.
``dy`` (along dispersion = wavelength zero point)
    shift that best matches the observed along-trace count profile with
    ``S(lambda(y)) * dlambda/dy * (a + b lambda)`` -- the sensitivity cut-on and
    cut-off pin it; the linear term absorbs the unknown SED slope.

Per SCA, a linear field model ``c0 + cx x/4088 + cy y/4088`` is fitted to each
offset with iterative clipping (a constant when there are few calibrators) and
written to ``trace_offsets.ecsv``.  Setting ``grism.trace.apply_self_calibration``
makes every later step use it (:class:`romanxyz.grism.trace.TraceOffsets`).
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
from astropy.table import Table


def _gauss(x, a, c, s, b0, b1):
    return a * np.exp(-0.5 * ((x - c) / s) ** 2) + b0 + b1 * x


def select_calibrators(source_list: Table, catalog: Table, max_n: int = 60, min_snr: float = 50.0,
                       max_flux_radius: float = 2.5, isolation_pix: float = 6.0, isolation_ratio: float = 0.15) -> Table:
    """Bright compact sources whose trace has no comparably bright neighbour trace."""

    cat = {int(r["ID"]): r for r in catalog}
    rows = []
    for row in source_list:
        c = cat.get(int(row["ID"]))
        if c is None or not np.isfinite(c["snr"]) or c["snr"] < min_snr or row["coverage"] < 0.95:
            continue
        if "flux_radius" in catalog.colnames and np.isfinite(c["flux_radius"]) and c["flux_radius"] > max_flux_radius:
            continue
        rows.append((int(row["ID"]), float(row["x0"]), float(row["y0"]), float(c["kron_flux"])))
    if not rows:
        return Table(names=["ID", "x0", "y0", "flux"], dtype=[int, float, float, float])
    arr = np.array(rows)
    all_x, all_y = np.asarray(source_list["x0"]), np.asarray(source_list["y0"])
    all_f = np.array([float(cat[int(i)]["kron_flux"]) if int(i) in cat else 0.0 for i in source_list["ID"]])
    keep = [i for i, (_, x0, y0, flux) in enumerate(arr)
            if ((np.abs(all_x - x0) < isolation_pix) & (np.abs(all_y - y0) < 900) & (all_f > isolation_ratio * flux)).sum() <= 1]
    arr = arr[keep]
    arr = arr[np.argsort(-arr[:, 3])][:max_n]
    return Table(arr, names=["ID", "x0", "y0", "flux"], dtype=[int, float, float, float])


def measure_source(image, sca, x0, y0, trace_model, sensitivity, wave_fit=(1.1, 1.8), search=250.0):
    """Return ``(dx, dy, n_rows)`` for one calibrator (model offsets are ignored here)."""

    from scipy.optimize import curve_fit

    model = copy.copy(trace_model)
    model.offsets = type(trace_model.offsets)()
    model.wave_range = (0.75, 2.2)  # wide, so shifted models are not clamped at the band edges
    dxs, dys, wavs = model.trace(sca, x0, y0)
    npix = image.shape[0]
    xt, yt = x0 + dxs, y0 + dys
    ok = (yt >= 4) & (yt <= npix - 5) & (xt >= 12) & (xt <= npix - 13)
    sel = ok & (wavs >= wave_fit[0]) & (wavs <= wave_fit[1])
    centers = []
    for xi, yi in zip(xt[sel][::4], yt[sel][::4]):
        xx = np.arange(int(round(xi)) - 6, int(round(xi)) + 7)
        v = np.asarray(image[int(round(yi)), xx], dtype=float)
        if not np.all(np.isfinite(v)):
            continue
        try:
            p, _ = curve_fit(_gauss, xx - xi, v, p0=[np.nanmax(v), 0.0, 1.0, np.nanmedian(v), 0.0], maxfev=400)
        except Exception:  # noqa: BLE001
            continue
        if p[0] > 0 and 0.4 < abs(p[2]) < 3 and abs(p[1]) < 4:
            centers.append(p[1])
    if len(centers) < 20:
        return np.nan, np.nan, len(centers)
    dx = float(np.median(centers))

    rows = np.rint(yt[ok]).astype(int)
    cols = np.rint(xt[ok] + dx).astype(int)
    obs = np.array([np.nansum(image[r, c - 3:c + 4]) for r, c in zip(rows, cols)])
    lam, dyo = wavs[ok], dys[ok]
    dlam = np.abs(np.gradient(lam))

    def chi2(shift):
        lam_s = np.interp(dyo - shift, dys, wavs)
        m = sensitivity(sca, lam_s) * dlam
        design = np.vstack([m, m * (lam_s - 1.5)]).T
        coef, *_ = np.linalg.lstsq(design, obs, rcond=None)
        return float(np.nansum((obs - design @ coef) ** 2))

    coarse = np.arange(-search, search + 0.1, 2.0)
    best = coarse[int(np.argmin([chi2(s) for s in coarse]))]
    fine = np.arange(best - 3, best + 3.01, 0.25)
    return dx, float(fine[int(np.argmin([chi2(s) for s in fine]))]), len(centers)


def _calibrate_frame(task: dict) -> list[tuple]:
    import warnings

    from astropy.io import fits

    config = task["config"]
    sl = Table.read(task["list"], format="ascii.ecsv")
    sca = int(sl.meta["sca"])
    cals = select_calibrators(sl, task["catalog"], max_n=int(config.get("max_sources", 60)), min_snr=float(config.get("min_snr", 50.0)))
    rows = []
    if len(cals) == 0:
        return rows
    image = fits.getdata(task["frame"], "SCI")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for row in cals:
            dx, dy, n = measure_source(image, sca, row["x0"], row["y0"], task["trace"], task["sens"],
                                       search=float(config.get("search_pix", 250.0)))
            if np.isfinite(dx):
                rows.append((sca, int(row["ID"]), row["x0"], row["y0"], dx, dy, n))
    return rows


def _fit_field(x, y, v, min_linear: int = 8, nclip: int = 4):
    """Clipped linear field model ``c0 + cx x/4088 + cy y/4088`` (or a constant)."""

    keep = np.isfinite(v)
    for _ in range(nclip):
        if keep.sum() >= min_linear:
            A = np.c_[np.ones(keep.sum()), x[keep] / 4088.0, y[keep] / 4088.0]
            coef, *_ = np.linalg.lstsq(A, v[keep], rcond=None)
            pred = coef[0] + coef[1] * x / 4088.0 + coef[2] * y / 4088.0
        else:
            coef = np.array([np.nanmedian(v[keep]), 0.0, 0.0])
            pred = np.full_like(v, coef[0])
        res = v - pred
        mad = 1.4826 * np.nanmedian(np.abs(res[keep] - np.nanmedian(res[keep])))
        new = np.isfinite(v) & (np.abs(res) < max(3 * mad, 1.0))
        if new.sum() == keep.sum() or new.sum() < 3:
            break
        keep = new
    rms = float(np.nanstd((v - pred)[keep])) if keep.any() else np.nan
    return coef, rms, int(keep.sum())


def calibrate_traces(frames: dict[str, Path], source_lists: dict[str, Path], catalog: Table, trace_model, sensitivity,
                     output_path: str | Path, config: dict | None = None) -> Table:
    """Measure per-SCA trace offsets.  ``frames``/``source_lists`` are keyed by grism file."""


    from ..parallel import map_workers

    config = config or {}
    tasks = [{"frame": str(frame), "list": str(source_lists[key]), "catalog": catalog, "trace": trace_model,
              "sens": sensitivity, "config": config} for key, frame in frames.items()]
    per_source = [row for rows in map_workers(_calibrate_frame, tasks, int(config.get("n_workers", 1))) for row in rows]
    src = Table(rows=per_source or None, names=["sca", "ID", "x0", "y0", "dx", "dy", "n_rows"],
                dtype=[int, int, float, float, float, float, int])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    src.write(output_path.with_name("trace_offsets_per_source.ecsv"), format="ascii.ecsv", overwrite=True)
    rows = []
    for sca in sorted(set(int(s) for s in src["sca"])):
        sub = src[src["sca"] == sca]
        if len(sub) < int(config.get("min_sources", 3)):
            continue
        x, y = np.asarray(sub["x0"]), np.asarray(sub["y0"])
        cdx, rdx, ndx = _fit_field(x, y, np.asarray(sub["dx"]))
        cdy, rdy, ndy = _fit_field(x, y, np.asarray(sub["dy"]))
        rows.append((sca, *cdx, rdx, *cdy, rdy, len(sub), ndy))
    names = ["sca", "dx_c0", "dx_cx", "dx_cy", "dx_rms", "dy_c0", "dy_cx", "dy_cy", "dy_rms", "n_sources", "n_used_dy"]
    table = Table(rows=rows or None, names=names, dtype=[int] + [float] * 8 + [int, int])
    table.meta["backend"] = getattr(trace_model, "name", "")
    table.meta["model"] = "offset = c0 + cx * x/4088 + cy * y/4088 (pixels)"
    table.write(output_path, format="ascii.ecsv", overwrite=True)
    return table

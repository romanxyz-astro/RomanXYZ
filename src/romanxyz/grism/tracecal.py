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
offset (a constant when there are few calibrators): a robust L1 start, then
iterative clipping.  Measurements that end at the edge of the shift search are
failures and are dropped.  Each SCA's ``dy`` solution passes a gate
(``max_rms_pix``, ``min_keep_fraction``, ``min_sources``) or is ``rejected``,
and is applied only when the offsets exceed ``min_apply_pix``.  The table records per SCA:

* ``dy_sigma`` -- the 1-sigma along-dispersion error of a source *after*
  correction: the calibrators' residual rms about the field model, plus the
  fit's own error;
* ``dy_sigma_raw`` -- the same *without* correction: the robust rms of the
  measured offsets about zero (what an uncalibrated trace model is off by);
* ``status`` -- ``linear`` or ``constant`` (applied), ``rejected`` (failed the
  gate) or ``small`` (offsets below ``min_apply_pix``: the estimator's own bias
  would dominate), neither corrected.

Stars measured in more than one exposure (two rolls, dithers) give a check
that needs no truth table: the robust rms of their exposure-to-exposure ``dy``
differences, raw and after correction (table meta ``pair_*``).  A two-roll
coadd mis-aligns its lines by about the raw value when the correction is not
applied.

Setting ``grism.trace.apply_self_calibration`` makes every later step use the
correction (:class:`romanxyz.grism.trace.TraceOffsets`); either way the
wavelength errors come from the measured scatter.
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


def measure_source(image, sca, x0, y0, trace_model, sensitivity, wave_fit=(1.1, 1.8), search=250.0, search_x: int = 15):
    """Return ``(dx, dy, n_rows)`` for one calibrator (model offsets are ignored here).

    ``dx``: first a coarse offset, the peak of the median of the frame along the model path within
    ``+-search_x`` px, then Gaussian centres of every fourth row around the model path plus that offset.
    """

    from scipy.optimize import curve_fit

    model = copy.copy(trace_model)
    model.offsets = type(trace_model.offsets)()
    model.wave_range = (0.75, 2.2)  # wide, so shifted models are not clamped at the band edges
    dxs, dys, wavs = model.trace(sca, x0, y0)
    npix = image.shape[0]
    xt, yt = x0 + dxs, y0 + dys
    ok = (yt >= 4) & (yt <= npix - 5) & (xt >= 12) & (xt <= npix - 13)
    ok &= (xt >= 12 + search_x) & (xt <= npix - 13 - search_x)
    sel = ok & (wavs >= wave_fit[0]) & (wavs <= wave_fit[1])
    if sel.sum() < 20:
        return np.nan, np.nan, 0
    offs = np.arange(-search_x, search_x + 1)
    stack = np.nanmedian(np.asarray(image, float)[np.rint(yt[sel]).astype(int)[:, None],
                                                  np.rint(xt[sel]).astype(int)[:, None] + offs[None, :]], axis=0)
    coarse = float(offs[int(np.nanargmax(stack))]) if np.isfinite(stack).any() else 0.0
    centers = []
    for xi, yi in zip(xt[sel][::4] + coarse, yt[sel][::4]):
        xx = np.arange(int(round(xi)) - 6, int(round(xi)) + 7)
        v = np.asarray(image[int(round(yi)), xx], dtype=float)
        if not np.all(np.isfinite(v)):
            continue
        try:
            p, _ = curve_fit(_gauss, xx - xi, v, p0=[np.nanmax(v), 0.0, 1.0, np.nanmedian(v), 0.0], maxfev=400)
        except Exception:  # noqa: BLE001
            continue
        if p[0] > 0 and 0.4 < abs(p[2]) < 3 and abs(p[1]) < 4:
            centers.append(p[1] + coarse)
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
    if abs(best) >= search - 2.0:  # minimum at the edge of the search: no real match
        return dx, np.nan, len(centers)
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
        for row in cals:   # failed measurements are kept as NaN: "found stars, could not measure them" is a diagnosis
            dx, dy, n = measure_source(image, sca, row["x0"], row["y0"], task["trace"], task["sens"],
                                       search=float(config.get("search_pix", 250.0)), search_x=int(config.get("search_x_pix", 15)))
            rows.append((sca, int(row["ID"]), row["x0"], row["y0"], dx, dy, n))
    return rows


def _l1_plane(x, y, v, n_iter: int = 30):
    """Least-absolute-deviation plane ``c0 + cx x/4088 + cy y/4088`` (IRLS), a start the outliers cannot drag."""

    A = np.c_[np.ones(v.size), x / 4088.0, y / 4088.0]
    coef = np.array([np.median(v), 0.0, 0.0])
    for _ in range(n_iter):
        w = 1.0 / np.maximum(np.abs(v - A @ coef), 0.5)
        coef = np.linalg.lstsq(A * w[:, None] ** 0.5, v * w ** 0.5, rcond=None)[0]
    return coef


def _fit_field(x, y, v, min_linear: int = 8, nclip: int = 6):
    """Clipped linear field model ``c0 + cx x/4088 + cy y/4088`` (or a constant).

    Returns ``(coef, rms, n_used)``; the clipping starts from a robust fit, so a
    few wild measurements cannot pull the first solution off the good ones.
    """

    x, y, v = np.asarray(x, float), np.asarray(y, float), np.asarray(v, float)
    ok = np.isfinite(v)
    linear = ok.sum() >= min_linear

    def predict(c):
        return c[0] + c[1] * x / 4088.0 + c[2] * y / 4088.0

    coef = _l1_plane(x[ok], y[ok], v[ok]) if linear else np.array([np.nanmedian(v[ok]), 0.0, 0.0]) if ok.any() else np.zeros(3)
    keep = ok.copy()
    for _ in range(nclip):
        res = v - predict(coef)
        mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        new = ok & (np.abs(res) < max(3 * mad, 1.0))
        if new.sum() < 3:
            break
        converged = np.array_equal(new, keep)
        keep = new
        if linear and keep.sum() >= min_linear:
            A = np.c_[np.ones(keep.sum()), x[keep] / 4088.0, y[keep] / 4088.0]
            coef = np.linalg.lstsq(A, v[keep], rcond=None)[0]
        else:
            coef = np.array([np.median(v[keep]), 0.0, 0.0])
        if converged:
            break
    rms = float(np.nanstd((v - predict(coef))[keep])) if keep.any() else np.nan
    return coef, rms, int(keep.sum())


def _robust_rms(v) -> float:
    """sqrt(median^2 + (1.4826 MAD)^2): typical size of ``v`` about zero, insensitive to wild values."""

    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return np.nan
    med = np.median(v)
    return float(np.hypot(med, 1.4826 * np.median(np.abs(v - med))))


def _pair_check(src: Table, coefs: dict) -> dict:
    """Exposure-to-exposure ``dy`` differences of stars measured more than once: robust rms raw and corrected."""

    raw, cor = [], []
    by_id = {}
    for r in src:
        if np.isfinite(r["dy"]):
            c = coefs.get(int(r["sca"]))
            model = 0.0 if c is None else c[0] + c[1] * r["x0"] / 4088.0 + c[2] * r["y0"] / 4088.0
            by_id.setdefault(int(r["ID"]), []).append((float(r["dy"]), float(r["dy"] - model)))
    for vals in by_id.values():
        for a in vals[1:]:
            raw.append(a[0] - vals[0][0])
            cor.append(a[1] - vals[0][1])
    rr = lambda d: float(1.4826 * np.median(np.abs(np.asarray(d) - np.median(d)))) if d else np.nan  # noqa: E731
    return {"pair_n": len(raw), "pair_rms_raw": rr(raw), "pair_rms_corrected": rr(cor)}


def solve_sca(x, y, dx, dy, max_rms_pix: float = 15.0, min_keep_fraction: float = 0.4, min_sources: int = 3,
              min_apply_pix: float = 5.0) -> dict:
    """One SCA's offsets from its calibrators, with the acceptance gate.

    ``rejected`` when fewer than ``min_sources`` (or ``min_keep_fraction`` of the
    measured) calibrators survive clipping, or their residual rms exceeds
    ``max_rms_pix``.  ``small`` when the measured offsets are within
    ``min_apply_pix`` of zero (robust rms): the model is already good to the
    estimator's own bias (about -1.4 px on exact models), so correcting would
    only add it.  Neither is corrected; both get ``dy_sigma = dy_sigma_raw``.
    """

    x, y, dy = np.asarray(x, float), np.asarray(y, float), np.asarray(dy, float)
    cdx, rdx, _ = _fit_field(x, y, np.asarray(dx, float))
    n_meas = int(np.isfinite(dy).sum())
    cdy, rdy, ndy = _fit_field(x, y, dy) if n_meas else (np.zeros(3), np.nan, 0)
    raw = _robust_rms(dy)
    n_par = 3 if ndy >= 8 else 1  # _fit_field fits a plane from min_linear = 8 points
    if ndy < min_sources or not np.isfinite(rdy) or rdy > max_rms_pix or ndy < min_keep_fraction * n_meas:
        status, sigma = "rejected", raw
    elif raw < min_apply_pix:
        status, sigma = "small", raw
    else:
        status, sigma = ("linear" if n_par == 3 else "constant"), float(rdy * np.sqrt(1.0 + n_par / ndy))
    return {"dx": tuple(cdx), "dx_rms": rdx, "dy": tuple(cdy), "dy_rms": rdy, "n_used_dy": ndy, "n_measured_dy": n_meas,
            "dy_sigma": sigma, "dy_sigma_raw": raw, "status": status}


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
    gate = {"max_rms_pix": float(config.get("max_rms_pix", 15.0)), "min_keep_fraction": float(config.get("min_keep_fraction", 0.4)),
            "min_sources": int(config.get("min_sources", 3)), "min_apply_pix": float(config.get("min_apply_pix", 5.0))}
    rows, applied = [], {}
    for sca in sorted(set(int(s) for s in src["sca"])):
        sub = src[src["sca"] == sca]
        if len(sub) < gate["min_sources"]:
            continue
        sol = solve_sca(sub["x0"], sub["y0"], sub["dx"], sub["dy"], **gate)
        if sol["status"] in ("linear", "constant"):
            applied[sca] = sol["dy"]
        rows.append((sca, *sol["dx"], sol["dx_rms"], *sol["dy"], sol["dy_rms"], len(sub), sol["n_used_dy"], sol["n_measured_dy"],
                     sol["dy_sigma"], sol["dy_sigma_raw"], sol["status"]))
    names = ["sca", "dx_c0", "dx_cx", "dx_cy", "dx_rms", "dy_c0", "dy_cx", "dy_cy", "dy_rms", "n_sources", "n_used_dy",
             "n_measured_dy", "dy_sigma", "dy_sigma_raw", "status"]
    table = Table(rows=rows or None, names=names, dtype=[int] + [float] * 8 + [int, int, int, float, float, str])
    table.meta["backend"] = getattr(trace_model, "name", "")
    table.meta["model"] = "offset = c0 + cx * x/4088 + cy * y/4088 (pixels)"
    table.meta["gate"] = gate
    table.meta.update(_pair_check(src, applied))
    table.meta["n_calibrators"] = len(src)
    table.meta["n_measured_dx"] = int(np.isfinite(np.asarray(src["dx"], float)).sum()) if len(src) else 0
    table.meta["n_measured_dy"] = int(np.isfinite(np.asarray(src["dy"], float)).sum()) if len(src) else 0
    table.write(output_path, format="ascii.ecsv", overwrite=True)
    return table

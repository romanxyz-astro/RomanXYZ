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

Per SCA, a field model in position (:func:`romanxyz.grism.trace.field_value`) is
fitted to each offset: quadratic when enough calibrators survive and it fits clearly
better, else linear ``c0 + cx x/4088 + cy y/4088``, else a constant; a robust L1
start, then iterative clipping.  Measurements that end at the edge of the shift search are
failures and are dropped.  Each SCA's ``dy`` solution passes a gate
(``max_rms_pix``, ``min_keep_fraction``, ``min_sources``) or is ``rejected``,
and is applied only when the offsets exceed ``min_apply_pix``.  The table records per SCA:

* ``dy_sigma`` -- the 1-sigma along-dispersion error of a source *after*
  correction: the calibrators' residual rms about the field model, plus the
  fit's own error;
* ``dy_sigma_raw`` -- the same *without* correction: the robust rms of the
  measured offsets about zero (what an uncalibrated trace model is off by);
* ``status`` -- ``quadratic``, ``linear`` or ``constant`` (applied), ``rejected`` (failed the
  gate) or ``small`` (``dy`` offsets below ``min_apply_pix``, where the estimator's own bias
  would dominate, and ``dx`` offsets below ``min_apply_dx_pix``): the field is not applied, but the
  per-exposure constants carry the SCA's mean offset (below).

On top of the field, each grism exposure gets one constant per offset: its pointing relative to the
direct-image catalog, which differs from exposure to exposure by a fraction of a pixel to about a pixel across and along the
dispersion (several rolls and dithers: tens of exposures per SCA).  Field and constants are fitted together
(:func:`solve_sca_frames`); a constant from few stars is shrunk toward zero by its error against the spread of
the constants (measured on SCAs with at least three well-sampled exposures, else the prior ``frame_tau_prior_pix``).
On a ``small`` SCA the field is not applied, so each exposure's constant is measured from the raw star offsets: the
field's mean over its stars (``dy`` corrected for the estimator bias ``dy_bias_pix``) plus its shrunk deviation.  A
visit-wide pointing offset (the same ~1 px shift on all SCAs) is then corrected even where
the base model needs no field.  An exposure whose stars mostly disagree with the shared field locked on a wrong
start; it is left out of the fit, measured again starting each star at the field's prediction, and keeps no
constant if it still disagrees.  The constants go to ``trace_offsets_frames.ecsv``.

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

from .trace import APPLIED_STATUSES, field_value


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
        saturated = "saturated" in catalog.colnames and bool(c["saturated"])      # large flux_radius, but a star
        if not saturated and "flux_radius" in catalog.colnames and np.isfinite(c["flux_radius"]) and c["flux_radius"] > max_flux_radius:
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


def _star_like(row, edge: float = 150.0, npix: int = 4088) -> bool:
    """Round, away from the direct image's edges (where detector-edge junk and streaks pose as bright sources)."""

    if not (np.isfinite(row["kron_flux"]) and row["kron_flux"] > 0):
        return False
    if "a" in row.colnames and "b" in row.colnames and not (row["b"] >= 0.5 * row["a"]):
        return False
    if (getattr(row, "meta", None) or {}).get("xy_frame") == "mosaic":
        return True         # deep catalogue (imaging/deepcat.py): x, y on the mosaic grid, no detector edge to avoid
    return bool(edge <= row["x"] < npix - edge and edge <= row["y"] < npix - edge)


def coarse_alignment(image, source_list: Table, catalog: Table, trace_model, sensitivity, n_bright: int = 10,
                     search=(400, 900), min_contrast: float = 1.5, min_sep: int = 25, n_candidates: int = 5) -> dict:
    """Global translation of the real traces relative to the model, for offsets beyond the per-star searches.

    Only the ``n_bright`` brightest round sources away from the edges (saturated stars, when the catalog flags
    at least three) take part: in a crowded field their traces (often of saturated
    stars, with broad halos) are the only ones that cannot be confused with a neighbour's, while the many
    fainter traces make chance alignments.  Their model traces (offsets ignored, 1.0-1.9 um, Gaussian
    sigma 4 px across, weight sqrt(flux)) are cross-correlated (FFT) with the frame smoothed by the same
    width, over ``|tx| <= search[0]``, ``|ty| <= search[1]``.  ``contrast`` is the peak over the best peak at
    least ``min_sep`` px away across the dispersion; ``used`` is False (and the shift zero) below
    ``min_contrast``.  A long trace matches itself shifted along its length, so ``dy`` is a starting point
    that the per-star fit refines within ``search_pix``.  Returns ``{dx, dy, contrast, n, used, candidates}``;
    ``candidates`` are the ``n_candidates`` strongest distinct peaks, best first.
    """

    from scipy import ndimage

    model = copy.copy(trace_model)
    model.offsets = type(trace_model.offsets)()
    model.wave_range = (1.0, 1.9)
    flux = {int(r["ID"]): float(r["kron_flux"]) for r in catalog if _star_like(r)}
    sl = source_list[[int(i) in flux and c >= 0.8 for i, c in zip(source_list["ID"], source_list["coverage"])]]
    if "sat_npix" in catalog.colnames:
        # Brighter than saturation but unsaturated is a galaxy or junk (amplifier glow, streaks): saturated stars
        # only, ranked and weighted by their saturated area (their Kron fluxes are lower limits).
        npx = {int(r["ID"]): float(r["sat_npix"]) for r in catalog if r["sat_npix"] >= 4}
        if sum(int(i) in npx for i in sl["ID"]) >= 3:
            sl = sl[[int(i) in npx for i in sl["ID"]]]
            flux = {i: npx[i] ** 1.5 for i in npx}                     # weight sqrt(flux) = area^0.75
    none = {"dx": 0.0, "dy": 0.0, "contrast": 0.0, "n": 0, "used": False, "candidates": []}
    if len(sl) < 2:
        return none
    order = np.argsort([-flux[int(i)] for i in sl["ID"]])[:n_bright]
    img = np.nan_to_num(np.asarray(image, float))
    n_y, n_x = img.shape
    sm = ndimage.gaussian_filter(np.clip(img, 0, None), (2, 4))
    coarse = ndimage.median_filter(sm[::8, ::8], size=15)
    sm -= np.repeat(np.repeat(coarse, 8, 0), 8, 1)[:n_y, :n_x]
    tmpl = np.zeros_like(img)
    sca = int(source_list.meta["sca"])
    offs = np.arange(-12, 13)
    for j in order:
        r = sl[j]
        dxs, dys, _ = model.trace(sca, r["x0"], r["y0"])
        if dxs.size < 2:
            continue
        rows = np.arange(int(np.ceil(r["y0"] + dys.min())), int(np.floor(r["y0"] + dys.max())) + 1)
        xc = np.interp(rows, r["y0"] + dys, r["x0"] + dxs)
        cols = np.rint(xc).astype(int)[:, None] + offs[None, :]
        v = np.sqrt(flux[int(r["ID"])]) * np.exp(-0.5 * ((cols - xc[:, None]) / 4.0) ** 2)
        ok = (rows[:, None] >= 0) & (rows[:, None] < n_y) & (cols >= 0) & (cols < n_x)
        np.add.at(tmpl, (np.broadcast_to(rows[:, None], cols.shape)[ok], cols[ok]), v[ok])
    sx, sy = int(search[0]), int(search[1])
    shape = (n_y + 2 * sy + 1, n_x + 2 * sx + 1)                     # zero padding: no wrap-around
    cc = np.fft.irfft2(np.fft.rfft2(sm, shape) * np.conj(np.fft.rfft2(tmpl, shape)), shape)
    # cc[T] = sum_p data(p) tmpl(p - T): the data are the model moved by T
    win = cc[np.ix_(np.arange(-sy, sy + 1) % shape[0], np.arange(-sx, sx + 1) % shape[1])]
    i, j = np.unravel_index(int(np.argmax(win)), win.shape)
    other = win.copy()
    other[:, max(j - min_sep, 0):j + min_sep + 1] = -np.inf
    con = float(win[i, j] / max(float(np.max(other)), 1e-30))
    cands, rest = [], win.copy()            # the strongest distinct peaks, for validation by the per-star fits
    while len(cands) < n_candidates and np.isfinite(rest).any():
        a, b = np.unravel_index(int(np.argmax(rest)), rest.shape)
        cands.append((float(b - sx), float(a - sy)))
        rest[max(a - 100, 0):a + 101, max(b - min_sep, 0):b + min_sep + 1] = -np.inf
    if not con >= min_contrast:
        return {**none, "contrast": con, "n": len(order), "candidates": cands}
    return {"dx": float(j - sx), "dy": float(i - sy), "contrast": con, "n": len(order), "used": True, "candidates": cands}


def measure_source(image, sca, x0, y0, trace_model, sensitivity, wave_fit=(1.1, 1.8), search=250.0, search_x: int = 15,
                   start=(0.0, 0.0)):
    """Return ``(dx, dy, n_rows)`` for one calibrator (model offsets are ignored here).

    ``start`` = (tx, ty): a translation of the model trace to start from (:func:`coarse_alignment`).
    ``dx``: the peak of the frame's median along the (translated) path within ``+-search_x`` px, then
    Gaussian centres of every fourth row; returned as the offset from the model path at the same rows.
    ``dy``: the relabelling shift that best matches the along-trace counts with the sensitivity curve,
    searched within ``ty +- search``.
    """

    from scipy.optimize import curve_fit

    tx, ty = (float(v) for v in start)
    model = copy.copy(trace_model)
    model.offsets = type(trace_model.offsets)()
    model.wave_range = (0.75, 2.2)  # wide, so shifted models are not clamped at the band edges
    dxs, dys, wavs = model.trace(sca, x0, y0)
    npix = image.shape[0]
    inside = (dys - ty >= dys[0]) & (dys - ty <= dys[-1])
    xp = x0 + np.interp(dys - ty, dys, dxs) + tx          # translated path at each row
    wav_t = np.interp(dys - ty, dys, wavs)
    yt = y0 + dys
    ok = inside & (yt >= 4) & (yt <= npix - 5) & (xp >= 12 + search_x) & (xp <= npix - 13 - search_x)
    sel = ok & (wav_t >= wave_fit[0]) & (wav_t <= wave_fit[1])
    if sel.sum() < 20:
        return np.nan, np.nan, 0
    offs = np.arange(-search_x, search_x + 1)
    stack = np.nanmedian(np.asarray(image, float)[np.rint(yt[sel]).astype(int)[:, None],
                                                  np.rint(xp[sel]).astype(int)[:, None] + offs[None, :]], axis=0)
    coarse = float(offs[int(np.nanargmax(stack))]) if np.isfinite(stack).any() else 0.0
    centers = []
    for xi, yi, xm in zip(xp[sel][::4] + coarse, yt[sel][::4], (x0 + dxs)[sel][::4]):
        xx = np.arange(int(round(xi)) - 6, int(round(xi)) + 7)
        v = np.asarray(image[int(round(yi)), xx], dtype=float)
        if not np.all(np.isfinite(v)):
            continue
        try:
            p, _ = curve_fit(_gauss, xx - xi, v, p0=[np.nanmax(v), 0.0, 1.0, np.nanmedian(v), 0.0], maxfev=400)
        except Exception:  # noqa: BLE001
            continue
        if p[0] > 0 and 0.4 < abs(p[2]) < 3 and abs(p[1]) < 4:
            centers.append(xi + p[1] - xm)                 # offset from the model path at this row
    if len(centers) < 20:
        return np.nan, np.nan, len(centers)
    dx = float(np.median(centers))

    okp = (yt >= 4) & (yt <= npix - 5) & (x0 + dxs + dx >= 4) & (x0 + dxs + dx <= npix - 5)
    rows = np.rint(yt[okp]).astype(int)
    cols = np.rint(x0 + dxs[okp] + dx).astype(int)
    obs = np.array([np.nansum(image[r, c - 3:c + 4]) for r, c in zip(rows, cols)])
    lam, dyo = wavs[okp], dys[okp]
    dlam = np.abs(np.gradient(lam))

    def chi2(shift):
        lam_s = np.interp(dyo - shift, dys, wavs)
        m = sensitivity(sca, lam_s) * dlam
        design = np.vstack([m, m * (lam_s - 1.5)]).T
        coef, *_ = np.linalg.lstsq(design, obs, rcond=None)
        return float(np.nansum((obs - design @ coef) ** 2))

    grid = ty + np.arange(-search, search + 0.1, 2.0)
    best = grid[int(np.argmin([chi2(s) for s in grid]))]
    if abs(best - ty) >= search - 2.0:  # minimum at the edge of the search: no real match
        return dx, np.nan, len(centers)
    fine = np.arange(best - 3, best + 3.01, 0.25)
    return dx, float(fine[int(np.argmin([chi2(s) for s in fine]))]), len(centers)


def _measure_all(image, sca, cals, task, start, search, search_x, field=None) -> list[tuple]:
    """measure_source for every calibrator; ``field`` = solve_sca result: start each star at its prediction."""

    rows = []
    for row in cals:   # failed measurements are kept as NaN: "found stars, could not measure them" is a diagnosis
        st = start
        if field is not None:
            pdx, pdy = float(field_value(field["dx"], row["x0"], row["y0"])), float(field_value(field["dy"], row["x0"], row["y0"]))
            st = (pdx + field["slope"] * pdy, pdy)               # a translation whose dx at fixed row is pdx
        dx, dy, n = measure_source(image, sca, row["x0"], row["y0"], task["trace"], task["sens"], search=search,
                                   search_x=search_x, start=st)
        rows.append((sca, int(row["ID"]), row["x0"], row["y0"], dx, dy, n, start[0], start[1]))   # the frame's global start
    return rows


def well_measured(n_rows, fraction: float = 0.75) -> np.ndarray:
    """Calibrators whose trace was centroided along most of its length: at least ``fraction`` of the
    90th-percentile row count among them.  A star too faint for its trace to be seen gives a number anyway
    (whatever feature lies nearest), so the row count, not the direct-image S/N, decides."""

    n = np.asarray(n_rows, float)
    if not (n > 0).any():
        return np.zeros(n.size, dtype=bool)
    return n >= fraction * np.percentile(n[n > 0], 90)


def _frame_solution(rows, gate) -> dict:
    a = np.array([r[2:6] for r in rows], float)
    a[~well_measured([r[6] for r in rows])] = np.nan
    # one frame: a linear field (a quadratic from a few stars extrapolates badly into the second pass)
    sol = solve_sca(a[:, 0], a[:, 1], a[:, 2], a[:, 3], **gate, max_order=1) if len(a) >= gate["min_sources"] else {"status": "rejected"}
    sol["ok"] = sol["status"] in APPLIED_STATUSES + ("small",) and np.isfinite(sol.get("dx_rms", np.nan))
    return sol


def _calibrate_frame(task: dict) -> list[tuple]:
    """Per-star offsets in one frame.  With ``coarse_align``: each candidate global translation is tried on the
    brightest ``coarse_n_validate`` calibrators and the one whose offsets fit a smooth field best (the tracecal
    gate) is kept; then all calibrators are measured from it, and measured again starting each star at the
    fitted field model (``refine_search_x_pix``, ``refine_search_pix``), which recovers stars whose offset differs
    from the global one by more than the first search; the second pass is kept when it fits about as well
    along and better across the dispersion."""

    import warnings

    from astropy.io import fits

    config = task["config"]
    sl = Table.read(task["list"], format="ascii.ecsv")
    sca = int(sl.meta["sca"])
    # select_calibrators / coarse_alignment look up only the frame's own source-list IDs: the catalogue rows of this
    # list are enough (row loops over a 1e6-row deep catalogue cost minutes per frame); meta (xy_frame) is kept
    task = {**task, "catalog": task["catalog"][np.isin(np.asarray(task["catalog"]["ID"], np.int64), np.asarray(sl["ID"], np.int64))]}
    cals = select_calibrators(sl, task["catalog"], max_n=int(config.get("max_sources", 60)), min_snr=float(config.get("min_snr", 50.0)))
    if len(cals) == 0:
        return []
    image = fits.getdata(task["frame"], "SCI")
    search, search_x = float(config.get("search_pix", 250.0)), int(config.get("search_x_pix", 15))
    gate = {"max_rms_pix": float(config.get("max_rms_pix", 15.0)), "min_keep_fraction": float(config.get("min_keep_fraction", 0.4)),
            "min_sources": int(config.get("min_sources", 3)), "min_apply_pix": 0.0, "max_rms_dx_pix": float(config.get("max_rms_dx_pix", 3.0))}
    # a field model good enough to start the second pass from need not pass the gate
    lenient = {**gate, "max_rms_pix": 2 * gate["max_rms_pix"], "max_rms_dx_pix": 3 * gate["max_rms_dx_pix"]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if task.get("field") is not None:     # again from the SCA's field (the exposure locked on a wrong start)
            d = copy.copy(task["trace"])
            d.offsets = type(task["trace"].offsets)()
            dxs, dys, _ = d.trace(sca, 2044.0, 2044.0)
            fld = {**task["field"], "slope": float(np.median(np.gradient(dxs, dys)))}
            start = (float(field_value(fld["dx"], 2044.0, 2044.0)), float(field_value(fld["dy"], 2044.0, 2044.0)))
            return _measure_all(image, sca, cals, task, start, float(config.get("refine_search_pix", 60.0)),
                                int(config.get("refine_search_x_pix", 6)), field=fld)
        start = (0.0, 0.0)
        if not config.get("coarse_align", False):
            return _measure_all(image, sca, cals, task, start, search, search_x)
        # the offsets vary across an SCA by tens of px: the first pass after a global start searches wider
        search_x = int(config.get("coarse_search_x_pix", 30))
        al = coarse_alignment(image, sl, task["catalog"], task["trace"], task["sens"],
                              n_bright=int(config.get("coarse_n_bright", 10)),
                              search=tuple(config.get("coarse_search_pix", (400, 900))),
                              min_contrast=float(config.get("coarse_min_contrast", 1.5)))
        if al["used"]:
            start = (al["dx"], al["dy"])
        d = copy.copy(task["trace"])
        d.offsets = type(task["trace"].offsets)()
        dxs, dys, _ = d.trace(sca, 2044.0, 2044.0)
        slope = float(np.median(np.gradient(dxs, dys)))
        # other SCAs' solutions (dx at the centre, dy), offered when this SCA failed on its own
        extra = [(dxr + slope * dyr, dyr) for dxr, dyr in task.get("extra_starts", [])]
        sub = cals[: int(config.get("coarse_n_validate", 25))]
        best = None
        for cand in al["candidates"] + extra:
            sol = _frame_solution(_measure_all(image, sca, sub, task, cand, search, search_x), gate)
            # most calibrators on one smooth field wins (a wrong start leaves most of them unmeasured or clipped)
            if sol["ok"] and (best is None or (sol["n_used_dy"], -sol["dy_rms"]) > (best[1]["n_used_dy"], -best[1]["dy_rms"])):
                best = (cand, sol)
        if best is not None:
            start = best[0]
        rows = _measure_all(image, sca, cals, task, start, search, search_x)
        sol = _frame_solution(rows, gate)
        # re-centre on the measured offsets (a start off along the dispersion pushes stars past the dy search)
        m = np.array([r[4:6] for r in rows], float)
        if np.isfinite(m).all(axis=1).sum() >= 10:
            mdx, mdy = np.nanmedian(m[np.isfinite(m).all(axis=1)], axis=0)
            rows2 = _measure_all(image, sca, cals, task, (mdx + slope * mdy, mdy), search, search_x)
            sol2 = _frame_solution(rows2, gate)
            if sol2["ok"] and (not sol["ok"] or sol2["n_used_dy"] > sol["n_used_dy"]):
                rows, sol = rows2, sol2
        start_sol = sol if sol["ok"] else _frame_solution(rows, lenient)
        if start_sol["ok"]:
            start_sol["slope"] = slope
            refined = _measure_all(image, sca, cals, task, start, float(config.get("refine_search_pix", 60.0)),
                                   int(config.get("refine_search_x_pix", 6)), field=start_sol)
            sol2 = _frame_solution(refined, gate)
            if sol2["ok"] and (not sol["ok"] or (sol2["n_used_dy"] >= 0.8 * sol["n_used_dy"]
                                                 and sol2["dy_rms"] <= 1.5 * max(sol["dy_rms"], 2.0)
                                                 and sol2["dx_rms"] <= max(sol["dx_rms"], 1.0))):
                rows = refined
    return rows


def _design(x, y, order: int):
    u, v = np.asarray(x, float) / 4088.0, np.asarray(y, float) / 4088.0
    cols = [np.ones(u.size), u, v] + ([u * u, u * v, v * v] if order == 2 else [])
    return np.c_[tuple(cols)]


def _l1_fit(x, y, v, order: int = 1, n_iter: int = 30):
    """Least-absolute-deviation field model (IRLS), a start the outliers cannot drag."""

    A = _design(x, y, order)
    coef = np.zeros(A.shape[1])
    coef[0] = np.median(v)
    for _ in range(n_iter):
        w = 1.0 / np.maximum(np.abs(v - A @ coef), 0.5)
        coef = np.linalg.lstsq(A * w[:, None] ** 0.5, v * w ** 0.5, rcond=None)[0]
    return coef


def _clipped_fit(x, y, v, ok, order, nclip, start=None):
    """Clipped field model of ``order`` (0, 1, 2) from an L1 start, or from a least-squares fit to the stars
    ``start`` (e.g. those a lower order kept): ``(coef6, rms, keep)``."""

    if order == 0:
        coef = np.array([np.nanmedian(v[ok])] if ok.any() else [0.0])
    elif start is not None and start.sum() >= 3 * order + 3:
        coef = np.linalg.lstsq(_design(x[start], y[start], order), v[start], rcond=None)[0]
    else:
        coef = _l1_fit(x[ok], y[ok], v[ok], order)
    keep = ok.copy()
    for _ in range(nclip):
        res = v - _design(x, y, order)[:, :coef.size] @ coef if order else v - coef[0]
        mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        new = ok & (np.abs(res) < max(3 * mad, 1.0))
        if new.sum() < 3:
            break
        converged = np.array_equal(new, keep)
        keep = new
        coef = np.linalg.lstsq(_design(x[keep], y[keep], order), v[keep], rcond=None)[0] if order else np.array([np.median(v[keep])])
        if converged:
            break
    c6 = np.zeros(6)
    c6[:coef.size] = coef
    rms = float(np.nanstd((v - field_value(c6, x, y))[keep])) if keep.any() else np.nan
    return c6, rms, keep


def _fit_field(x, y, v, min_linear: int = 8, min_quadratic: int = 20, nclip: int = 6, quad_gain: float = 0.8):
    """Clipped field model (:func:`romanxyz.grism.trace.field_value`): quadratic in position when at least
    ``min_quadratic`` calibrators survive and it brings the residual rms below ``quad_gain`` x the linear one,
    else linear (``min_linear``), else a constant.  Returns ``(coef6, rms, n_used, order)``; the clipping starts
    from a robust (L1) fit, so a few wild measurements cannot pull the first solution off the good ones.
    """

    x, y, v = np.asarray(x, float), np.asarray(y, float), np.asarray(v, float)
    ok = np.isfinite(v)
    if not ok.any():
        return np.zeros(6), np.nan, 0, 0
    order = 1 if ok.sum() >= min_linear else 0
    coef, rms, keep = _clipped_fit(x, y, v, ok, order, nclip)
    if order == 1 and keep.sum() >= min_quadratic:
        c2, r2, k2 = _clipped_fit(x, y, v, ok, 2, nclip, start=keep)      # from the linear fit's stars: stable
        if k2.sum() >= min_quadratic and r2 < quad_gain * rms and k2.sum() >= 0.8 * keep.sum():
            coef, rms, keep, order = c2, r2, k2, 2
    return coef, rms, int(keep.sum()), order


def _robust_rms(v) -> float:
    """sqrt(median^2 + (1.4826 MAD)^2): typical size of ``v`` about zero, insensitive to wild values."""

    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return np.nan
    med = np.median(v)
    return float(np.hypot(med, 1.4826 * np.median(np.abs(v - med))))


def _pair_check(src: Table, correction) -> dict:
    """Exposure-to-exposure ``dy`` differences of stars measured more than once: robust rms raw and corrected
    (``correction``: the applied ``dy`` offset of each row)."""

    raw, cor = [], []
    by_id = {}
    for r, model in zip(src, correction):
        if np.isfinite(r["dy"]):
            by_id.setdefault(int(r["ID"]), []).append((float(r["dy"]), float(r["dy"] - model)))
    for vals in by_id.values():
        for a in vals[1:]:
            raw.append(a[0] - vals[0][0])
            cor.append(a[1] - vals[0][1])
    rr = lambda d: float(1.4826 * np.median(np.abs(np.asarray(d) - np.median(d)))) if d else np.nan  # noqa: E731
    return {"pair_n": len(raw), "pair_rms_raw": rr(raw), "pair_rms_corrected": rr(cor)}


def solve_sca(x, y, dx, dy, max_rms_pix: float = 15.0, min_keep_fraction: float = 0.4, min_sources: int = 3,
              min_apply_pix: float = 5.0, max_rms_dx_pix: float = 3.0, max_order: int = 2, min_apply_dx_pix: float = 2.0) -> dict:
    """One SCA's offsets from its calibrators, with the acceptance gate.

    ``rejected`` when fewer than ``min_sources`` (or ``min_keep_fraction`` of the
    measured) calibrators survive clipping, or their residual rms exceeds
    ``max_rms_pix`` (``max_rms_dx_pix`` across the dispersion).  ``max_order`` 1 never fits a quadratic.  ``small`` when the measured offsets are within
    ``min_apply_pix`` of zero (robust rms) along the dispersion and ``min_apply_dx_pix`` across it: the model is
    already good to the estimator's own bias (about -1.4 px on exact models), so a field would only add it.
    Neither field is applied (a small SCA's exposure constants still are, :func:`solve_sca_frames`); both get
    ``dy_sigma = dy_sigma_raw``.
    """

    x, y, dy = np.asarray(x, float), np.asarray(y, float), np.asarray(dy, float)
    nq = 20 if max_order >= 2 else 10 ** 9
    cdx, rdx, _, _ = _fit_field(x, y, np.asarray(dx, float), min_quadratic=nq)
    n_meas = int(np.isfinite(dy).sum())
    cdy, rdy, ndy, order = _fit_field(x, y, dy, min_quadratic=nq) if n_meas else (np.zeros(6), np.nan, 0, 0)
    raw = _robust_rms(dy)
    raw_dx = _robust_rms(dx)
    n_par = {0: 1, 1: 3, 2: 6}[order]
    if ndy < min_sources or not np.isfinite(rdy) or rdy > max_rms_pix or ndy < min_keep_fraction * n_meas \
            or not rdx <= max_rms_dx_pix:
        status, sigma = "rejected", raw
    elif raw < min_apply_pix and not raw_dx >= min_apply_dx_pix:
        status, sigma = "small", raw
    else:
        status, sigma = {0: "constant", 1: "linear", 2: "quadratic"}[order], float(rdy * np.sqrt(1.0 + n_par / ndy))
    return {"dx": tuple(cdx), "dx_rms": rdx, "dy": tuple(cdy), "dy_rms": rdy, "n_used_dy": ndy, "n_measured_dy": n_meas,
            "dy_sigma": sigma, "dy_sigma_raw": raw, "status": status}


def _source_table(per_source) -> Table:
    return Table(rows=per_source or None, names=["sca", "ID", "x0", "y0", "dx", "dy", "n_rows", "start_dx", "start_dy"],
                 dtype=[int, int, float, float, float, float, int, float, float])


def _shrunk_constants(r, inv, n_frames: int, use, tau_floor: float = 0.05, tau_prior: float | None = None):
    """Per-exposure constants of the residuals ``r``: clipped means shrunk toward 0 by ``n / (n + s^2/tau^2)``.

    ``s`` is the stars' scatter about their exposure's median; ``tau`` the spread of the exposures' means (from
    those with at least 5 stars, their own noise taken out, at least ``tau_floor``).  With fewer than three such
    exposures (an SCA seen twice) the spread cannot be measured and ``tau_prior`` (the expected exposure-to-exposure
    spread) is used, else ``tau_floor`` -- which would shrink well-measured constants of such an SCA almost to 0.
    Returns ``(const, n, s, tau)``."""

    fin = use & np.isfinite(r)
    med = np.zeros(n_frames)
    for j in np.unique(inv[fin]):
        med[j] = np.median(r[fin & (inv == j)])
    d = (r - med[inv])[fin]
    s = float(1.4826 * np.median(np.abs(d))) if d.size else np.nan
    if not np.isfinite(s) or s <= 0:
        return np.zeros(n_frames), np.zeros(n_frames, int), s, 0.0
    ok = fin & (np.abs(r - med[inv]) < max(4.0 * s, 1.0))
    n = np.bincount(inv[ok], minlength=n_frames)
    mean = np.divide(np.bincount(inv[ok], weights=r[ok], minlength=n_frames), n, out=np.zeros(n_frames), where=n > 0)
    rich = n >= 5
    tau = tau_floor if tau_prior is None else max(float(tau_prior), tau_floor)
    if rich.sum() >= 3:
        spread = 1.4826 * np.median(np.abs(mean[rich] - np.median(mean[rich])))
        tau = float(np.sqrt(max(spread ** 2 - np.median(s ** 2 / n[rich]), tau_floor ** 2)))
    return n / (n + (s / tau) ** 2) * mean, n, s, tau


def solve_sca_frames(x, y, dx, dy, frames, gate: dict, max_dx_pix: float = 2.0, max_dy_pix: float = 6.0,
                     min_agree: float = 0.5, n_iter: int = 4, dy_bias: float = -1.4,
                     tau_prior: tuple = (0.4, 1.0)) -> tuple[dict, dict]:
    """One SCA's field (:func:`solve_sca`) together with one ``(dx, dy)`` constant per exposure ``frames``.

    An exposure is ``failed`` when its median offset from the field exceeds ``max_dx_pix`` / ``max_dy_pix`` or
    fewer than ``min_agree`` of its stars lie within 1.5x those of the field: left out of the field fit, no
    constant.  Returns ``(sol, frame_sol)``: ``sol`` as :func:`solve_sca` plus ``dx_tau``/``dy_tau`` (spread of the
    constants); ``frame_sol[frame] = (dx, dy, n_used, status)``, status ``ok``, ``failed`` or ``none`` (no
    measurement, or the SCA was rejected).  ``tau_prior``: the (dx, dy) exposure-to-exposure spread assumed when
    the SCA has too few exposures to measure it (:func:`_shrunk_constants`).

    On an SCA whose field is ``small`` (a good base model) the field is not applied, so the constants are not
    relative to it: each is the field's mean over the exposure's stars (its constant term included; ``dy`` minus
    the estimator bias ``dy_bias``) plus the exposure's shrunk deviation -- the raw star offsets of that exposure.
    Exposures of a small SCA without a constant of their own (``failed`` / ``none``) get the field's mean over all
    the SCA's stars."""

    x, y, dx, dy = (np.asarray(a, float) for a in (x, y, dx, dy))
    keys, inv = np.unique(np.asarray(frames, str), return_inverse=True)
    nf = len(keys)
    sol = solve_sca(x, y, dx, dy, **gate)
    cx, cy, n = np.zeros(nf), np.zeros(nf), np.zeros(nf, int)
    failed = np.zeros(nf, bool)
    tau = (0.0, 0.0)
    fitted = APPLIED_STATUSES + ("small",)       # small: field not applied (good base model), constants still are
    if sol["status"] in fitted:
        for _ in range(n_iter):
            rx, ry = dx - field_value(sol["dx"], x, y), dy - field_value(sol["dy"], x, y)
            both = np.isfinite(rx) & np.isfinite(ry)
            for j in range(nf):
                k = both & (inv == j)
                if k.any():
                    agree = np.mean((np.abs(rx[k]) < 1.5 * max_dx_pix) & (np.abs(ry[k]) < 1.5 * max_dy_pix))
                    failed[j] = abs(np.median(rx[k])) > max_dx_pix or abs(np.median(ry[k])) > max_dy_pix or agree < min_agree
            use = ~failed[inv]
            cx, _, _, tx = _shrunk_constants(rx, inv, nf, use, tau_prior=tau_prior[0])
            cy, n, _, ty = _shrunk_constants(ry, inv, nf, use, tau_prior=tau_prior[1])
            cx[failed], cy[failed], n[failed] = 0.0, 0.0, 0
            tau = (tx, ty)
            sol = solve_sca(x, y, np.where(use, dx - cx[inv], np.nan), np.where(use, dy - cy[inv], np.nan), **gate)
            if sol["status"] not in fitted:
                break
    applied = sol["status"] in fitted
    has = np.bincount(inv[np.isfinite(dy)], minlength=nf) > 0
    base = np.zeros((nf, 2))
    if sol["status"] == "small":                  # the field is not applied: the constants carry its mean offset
        fx, fy = field_value(sol["dx"], x, y), field_value(sol["dy"], x, y) - dy_bias
        ok = np.isfinite(dx) & np.isfinite(dy) & ~failed[inv]
        common = (float(np.mean(fx[ok])), float(np.mean(fy[ok]))) if ok.any() else (float(sol["dx"][0]), float(sol["dy"][0] - dy_bias))
        for j in range(nf):
            k = ok & (inv == j)
            base[j] = (float(np.mean(fx[k])), float(np.mean(fy[k]))) if (k.any() and not failed[j]) else common
    frame_sol = {}
    for j, key in enumerate(keys):
        status = "none" if not (applied and has[j]) else ("failed" if failed[j] else "ok")
        c = (float(cx[j]), float(cy[j])) if status == "ok" else (0.0, 0.0)
        if applied:
            c = (c[0] + base[j, 0], c[1] + base[j, 1])
        frame_sol[str(key)] = (*c, int(n[j]) if status == "ok" else 0, status)
    sol["dx_tau"], sol["dy_tau"] = tau
    return sol, frame_sol


def exposure_of(frame: str) -> str:
    """The exposure a frame (``<exposure>_wfiNN_...``) belongs to."""

    return str(frame).split("_wfi")[0]


def rigid_fill(frame_sols: dict, eligible=None, min_scas: int = 3, scas_ok=None, n_iter: int = 5) -> dict:
    """Exposure-wide (rigid) constants for frames without one of their own.

    An unguided exposure's pointing error (up to ~20 px) is the same on every SCA to a few tenths of a pixel, so a frame
    with no calibrator of its own (status ``none`` / ``failed``) takes its exposure's offset measured on the other SCAs.
    The ``ok`` constants are split by a two-way median polish into an exposure term E(e) and an SCA term b(s) (median of
    b = 0; b absorbs what an SCA's constants carry of their own, e.g. the field mean on a ``small`` SCA), so SCAs seen in
    different subsets of the exposures compare; a filled frame gets b(s) + E(e), E(e) from at least ``min_scas`` other
    SCAs (an SCA without any ``ok`` frame keeps its existing value as b).  ``frame_sols``: {frame: (sca, dx, dy, n_used,
    status)} as :func:`solve_sca_frames` gives them; ``eligible``: exposures (or frames) to fill (None: all); ``scas_ok``:
    SCAs whose constants are used (applied / small fields; None: all).  Filled frames get status ``rigid`` and
    ``n_used`` = the number of SCAs behind E(e).  Returns a new dict."""

    rows = {f: tuple(v) for f, v in frame_sols.items()}
    ok = [(f, int(v[0]), exposure_of(f), float(v[1]), float(v[2])) for f, v in rows.items()
          if v[4] == "ok" and (scas_ok is None or int(v[0]) in scas_ok)]
    out = dict(rows)
    if not ok:
        return out
    scas = sorted({o[1] for o in ok})
    exps = sorted({o[2] for o in ok})
    si, ei = {s: k for k, s in enumerate(scas)}, {e: k for k, e in enumerate(exps)}
    S = np.array([si[o[1]] for o in ok])
    X = np.array([ei[o[2]] for o in ok])
    V = np.array([(o[3], o[4]) for o in ok], float)
    b, E = np.zeros((len(scas), 2)), np.zeros((len(exps), 2))
    for _ in range(int(n_iter)):
        r = V - b[S]
        for k in range(len(exps)):
            E[k] = np.median(r[X == k], axis=0)
        r = V - E[X]
        for k in range(len(scas)):
            b[k] = np.median(r[S == k], axis=0)
        shift = np.median(b, axis=0)
        b, E = b - shift, E + shift
    n_exp = np.bincount(X, minlength=len(exps))
    elig = None if eligible is None else {str(e) for e in eligible}
    for f, v in rows.items():
        if v[4] not in ("none", "failed") or (scas_ok is not None and int(v[0]) not in scas_ok):
            continue
        e = exposure_of(f)
        if (elig is not None and e not in elig and f not in elig) or e not in ei or n_exp[ei[e]] < int(min_scas):
            continue
        bs = b[si[int(v[0])]] if int(v[0]) in si else np.array([v[1], v[2]], float)
        c = bs + E[ei[e]]
        out[f] = (int(v[0]), float(c[0]), float(c[1]), int(n_exp[ei[e]]), "rigid")
    return out


def _solve_scas(src: Table, frames, gate: dict, config: dict) -> tuple[dict, dict]:
    """Per SCA: :func:`solve_sca_frames` on its well-measured calibrators; ``(sols, frame_sols)``."""

    out, per_frame = {}, {}
    frames = np.asarray(frames, str)
    for sca in sorted(set(int(s) for s in src["sca"])):
        k = np.asarray(src["sca"]) == sca
        sub = src[k]
        if len(sub) < gate["min_sources"]:
            continue
        good = well_measured(sub["n_rows"], float(config.get("min_rows_fraction", 0.75)))
        out[sca], fs = solve_sca_frames(sub["x0"], sub["y0"], np.where(good, sub["dx"], np.nan), np.where(good, sub["dy"], np.nan),
                                        frames[k], gate, max_dx_pix=float(config.get("frame_max_dx_pix", 2.0)),
                                        max_dy_pix=float(config.get("frame_max_dy_pix", 6.0)),
                                        dy_bias=float(config.get("dy_bias_pix", -1.4)),
                                        tau_prior=tuple(float(v) for v in config.get("frame_tau_prior_pix", (0.4, 1.0))))
        per_frame.update({f: (sca, *v) for f, v in fs.items()})
    return out, per_frame


def calibrate_traces(frames: dict[str, Path], source_lists: dict[str, Path], catalog: Table, trace_model, sensitivity,
                     output_path: str | Path, config: dict | None = None) -> Table:
    """Measure per-SCA trace offsets.  ``frames``/``source_lists`` are keyed by grism file."""


    from ..parallel import map_workers

    config = config or {}
    # every task gets its own pickled copy of the catalogue: keep only the columns tracecal reads (the deep catalogue has
    # ~140; 4 GB per worker otherwise).  Table column selection keeps the meta (xy_frame).
    keep = [c for c in ("ID", "RA", "DEC", "x", "y", "a", "b", "theta", "kron_flux", "snr", "flux_radius", "saturated",
                        "sat_npix") if c in catalog.colnames]
    catalog = catalog[keep]
    tasks = [{"frame": str(frame), "list": str(source_lists[key]), "catalog": catalog, "trace": trace_model,
              "sens": sensitivity, "config": config} for key, frame in frames.items()]
    n_workers = int(config.get("n_workers", 1))
    per_frame = dict(zip(frames, map_workers(_calibrate_frame, tasks, n_workers)))
    gate = {"max_rms_pix": float(config.get("max_rms_pix", 15.0)), "min_keep_fraction": float(config.get("min_keep_fraction", 0.4)),
            "min_sources": int(config.get("min_sources", 3)), "min_apply_pix": float(config.get("min_apply_pix", 5.0)),
            "max_rms_dx_pix": float(config.get("max_rms_dx_pix", 3.0)), "min_apply_dx_pix": float(config.get("min_apply_dx_pix", 2.0))}
    def solve():
        table = _source_table([row for rows in per_frame.values() for row in rows])
        names = [Path(str(key)).stem for key, rows in per_frame.items() for _ in rows]
        return (table, names, *_solve_scas(table, names, gate, config))

    src, frame_of, sols, frame_sols = solve()
    solved = [sol for sol in sols.values() if sol["status"] in APPLIED_STATUSES]
    failed = [key for key, rows in per_frame.items() if rows and sols.get(int(rows[0][0]), {}).get("status") == "rejected"]
    if config.get("coarse_align", False) and failed and len(solved) >= 3:
        # the offsets of SCAs that did solve are plausible starts for those that did not
        starts = [(float(field_value(sol["dx"], 2044.0, 2044.0)), float(field_value(sol["dy"], 2044.0, 2044.0))) for sol in solved]
        retry = [{**t, "extra_starts": starts} for key, t in zip(frames, tasks) if key in failed]
        for key, rows in zip(failed, map_workers(_calibrate_frame, retry, n_workers)):
            per_frame[key] = rows
        src, frame_of, sols, frame_sols = solve()
    # exposures that locked on a wrong start: measured again from their SCA's field
    redo = [(key, sols[frame_sols[Path(str(key)).stem][0]]) for key in frames
            if frame_sols.get(Path(str(key)).stem, (0, 0, 0, 0, ""))[4] == "failed"]
    if redo:
        retry = [{**t, "field": {"dx": sol["dx"], "dy": sol["dy"]}} for (key, sol), t in
                 zip(redo, [tasks[list(frames).index(key)] for key, _ in redo])]
        for (key, _), rows in zip(redo, map_workers(_calibrate_frame, retry, n_workers)):
            per_frame[key] = rows
        src, frame_of, sols, frame_sols = solve()
    rigid = str(config.get("rigid_frames", "unguided")).lower()
    if rigid in ("all", "unguided"):
        # frames without a constant of their own, in exposures whose other SCAs have one: the exposure's rigid offset
        # (unguided exposures: pointing errors up to ~20 px; "unguided" needs config["unguided_exposures"])
        eligible = None if rigid == "all" else [exposure_of(Path(str(f)).stem) for f in config.get("unguided_exposures", [])]
        fitted = {sca for sca, sol in sols.items() if sol["status"] in APPLIED_STATUSES + ("small",)}
        if eligible is None or eligible:
            frame_sols = rigid_fill(frame_sols, eligible, int(config.get("rigid_min_scas", 3)), fitted)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_src = src.copy()   # + the grism exposure of each measurement (roll / per-exposure checks)
    out_src["frame"] = frame_of
    out_src.write(output_path.with_name("trace_offsets_per_source.ecsv"), format="ascii.ecsv", overwrite=True)
    ftab = Table(rows=[(f, *v) for f, v in sorted(frame_sols.items())] or None, names=["frame", "sca", "dx", "dy", "n_used", "status"],
                 dtype=[str, int, float, float, int, str])
    ftab.meta["model"] = ("per-exposure constants (pixels) added to the SCA field; failed / none: no constant. On SCAs "
                          "with status small (field not applied) the constant is the whole offset of the exposure "
                          "(field mean over its stars, dy minus dy_bias_pix, + its deviation); failed / none there: the SCA mean; "
                          "rigid: no constant of its own, the exposure's offset on its other SCAs (n_used of them) added to "
                          "the SCA's median constant (tracecal.rigid_fill)")
    ftab.meta["dy_bias_pix"] = float(config.get("dy_bias_pix", -1.4))
    ftab.write(output_path.with_name("trace_offsets_frames.ecsv"), format="ascii.ecsv", overwrite=True)
    rows = []
    for sca, sol in sols.items():
        sub = src[src["sca"] == sca]
        nfr = [v[4] for v in frame_sols.values() if v[0] == sca]
        rows.append((sca, *sol["dx"][:3], sol["dx_rms"], *sol["dy"][:3], sol["dy_rms"], len(sub), sol["n_used_dy"], sol["n_measured_dy"],
                     sol["dy_sigma"], sol["dy_sigma_raw"], sol["status"], *sol["dx"][3:], *sol["dy"][3:], sol["dx_tau"], sol["dy_tau"],
                     nfr.count("ok"), nfr.count("failed")))
    names = ["sca", "dx_c0", "dx_cx", "dx_cy", "dx_rms", "dy_c0", "dy_cx", "dy_cy", "dy_rms", "n_sources", "n_used_dy",
             "n_measured_dy", "dy_sigma", "dy_sigma_raw", "status", "dx_cxx", "dx_cxy", "dx_cyy", "dy_cxx", "dy_cxy", "dy_cyy",
             "dx_frame_rms", "dy_frame_rms", "n_frames_ok", "n_frames_failed"]
    table = Table(rows=rows or None, names=names, dtype=[int] + [float] * 8 + [int, int, int, float, float, str] + [float] * 8 + [int, int])
    applied = {sca for sca, sol in sols.items() if sol["status"] in APPLIED_STATUSES}
    small = {sca for sca, sol in sols.items() if sol["status"] == "small"}
    const = {f: v[2] for f, v in frame_sols.items()}
    correction = [(float(field_value(sols[int(r["sca"])]["dy"], r["x0"], r["y0"])) if int(r["sca"]) in applied else 0.0)
                  + (const.get(f, 0.0) if int(r["sca"]) in applied | small else 0.0) for r, f in zip(src, frame_of)]
    table.meta["backend"] = getattr(trace_model, "name", "")
    table.meta["model"] = "offset = c0 + cx u + cy v + cxx u^2 + cxy u v + cyy v^2, u, v = x, y / 4088 (pixels)"
    table.meta["gate"] = gate
    table.meta.update(_pair_check(src, correction))
    table.meta["n_calibrators"] = len(src)
    if len(src):
        starts = sorted({(int(r["sca"]), float(r["start_dx"]), float(r["start_dy"])) for r in src})
        table.meta["coarse_alignment"] = [f"SCA{s}: ({x:+.0f}, {y:+.0f}) px" for s, x, y in starts if (x or y)]
    table.meta["n_measured_dx"] = int(np.isfinite(np.asarray(src["dx"], float)).sum()) if len(src) else 0
    table.meta["n_measured_dy"] = int(np.isfinite(np.asarray(src["dy"], float)).sum()) if len(src) else 0
    table.write(output_path, format="ascii.ecsv", overwrite=True)
    return table

"""Do a source's exposures agree on its emission lines?  (Checked before trusting the coadd.)

A coadd averages exposures after each has been put on its own wavelength
solution.  If those solutions disagree -- a trace zero point that varies across
the detector and is not corrected, so the two rolls of a source get different
errors -- one line lands twice, and a 130-140 A split looks like the [OIII]
4960/5008 doublet.  A neighbour's line that falls into one exposure only, or
sits off the target's trace, fakes a line the same way.

For every source with two or more exposures, on each exposure's own
continuum-filtered ``LINE2D`` (flux-calibrated, native sampling):

1. the line profile along wavelength is the sum of the central ``2 rows + 1``
   aperture rows, smoothed over 3 samples, in S/N units; the ``edge_A`` zone at
   either end of the exposure's usable range is ignored (band-edge artefacts);
2. the reference is the exposure with the strongest peak; with no peak above
   ``snr_min`` there is nothing to test (``none``);
3. in each other exposure the shift of that line is the lag (within
   ``max_lag_pix``) that best matches the reference profile in a
   ``window_pix`` window around it, by cross-correlation;
4. its S/N there is compared with what the reference flux predicts for this
   exposure's noise; below ``missing_ratio`` of that is ``missing``;
5. the line's centroid across the trace (all aperture rows) is measured in
   each exposure; more than ``max_xcen_pix`` from the centre is ``offtrace``;
6. otherwise ``|shift| > max_shift_pix`` is ``shift``, else ``ok``.

The order of precedence is ``missing``, ``offtrace``, ``shift``.  Sources
with one exposure are ``single``.  Shifts are in native pixels (rows along the
dispersion), positive when the line sits at a longer wavelength than in the
reference exposure.

With ``groups`` (the rolls of :func:`romanxyz.grism.extract2d.roll_groups`,
lists of exposure indices) steps 4 and 6 are judged per roll rather than per
exposure: a roll's S/N is the inverse-variance combination of its exposures'
(the reference exposure left out of its own roll), compared with what the
reference flux predicts for the combination; its shift is the S/N^2-weighted
mean of its exposures'.  One noisy exposure out of forty then no longer makes
a source ``missing``, while a line that one roll does not see still does.
Without ``groups`` every exposure is its own group (the per-exposure test).

Per-line roll rule (sources seen at two or more roll angles; the line search,
``line_search_quality.roll_line_rule``).  The test above judges a whole source
from its strongest feature in single exposures: one feature missing in one roll
flags all of the source's lines, and with more exposures fewer sources reach
``snr_min`` in one exposure.  Instead, for each candidate line, on the per-roll
coadds (``LINE2D-ROLL<r>``, ``WHT2D-ROLL<r>``):

1. the line flux ``F_r`` in each roll is the sum of the continuum-filtered 2-D
   spectrum over the central ``2 rows + 1`` rows and ``+-half_A`` (30 A) about
   the candidate's centre, with its error ``s_r`` from the weights; a roll
   covers the line when ``min_cover`` of those pixels have data
   (:func:`roll_line_fluxes`).  The fitted centre of a weak line can sit 20-30 A
   from the feature, and a +-20 A box then measures beside it;
2. the rolls must agree: ``chi2 = sum_r (F_r - F)^2 / (s_r^2 + (flux_floor F)^2)``
   about their inverse-variance mean ``F`` below its ``p`` point for
   ``n - 1`` degrees of freedom (:func:`roll_line_rule`; the floor allows for
   calibration differences between detectors);
3. a line covered by one roll cannot be tested: it passes, and ``roll_n_line``
   = 1 flags it;
4. with ``per_roll_contam`` the contamination test (``max_contam_frac``) is
   passed by the cleanest covering roll (the contamination fraction on that
   roll's ``SPEC2D``/``CONTAM2D``) instead of the all-roll coadd, which carries
   the neighbours of every roll; when no roll covers the line, by the cleanest
   roll with data in the box.

On injected lines in a 2' COSMOS patch (program 1091, PA_V3 100/110/120, 20
exposures) this kept 41/64/75 % of real lines at S/N 8/15/30 against 29/40/38 %
with the source-level test, and 0 of 360 compact features put into one roll's
exposures only (the source-level test: 1-13 %).  Those numbers were measured
with a +-20 A box and the all-roll contamination test when no roll covers the
line.
"""

from __future__ import annotations

import numpy as np

DEFAULTS = {"enabled": True, "rows": 3, "snr_min": 8.0, "window_pix": 15, "max_lag_pix": 30.0, "max_shift_pix": 5.0,
            "max_xcen_pix": 2.0, "missing_ratio": 0.3, "edge_A": 500.0}

#: The per-roll planes the per-line roll rule reads (kept for every source seen at two or more roll angles).
ROLL_PLANES = ("SPEC2D", "WHT2D", "LINE2D", "CONTAM2D")

#: The per-line roll rule (``line_search_quality.roll_line_rule``; module docstring).
LINE_RULE = {"enabled": True, "rows": 3, "half_A": 30.0, "min_cover": 0.8, "flux_floor": 0.1, "p": 0.999,
             "per_roll_contam": True}

#: Statuses for which the coadd's lines are not to be trusted.
BAD = ("missing", "offtrace", "shift")


def line_profile(hdul, rows: int = 3, edge_A: float = 500.0):
    """``(wave_A, flux, sigma, snr)`` along one exposure's trace; ``snr`` is NaN in the edge zones and where unusable."""

    w = np.asarray(hdul["WAVE"].data["wavelength"], float) * 1e4
    L = np.asarray(hdul["LINE2D"].data, float)             # (aperture rows, samples)
    wht = np.asarray(hdul["WHT2D"].data, float)
    c = L.shape[0] // 2
    sl = slice(max(c - rows, 0), c + rows + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        var = np.where(wht > 0, 1.0 / wht, np.nan)
        ok = np.all(np.isfinite(L[sl]) & np.isfinite(var[sl]), axis=0)
        f = np.where(ok, np.nansum(L[sl], axis=0), np.nan)
        s = np.where(ok, np.sqrt(np.nansum(var[sl], axis=0)), np.nan)
    if ok.sum() < 20:
        return w, f, s, np.full(w.shape, np.nan)
    lo, hi = w[ok].min() + edge_A, w[ok].max() - edge_A
    ok &= (w > lo) & (w < hi)
    k = np.ones(3)
    num = np.convolve(np.where(ok, f, 0.0), k, "same")
    den = np.sqrt(np.convolve(np.where(ok, s ** 2, 0.0), k, "same"))
    n = np.convolve(ok.astype(float), k, "same")
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where(ok & (n == 3) & (den > 0), num / den, np.nan)
    return w, f, s, snr


def _xcen(hdul, j: int, half: int = 2) -> float:
    """Centroid of the positive line light across the trace at sample ``j`` (pixels from the aperture centre)."""

    L = np.asarray(hdul["LINE2D"].data, float)
    prof = np.nansum(L[:, max(j - half, 0):j + half + 1], axis=1)
    p = np.clip(prof, 0, None)
    rows = np.arange(L.shape[0]) - L.shape[0] // 2
    return float(np.sum(p * rows) / np.sum(p)) if np.sum(p) > 0 else np.nan


def roll_consistency(fits_list, cfg: dict | None = None, groups=None):
    """Per-exposure ``[{line_shift_pix, line_snr, line_xcen_pix}]`` and a summary ``{status, max_shift_pix, ref, wave_A}``.

    ``groups``: exposure indices per roll (default: each exposure alone); ``missing`` and ``shift`` are judged per
    group (module docstring).  ``max_shift_pix`` is the largest |shift| of a group."""

    c = {**DEFAULTS, **(cfg or {})}
    n = len(fits_list)
    per = [{"line_shift_pix": np.nan, "line_snr": np.nan, "line_xcen_pix": np.nan} for _ in range(n)]
    summary = {"status": "single" if n < 2 else "none", "max_shift_pix": np.nan, "ref": -1, "wave_A": np.nan}
    if n < 2 or not c["enabled"]:
        return per, summary
    profs = [line_profile(h, int(c["rows"]), float(c["edge_A"])) for h in fits_list]
    peaks = [np.nanmax(p[3]) if np.isfinite(p[3]).any() else -np.inf for p in profs]
    ref = int(np.argmax(peaks))
    if peaks[ref] < c["snr_min"]:
        return per, summary
    w0, f0, s0, snr0 = profs[ref]
    j0 = int(np.nanargmax(snr0))
    lam0 = w0[j0]
    win = int(c["window_pix"])
    jj = np.arange(max(j0 - win, 0), min(j0 + win + 1, w0.size))
    tmpl = np.nan_to_num(np.clip(snr0[jj], 0, None))
    d0 = float(np.median(np.abs(np.diff(w0))))
    flux0 = float(snr0[j0] * s0[j0])                                     # the reference line flux (S/N units x sigma)
    summary.update(ref=ref, wave_A=float(lam0))
    per[ref].update(line_shift_pix=0.0, line_snr=float(snr0[j0]), line_xcen_pix=_xcen(fits_list[ref], j0))
    noise = np.full(n, np.nan)                                          # each exposure's noise at the line
    lags = np.arange(-float(c["max_lag_pix"]), float(c["max_lag_pix"]) + 0.01, 0.25)
    for k, (w, f, s, snr) in enumerate(profs):
        if k == ref:
            continue
        inside = np.isfinite(snr)
        if not inside.any() or not (w[inside].min() < lam0 < w[inside].max()):
            continue                                              # this exposure does not cover the line
        cc = [np.sum(tmpl * np.nan_to_num(np.clip(np.interp(w0[jj] + L * d0, w, snr, left=np.nan, right=np.nan), 0, None)))
              for L in lags]
        best = int(np.argmax(cc))
        shift = float(lags[best]) if cc[best] > 0 else np.nan
        lam_k = lam0 + (shift if np.isfinite(shift) else 0.0) * d0
        jk = int(np.argmin(np.abs(w - lam_k)))
        if not np.isfinite(snr[jk]):
            continue                                              # masked at the line: no test in this exposure
        per[k].update(line_shift_pix=shift, line_snr=float(snr[jk]), line_xcen_pix=_xcen(fits_list[k], jk))
        if np.isfinite(s[jk]) and s[jk] > 0:
            noise[k] = float(s[jk])
    status, group_shifts = "ok", [0.0]
    for members in (groups if groups is not None else [[k] for k in range(n)]):
        use = [k for k in members if k != ref and np.isfinite(per[k]["line_snr"])]
        if not use:
            continue
        tested = [k for k in use if np.isfinite(noise[k])]
        if tested:
            inv = 1.0 / noise[tested]
            snr_g = float(np.sum(np.array([per[k]["line_snr"] for k in tested]) * inv) / np.sqrt(np.sum(inv ** 2)))
            expected = flux0 * float(np.sqrt(np.sum(inv ** 2)))   # the same flux, this roll's combined noise
        else:
            snr_g = expected = np.nan
        sh = np.array([per[k]["line_shift_pix"] for k in use], float)
        wt = np.clip(np.array([per[k]["line_snr"] for k in use], float), 0, None) ** 2
        ok = np.isfinite(sh) & (wt > 0)
        shift = float(np.sum(sh[ok] * wt[ok]) / np.sum(wt[ok])) if ok.any() else (float(sh[np.isfinite(sh)][0])
                                                                                   if np.isfinite(sh).any() else np.nan)
        if np.isfinite(shift):
            group_shifts.append(abs(shift))
        if np.isfinite(expected) and expected >= c["snr_min"] and snr_g < c["missing_ratio"] * expected:
            status = "missing"
        elif status == "ok" and np.isfinite(shift) and abs(shift) > c["max_shift_pix"]:
            status = "shift"
    xc = [p["line_xcen_pix"] for p in per if np.isfinite(p["line_xcen_pix"]) and p["line_snr"] >= c["snr_min"]]
    if status != "missing" and any(abs(x) > c["max_xcen_pix"] for x in xc):
        status = "offtrace"
    summary.update(status=status, max_shift_pix=float(max(group_shifts)) if group_shifts else np.nan)
    return per, summary


def roll_line_fluxes(h, center_A: float, rows: int = 3, half_A: float = 30.0, min_cover: float = 0.8):
    """``[(flux, error, contam_frac)]`` of the line at ``center_A`` in each ``-ROLL<r>`` coadd of an open 2-D product
    (step 1 of the per-line roll rule); NaN flux and error for a roll that does not cover the line, and NaNs throughout
    for a roll with no data in the box.  ``contam_frac`` is
    :func:`romanxyz.grism.line_search.contamination_fraction` on the roll's ``SPEC2D`` and ``CONTAM2D`` summed over the
    same rows (columns without data left out)."""

    from .line_search import contamination_fraction

    out = []
    for r in range(int(h[0].header.get("N_ROLL", 0))):
        if f"LINE2D-ROLL{r}" not in h:
            continue
        L, W = (np.asarray(h[f"{p}-ROLL{r}"].data, float) for p in ("LINE2D", "WHT2D"))
        hdr = h[f"LINE2D-ROLL{r}"].header
        wave = (float(hdr["wave_1"]) + np.arange(L.shape[1]) * float(hdr["d_wave"])) * 1e4
        c = L.shape[0] // 2
        rs, near = slice(max(c - rows, 0), c + rows + 1), np.abs(wave - center_A) <= half_A
        Lw, Ww = L[rs][:, near], W[rs][:, near]
        good = (Ww > 0) & np.isfinite(Lw)
        if not good.any():
            out.append((np.nan, np.nan, np.nan))
            continue
        S, M = (np.asarray(h[f"{p}-ROLL{r}"].data, float)[rs] for p in ("SPEC2D", "CONTAM2D"))
        has = np.isfinite(S).any(axis=0)                     # columns with data (no-data columns are NaN, not 0)
        cf = contamination_fraction(wave, *(np.where(has, np.nansum(x, axis=0), np.nan) for x in (S, M)), center_A)
        if good.sum() < min_cover * Lw.size:
            out.append((np.nan, np.nan, cf))                 # covers part of the line: its contamination only
            continue
        out.append((float(np.sum(Lw[good])), float(np.sqrt(np.sum(1.0 / Ww[good]))), cf))
    return out


def roll_line_rule(fluxes, flux_floor: float = 0.1, p: float = 0.999):
    """``(consistent, n_rolls, chi2)`` of a line from :func:`roll_line_fluxes` (step 2): ``chi2`` about the
    inverse-variance mean of the covering rolls, with ``flux_floor`` x that mean added to each error in quadrature,
    below its ``p`` point for ``n_rolls - 1`` degrees of freedom.  Fewer than two covering rolls: consistent, NaN."""

    from scipy.stats import chi2

    f, e = np.array([x[0] for x in fluxes], float).reshape(-1), np.array([x[1] for x in fluxes], float).reshape(-1)
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0)
    n = int(ok.sum())
    if n < 2:
        return True, n, np.nan
    w = 1.0 / e[ok] ** 2
    mean = float(np.sum(w * f[ok]) / np.sum(w))
    c2 = float(np.sum((f[ok] - mean) ** 2 / (e[ok] ** 2 + (flux_floor * mean) ** 2)))
    return bool(c2 < chi2.ppf(p, n - 1)), n, c2


#: Columns :func:`add_roll_line_rule` adds to a line-candidates table.
ROLL_LINE_COLUMNS = ("n_roll", "roll_n_line", "roll_chi2", "roll_consistent", "roll_contam_frac")


def roll_line_flags(spec2d_path, cands, cfg: dict | None = None) -> list[dict]:
    """:data:`ROLL_LINE_COLUMNS` for each candidate (rows with ``center_A``) with one open of the 2-D product:
    ``n_roll`` the source's roll angles (header ``N_ROLL``), ``roll_n_line`` the rolls covering the line,
    ``roll_contam_frac`` the smallest contamination fraction of a covering roll."""

    from astropy.io import fits

    c = {**LINE_RULE, **(cfg or {})}
    out = []
    try:
        with fits.open(spec2d_path, memmap=True, lazy_load_hdus=True) as h:
            n_roll = int(h[0].header.get("N_ROLL", 0))
            for cand in cands:
                fl = roll_line_fluxes(h, float(cand["center_A"]), int(c["rows"]), float(c["half_A"]), float(c["min_cover"]))
                ok, n, c2 = roll_line_rule(fl, float(c["flux_floor"]), float(c["p"]))
                cf = ([x[2] for x in fl if np.isfinite(x[0]) and np.isfinite(x[2])]
                      or [x[2] for x in fl if np.isfinite(x[2])])           # no covering roll: the partly covering ones
                out.append({"n_roll": n_roll, "roll_n_line": n, "roll_chi2": c2, "roll_consistent": ok,
                            "roll_contam_frac": min(cf) if cf else np.nan})
    except Exception:  # noqa: BLE001 - unreadable product: nothing tested
        out = [{"n_roll": 0, "roll_n_line": 0, "roll_chi2": np.nan, "roll_consistent": True, "roll_contam_frac": np.nan}
               for _ in cands]
    return out


def _roll_line_task(task):
    return roll_line_flags(*task)


def add_roll_line_rule(cand_t, extract2d_dir, cfg: dict | None = None, n_workers: int = 1):
    """Add :data:`ROLL_LINE_COLUMNS` to a ``line_candidates`` table in place, one open per 2-D product (as
    :func:`romanxyz.grism.line_search.add_trace_alignment`)."""

    from pathlib import Path

    from ..parallel import map_workers

    by = {}
    for i, r in enumerate(cand_t):
        by.setdefault(str(r["file"]), []).append(i)
    tasks = [(str(Path(extract2d_dir) / f.replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")),
              [{"center_A": float(cand_t["center_A"][i])} for i in idx], cfg) for f, idx in by.items()]
    vals = {"n_roll": np.zeros(len(cand_t), int), "roll_n_line": np.zeros(len(cand_t), int), "roll_chi2": np.full(len(cand_t), np.nan),
            "roll_consistent": np.ones(len(cand_t), bool), "roll_contam_frac": np.full(len(cand_t), np.nan)}
    for idx, res in zip(by.values(), map_workers(_roll_line_task, tasks, n_workers)):
        for i, d in zip(idx, res):
            for k in ROLL_LINE_COLUMNS:
                vals[k][i] = d[k]
    for k in ROLL_LINE_COLUMNS:
        cand_t[k] = vals[k]
    return cand_t

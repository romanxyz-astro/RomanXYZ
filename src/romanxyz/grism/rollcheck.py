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
4. its S/N there is compared with what the line flux predicts for this
   exposure's noise; below ``missing_ratio`` of that is ``missing``.  The
   predicted flux is the inverse-variance mean of all the other exposures' fluxes
   at the line (``missing_reference: others``, the default): the
   strongest single exposure (``max``, the old rule) is the maximum of N noisy
   measurements, biased high by ~sqrt(2 ln N) sigma, so with tens of exposures
   at per-exposure S/N of a few nearly every real line was ``missing`` (EDF-N
   commissioning field, S/N >= 10 lines: 8 % at 2-10 exposures, 58 % at 20-40, 67 % at >= 40);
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
            "max_xcen_pix": 2.0, "missing_ratio": 0.3, "edge_A": 500.0, "missing_reference": "others",
            "reference": "coadd", "judge_snr": 4.0}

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
    """:func:`roll_consistency_coadd` (``reference: coadd``, the default) or :func:`roll_consistency_single`."""

    c = {**DEFAULTS, **(cfg or {})}
    if str(c["reference"]) == "coadd":
        return roll_consistency_coadd(fits_list, c, groups)
    return roll_consistency_single(fits_list, c, groups)


def _on_grid(prof, w0):
    """An exposure's (flux, variance) per sample interpolated onto the wavelength grid ``w0`` (NaN outside / unusable)."""

    w, f, s, snr = prof
    ok = np.isfinite(snr) & np.isfinite(f) & np.isfinite(s) & (s > 0)
    if ok.sum() < 5:
        return np.full(w0.shape, np.nan), np.full(w0.shape, np.nan)
    o = np.argsort(w[ok])
    fi = np.interp(w0, w[ok][o], f[ok][o], left=np.nan, right=np.nan)
    vi = np.interp(w0, w[ok][o], (s[ok] ** 2)[o], left=np.nan, right=np.nan)
    return fi, vi


def _combine(fv):
    """Inverse-variance mean flux and its variance per sample of a list of (flux, variance) on one grid; then the
    3-sample sums ``(num, den)`` as :func:`line_profile` (S/N = num / den)."""

    F = np.array([a for a, _ in fv])
    V = np.array([b for _, b in fv])
    w = np.where(np.isfinite(F) & np.isfinite(V) & (V > 0), 1.0 / np.where(V > 0, V, 1.0), 0.0)
    sw = w.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(sw > 0, np.nansum(np.nan_to_num(F) * w, 0) / sw, np.nan)
        v = np.where(sw > 0, 1.0 / sw, np.nan)
    ok = np.isfinite(f)
    k = np.ones(3)
    num = np.convolve(np.where(ok, f, 0.0), k, "same")
    den = np.sqrt(np.convolve(np.where(ok, v, 0.0), k, "same"))
    n = np.convolve(ok.astype(float), k, "same")
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where(ok & (n == 3) & (den > 0), num / den, np.nan)
    return num, den, snr


def roll_consistency_coadd(fits_list, cfg: dict | None = None, groups=None):
    """The roll check against the coadd (the default).  The line is the strongest peak of the
    inverse-variance coadd of all exposures (not of one exposure: with tens of exposures at per-exposure S/N of a few,
    the strongest single-exposure peak is mostly a noise / cosmic-ray residual, and the old test then called nearly every
    deep line ``missing``, ``shift`` or ``offtrace``: 296 of 303 sources in the deep EDF-N commissioning region).  Each group (roll) is
    combined the same way and judged as a whole: its shift is the lag that best matches the coadd profile; ``missing``
    when its S/N at the line is below ``missing_ratio`` of what the other groups' mean flux predicts for its noise;
    ``shift`` / ``offtrace`` only when the group sees the line at S/N >= ``judge_snr`` (offtrace: its cross-trace
    centroid more than ``max_xcen_pix`` off).  Per-exposure columns as before (each against the coadd profile)."""

    c = {**DEFAULTS, **(cfg or {})}
    n = len(fits_list)
    per = [{"line_shift_pix": np.nan, "line_snr": np.nan, "line_xcen_pix": np.nan} for _ in range(n)]
    summary = {"status": "single" if n < 2 else "none", "max_shift_pix": np.nan, "ref": -1, "wave_A": np.nan}
    if n < 2 or not c["enabled"]:
        return per, summary
    profs = [line_profile(h, int(c["rows"]), float(c["edge_A"])) for h in fits_list]
    base = int(np.argmax([np.isfinite(p[3]).sum() for p in profs]))
    w0 = profs[base][0]
    fv = [_on_grid(p, w0) for p in profs]
    num, den, snr_c = _combine(fv)
    if not np.isfinite(snr_c).any() or np.nanmax(snr_c) < c["snr_min"]:
        return per, summary
    j0 = int(np.nanargmax(snr_c))
    d0 = float(np.median(np.abs(np.diff(w0))))
    win = int(c["window_pix"])
    jj = np.arange(max(j0 - win, 0), min(j0 + win + 1, w0.size))
    tmpl = np.nan_to_num(np.clip(snr_c[jj], 0, None))
    lags = np.arange(-float(c["max_lag_pix"]), float(c["max_lag_pix"]) + 0.01, 0.25)
    summary.update(ref=base, wave_A=float(w0[j0]))

    def lag_of(snr):
        cc = [np.sum(tmpl * np.nan_to_num(np.clip(np.interp(jj + L, np.arange(w0.size), snr, left=np.nan, right=np.nan), 0, None)))
              for L in lags]
        b = int(np.argmax(cc))
        return float(lags[b]) if cc[b] > 0 else np.nan

    def xcen(members, jk):
        prof, wsum = None, 0.0
        for k in members:
            h = fits_list[k]
            wk = np.asarray(h["WAVE"].data["wavelength"], float) * 1e4
            j = int(np.argmin(np.abs(wk - w0[jk])))
            L = np.asarray(h["LINE2D"].data, float)
            pr = np.nansum(L[:, max(j - 2, 0):j + 3], axis=1)
            prof = pr if prof is None else prof + pr
        if prof is None:
            return np.nan
        p = np.clip(prof, 0, None)
        rows = np.arange(p.size) - p.size // 2
        return float(np.sum(p * rows) / np.sum(p)) if np.sum(p) > 0 else np.nan

    for k in range(n):                                   # per-exposure diagnostics against the coadd profile
        _, _, sk = _combine([fv[k]])
        if not np.isfinite(sk[jj]).any():
            continue
        lag = lag_of(sk)
        jk = int(np.clip(round(j0 + (lag if np.isfinite(lag) else 0.0)), 0, w0.size - 1))
        if np.isfinite(sk[jk]):
            per[k].update(line_shift_pix=lag, line_snr=float(sk[jk]), line_xcen_pix=xcen([k], jk))
    status, group_shifts = "ok", [0.0]
    groups = groups if groups is not None else [[k] for k in range(n)]
    for members in groups:
        members = [k for k in members if 0 <= k < n]
        if not members:
            continue
        _, den_g, snr_g = _combine([fv[k] for k in members])
        if not np.isfinite(snr_g[jj]).any():
            continue                                     # this roll does not cover the line
        lag = lag_of(snr_g)
        jk = int(np.clip(round(j0 + (lag if np.isfinite(lag) else 0.0)), 0, w0.size - 1))
        if not np.isfinite(snr_g[jk]):
            continue
        others = [k for k in range(n) if k not in members]
        num_o = _combine([fv[k] for k in others])[0] if others else num
        expected = float(num_o[j0] / den_g[jk]) if den_g[jk] > 0 else np.nan
        sg = float(snr_g[jk])
        if np.isfinite(expected) and expected >= c["snr_min"] and sg < c["missing_ratio"] * expected:
            status = "missing"
            continue
        if sg < float(c["judge_snr"]):
            continue
        if np.isfinite(lag):
            group_shifts.append(abs(lag))
            if status == "ok" and abs(lag) > c["max_shift_pix"]:
                status = "shift"
        if status == "ok" and sg >= c["snr_min"]:
            xc = xcen(members, jk)
            if np.isfinite(xc) and abs(xc) > c["max_xcen_pix"]:
                status = "offtrace"
    summary.update(status=status, max_shift_pix=float(max(group_shifts)) if group_shifts else np.nan)
    return per, summary


def roll_consistency_single(fits_list, cfg: dict | None = None, groups=None):
    """The older check: the reference is the single exposure with the strongest peak.  Per-exposure ``[{line_shift_pix, line_snr, line_xcen_pix}]`` and a summary ``{status, max_shift_pix, ref, wave_A}``.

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
    flux = np.array([per[k]["line_snr"] * noise[k] if np.isfinite(noise[k]) else np.nan for k in range(n)], float)
    flux[ref], noise[ref] = flux0, float(s0[j0]) if np.isfinite(s0[j0]) and s0[j0] > 0 else np.nan
    status, group_shifts = "ok", [0.0]
    for members in (groups if groups is not None else [[k] for k in range(n)]):
        use = [k for k in members if k != ref and np.isfinite(per[k]["line_snr"])]
        if not use:
            continue
        tested = [k for k in use if np.isfinite(noise[k])]
        if tested:
            inv = 1.0 / noise[tested]
            snr_g = float(np.sum(np.array([per[k]["line_snr"] for k in tested]) * inv) / np.sqrt(np.sum(inv ** 2)))
            ref_flux = flux0
            if str(c["missing_reference"]) == "others":     # the other exposures' mean line flux (not the max)
                oth = [k for k in range(n) if k not in members and np.isfinite(flux[k]) and np.isfinite(noise[k])]
                if oth:
                    wo = 1.0 / noise[oth] ** 2
                    ref_flux = float(np.sum(flux[oth] * wo) / np.sum(wo))
            expected = ref_flux * float(np.sqrt(np.sum(inv ** 2)))   # that flux, this roll's combined noise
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
#: ``n_roll`` of a candidate whose 2-D product could not be read (no per-line test; source-level roll check kept).
UNREAD = -1


def roll_line_flags(spec2d_path, cands, cfg: dict | None = None) -> list[dict]:
    """:data:`ROLL_LINE_COLUMNS` for each candidate (rows with ``center_A``) with one open of the 2-D product:
    ``n_roll`` the source's roll angles (header ``N_ROLL``), ``roll_n_line`` the rolls covering the line,
    ``roll_contam_frac`` the smallest contamination fraction of a covering roll.  The product is opened with
    :func:`romanxyz.grism.spec2d.open_2d` (per-source FITS or the run's Zarr store); an unreadable one gets
    ``n_roll`` = -1 (:data:`UNREAD`): nothing tested, and the line search keeps the source-level roll check."""

    from .spec2d import open_2d

    c = {**LINE_RULE, **(cfg or {})}
    out = []
    try:
        with open_2d(spec2d_path) as h:
            n_roll = int(h[0].header.get("N_ROLL", 0))
            for cand in cands:
                fl = roll_line_fluxes(h, float(cand["center_A"]), int(c["rows"]), float(c["half_A"]), float(c["min_cover"]))
                ok, n, c2 = roll_line_rule(fl, float(c["flux_floor"]), float(c["p"]))
                cf = ([x[2] for x in fl if np.isfinite(x[0]) and np.isfinite(x[2])]
                      or [x[2] for x in fl if np.isfinite(x[2])])           # no covering roll: the partly covering ones
                out.append({"n_roll": n_roll, "roll_n_line": n, "roll_chi2": c2, "roll_consistent": ok,
                            "roll_contam_frac": min(cf) if cf else np.nan})
    except Exception:  # noqa: BLE001 - unreadable product: nothing tested (counted by add_roll_line_rule)
        out = [{"n_roll": UNREAD, "roll_n_line": 0, "roll_chi2": np.nan, "roll_consistent": True, "roll_contam_frac": np.nan}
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
    # unreadable 2-D products: say so (a reader problem would otherwise switch the rule off without a trace)
    unread = {f for f, idx in by.items() if idx and vals["n_roll"][idx[0]] == UNREAD}
    cand_t.meta["roll_line_unread"] = len(unread)
    if unread:
        import warnings

        warnings.warn(f"per-line roll rule: {len(unread)} of {len(by)} 2-D products unreadable (e.g. "
                      f"{sorted(unread)[0]}); their lines keep the source-level roll check", RuntimeWarning, stacklevel=2)
    return cand_t

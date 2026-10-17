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
"""

from __future__ import annotations

import numpy as np

DEFAULTS = {"enabled": True, "rows": 3, "snr_min": 8.0, "window_pix": 15, "max_lag_pix": 30.0, "max_shift_pix": 5.0,
            "max_xcen_pix": 2.0, "missing_ratio": 0.3, "edge_A": 500.0}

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


def roll_consistency(fits_list, cfg: dict | None = None):
    """Per-exposure ``[{line_shift_pix, line_snr, line_xcen_pix}]`` and a summary ``{status, max_shift_pix, ref, wave_A}``."""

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
    summary.update(ref=ref, wave_A=float(lam0))
    per[ref].update(line_shift_pix=0.0, line_snr=float(snr0[j0]), line_xcen_pix=_xcen(fits_list[ref], j0))
    status = "ok"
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
        snr_k = float(snr[jk])
        expected = float(snr0[j0] * s0[j0] / s[jk]) if np.isfinite(s[jk]) and s[jk] > 0 else np.nan   # same flux, this noise
        per[k].update(line_shift_pix=shift, line_snr=snr_k, line_xcen_pix=_xcen(fits_list[k], jk))
        if np.isfinite(expected) and expected >= c["snr_min"] and snr_k < c["missing_ratio"] * expected:
            status = "missing"
        elif status == "ok" and np.isfinite(shift) and abs(shift) > c["max_shift_pix"]:
            status = "shift"
    xc = [p["line_xcen_pix"] for p in per if np.isfinite(p["line_xcen_pix"]) and p["line_snr"] >= c["snr_min"]]
    if status != "missing" and any(abs(x) > c["max_xcen_pix"] for x in xc):
        status = "offtrace"
    shifts = [abs(p["line_shift_pix"]) for p in per if np.isfinite(p["line_shift_pix"])]
    summary.update(status=status, max_shift_pix=float(max(shifts)) if shifts else np.nan)
    return per, summary

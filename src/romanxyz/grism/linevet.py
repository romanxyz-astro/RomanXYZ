"""Line-masked continuum filtering and per-line vetting at extraction time (next round, items 1 and 8).

**Line mask (item 1).**  The per-exposure running-median continuum (:func:`romanxyz.grism.extract2d.trace_continuum`)
follows a line whose per-pixel S/N in one exposure is ~1: the 2-sigma flag misses it and the 51-px median rides up
under it, so every line loses 10-30% of its flux (Halpha+[NII] x0.84, [OIII]5008 x0.87) and [OIII]4960, inside
Hbeta's window, takes ~40% of Hbeta.  The fix finds the lines first where they are significant -- in the stack of
all exposures of the source -- and in-paints them before every exposure's median:

1. :func:`stack_line_mask`: the decontaminated central rows of every exposure, resampled to one wavelength grid and
   averaged (inverse variance, 4-sigma clipped across exposures), filtered with the same two-pass median (twice,
   the second time with the first pass's lines in-painted), smoothed over a line width; runs of bins above
   ``stack_mask_snr`` (grown down to ``stack_mask_grow_snr``, padded by ``stack_mask_pad_A``) are masked;
2. every line detected at S/N >= ``stack_mask_partner_snr`` also masks the lines it implies as Halpha and as
   [OIII]5008 (Hbeta and [OIII]4960 when [OIII] is the strong line; [NII]/[SII] for Halpha), +-max(1.5 FWHM,
   ``stack_mask_min_hw_A``), and redshifts from ``mask_redshifts`` tables (catalogue / photo-z / an earlier
   release: ``ID, z``) mask every line of :data:`romanxyz.grism.line_search.LINES` at z;
3. the masked samples of each exposure are replaced (:func:`inpaint_runs`) by the straight line through the medians
   of the ``inpaint_side`` (25) unmasked samples either side before the median filter; the filter is otherwise
   unchanged.

A wrongly masked window only replaces continuum by its interpolation, so masks err on the generous side (but at
most ``stack_mask_max_frac`` of the band: predicted windows go first, then the weakest detections).

**Per-line checks (item 8).**  For each line of the stack (:func:`line_checks`), on the exposures' own filtered
``LINE2D`` and ``CONTAM2D``:

* *single detector*: the line flux per SCA group (inverse-variance mean of its exposures' box fluxes, noise from
  off-line boxes); ``single_sca`` when the other SCAs together see less than ``sca_ratio_min`` of the best SCA's
  flux and do not detect it themselves (S/N < ``sca_rest_max_snr``) -- or see less than ``sca_strong_ratio`` of it --
  at more than ``sca_nsig`` sigma below it, while they would have seen it at S/N >= ``sca_min_expected_snr`` (a
  zeroth-order residual or a hot spot of one detector: 248163, SCA12 only).  ``n/a`` with one SCA.
* *compact contamination blob*: in the exposures that carry the line (box S/N >= 2), a compact peak of the
  contamination model (half-maximum within ``blob_max_halfwidth_pix`` along the dispersion: a modelled zeroth
  order, never a first-order trace) at the line whose box flux is >= ``blob_frac`` of the exposure's line flux;
  ``contam_blob`` when that holds in at least half of them.

Both are flags, not cuts.  They are written per extracted line (``LINECHK`` table of the 2-D product) and matched to
the line candidates by the line search.
"""

from __future__ import annotations

import numpy as np

#: ``grism.continuum`` keys of the stack line mask (defaults).
MASK_DEFAULTS = {"stack_mask": True, "stack_mask_rows": 4, "stack_mask_snr": 3.5, "stack_mask_grow_snr": 1.5,
                 "stack_mask_width": 5, "stack_mask_pad_A": 15.0, "stack_mask_partner_snr": 5.0,
                 "stack_mask_min_hw_A": 35.0, "stack_mask_max_frac": 0.4, "inpaint_side": 25, "mask_redshifts": None}
#: ``grism.line_check`` keys (defaults).
CHECK_DEFAULTS = {"enabled": True, "rows": 3, "min_box_half": 2, "sca_ratio_min": 0.3, "sca_nsig": 3.0,
                  "sca_min_expected_snr": 3.0, "sca_rest_max_snr": 3.0, "sca_strong_ratio": 0.1, "blob_frac": 0.3, "blob_max_halfwidth_pix": 4, "blob_signal_snr": 2.0,
                  "match_A": 25.0, "fallback_min_snr": 5.0}
#: Rest lines a strong line implies under the Halpha / [OIII]5008 hypotheses (the partner mask, step 2).
PARTNERS = ("Halpha", "[NII]6585", "[SII]6718", "[SII]6733", "[OIII]5008", "[OIII]4960", "Hbeta", "Hgamma",
            "[OII]3728", "[NeIII]3870")
PARTNER_ANCHORS = ("Halpha", "[OIII]5008")
RESOLUTION_FWHM_A = 1e4 / 460.0


# --------------------------------------------------------------------------------------------- in-painting
def runs(mask) -> list[tuple[int, int]]:
    """``[(start, stop), ...]`` of the True runs of a 1-D boolean array."""

    m = np.asarray(mask, bool).astype(np.int8)
    edges = np.flatnonzero(np.diff(np.r_[0, m, 0]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def inpaint_runs(data, mask, nside: int = 25) -> np.ndarray:
    """``data`` (n, [m]) with the rows where ``mask`` (n,) is True replaced, column by column, by the straight line
    through the medians of the ``nside`` nearest unmasked rows either side of each run, each placed at the middle of
    its rows (masked neighbouring runs are skipped; a constant with one side only; untouched if everything is
    masked).  ``data`` must be finite (fill NaNs first).  ``nside`` sets the noise the in-painted continuum adds to a
    masked line: +35% / +14% / +6% on a +-100 A window for 5 / 25 / 50 (scratch/nr_extract/proto/noise_inpaint.py)."""

    a = np.array(data, dtype=float)
    flat = a.ndim == 1
    if flat:
        a = a[:, None]
    nside = max(int(nside), 1)
    free = np.flatnonzero(~np.asarray(mask, bool))
    for lo, hi in runs(mask):
        i = int(np.searchsorted(free, lo))
        il, ir = free[max(i - nside, 0):i], free[i:i + nside]
        if not il.size and not ir.size:
            continue
        if not il.size or not ir.size:              # one side only: a constant
            a[lo:hi] = np.median(a[il if il.size else ir], axis=0)[None, :]
            continue
        # the medians belong at the middle of their blocks: a straight continuum is reproduced exactly
        yl, yr = np.median(a[il], axis=0), np.median(a[ir], axis=0)
        xl, xr = float(np.median(il)), float(np.median(ir))
        t = ((np.arange(lo, hi) - xl) / (xr - xl))[:, None]
        a[lo:hi] = yl[None, :] + (yr - yl)[None, :] * t
    return a[:, 0] if flat else a


def intervals_mask(wave_A, intervals) -> np.ndarray:
    """Samples of ``wave_A`` inside any ``(lo_A, hi_A)`` interval."""

    w = np.asarray(wave_A, float)
    m = np.zeros(w.shape, bool)
    for lo, hi in intervals:
        m |= (w >= lo) & (w <= hi)
    return m


# --------------------------------------------------------------------------------------------- the stack
def exposure_columns(hdul, rows: int = 4, decontaminate: bool = True):
    """``(wave_A, flux, var)``: one flux-calibrated exposure (``extract_2d_spec`` + ``apply_sensitivity`` layout:
    planes (aperture, samples)) summed over the central ``2 rows + 1`` rows, decontaminated."""

    w = np.asarray(hdul["WAVE"].data["wavelength"], float) * 1e4
    S = np.asarray(hdul["SPEC2D"].data, float)
    if decontaminate and "CONTAM2D" in hdul:
        S = S - np.nan_to_num(np.asarray(hdul["CONTAM2D"].data, float))
    W = np.asarray(hdul["WHT2D"].data, float)
    c = S.shape[0] // 2
    sl = slice(max(c - rows, 0), c + rows + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        var = np.where(W[sl] > 0, 1.0 / W[sl], np.nan)
        ok = np.all(np.isfinite(S[sl]) & np.isfinite(var), axis=0)
        f = np.where(ok, np.sum(S[sl], axis=0), np.nan)
        v = np.where(ok, np.sum(var, axis=0), np.nan)
    return w, f, v


def stack_columns(columns, step_A: float | None = None, clip: float = 4.0):
    """``(grid_A, flux, var, n)``: inverse-variance mean of exposures' ``(wave_A, flux, var)`` on one grid (native
    step), ``clip``-sigma clipped across exposures about the weighted median."""

    cols = [(w, f, v) for w, f, v in columns if np.isfinite(f).sum() > 20]
    if not cols:
        return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, int)
    lo = min(np.nanmin(w[np.isfinite(f)]) for w, f, _ in cols)
    hi = max(np.nanmax(w[np.isfinite(f)]) for w, f, _ in cols)
    if step_A is None:
        step_A = float(np.median([np.median(np.abs(np.diff(w))) for w, _, _ in cols]))
    grid = np.arange(lo, hi + 0.5 * step_A, step_A)
    F = np.full((len(cols), grid.size), np.nan)
    V = np.full_like(F, np.nan)
    for i, (w, f, v) in enumerate(cols):
        o = np.argsort(w)
        w, f, v = w[o], f[o], v[o]
        good = np.isfinite(f) & np.isfinite(v) & (v > 0)
        if good.sum() < 2:
            continue
        inside = (grid >= w[good][0]) & (grid <= w[good][-1])
        # a grid bin between two samples, one of them bad, is bad too
        bad = np.interp(grid, w, (~good).astype(float)) > 0
        F[i] = np.where(inside & ~bad, np.interp(grid, w[good], f[good]), np.nan)
        V[i] = np.where(inside & ~bad, np.interp(grid, w[good], v[good]), np.nan)
    import warnings

    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        Wt = np.where(np.isfinite(F) & np.isfinite(V) & (V > 0), 1.0 / V, 0.0)
        for _ in range(2):
            med = np.nanmedian(np.where(Wt > 0, F, np.nan), axis=0)
            z = np.abs(F - med[None, :]) * np.sqrt(Wt)
            Wt = np.where(np.isfinite(z) & (z > clip), 0.0, Wt)
        Ws = Wt.sum(axis=0)
        flux = np.where(Ws > 0, np.nansum(np.nan_to_num(F) * Wt, axis=0) / Ws, np.nan)
        var = np.where(Ws > 0, 1.0 / Ws, np.nan)
    return grid, flux, var, (Wt > 0).sum(axis=0)


def _smoothed_snr(resid, var, width: int):
    k = np.ones(max(int(width), 1))
    ok = np.isfinite(resid) & np.isfinite(var)
    num = np.convolve(np.where(ok, resid, 0.0), k, "same")
    den = np.sqrt(np.convolve(np.where(ok, var, 0.0), k, "same"))
    n = np.convolve(ok.astype(float), k, "same")
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where((n >= 0.6 * k.size) & (den > 0), num / den, np.nan)
    f = snr[np.isfinite(snr)]
    if f.size > 20:             # propagated errors miss correlated noise / residuals: rescale to unit robust scatter
        s = 1.4826 * np.median(np.abs(f - np.median(f)))
        if s > 1.0:
            snr = snr / s
    return snr


def predicted_windows(z, lines=None, min_hw_A: float = 35.0, fwhm_A: float = RESOLUTION_FWHM_A, band=(9000.0, 20500.0)):
    """``[(lo_A, hi_A, name), ...]`` of rest ``lines`` (names in line_search.LINES; default all) at redshift ``z``."""

    from .line_search import LINES

    hw = max(float(min_hw_A), 1.5 * max(float(fwhm_A), RESOLUTION_FWHM_A))
    out = []
    for name in (lines or LINES):
        lam = LINES[name] * (1.0 + float(z))
        if band[0] < lam < band[1]:
            out.append((lam - hw, lam + hw, name))
    return out


def stack_line_mask(columns, cfg: dict | None = None, redshifts=()) -> dict:
    """The source's line mask from its exposures' ``(wave_A, flux, var)`` (:func:`exposure_columns`).

    Returns ``{"intervals": [(lo_A, hi_A)], "lines": [{center_A, snr, fwhm_A, kind}], "frac": masked fraction}``;
    ``kind`` is ``det`` (stack detection), ``partner`` (implied by a strong line) or ``z`` (``redshifts``)."""

    from .extract2d import trace_continuum
    from .line_search import process_spectrum

    c = {**MASK_DEFAULTS, **(cfg or {})}
    out = {"intervals": [], "lines": [], "frac": 0.0}
    grid, flux, var, nexp = stack_columns(columns)
    good = np.isfinite(flux) & np.isfinite(var) & (var > 0)
    if good.sum() < 50:
        return out
    step = float(np.median(np.diff(grid)))
    band = (float(grid[good][0]), float(grid[good][-1]))
    fcfg = {k: v for k, v in c.items() if k in ("l_box", "l_mask", "long_box", "short_box", "line_mask_sigma",
                                                 "line_mask_width", "line_mask_grow")}
    fcfg["line_mask_rows"] = 0
    f = np.where(good, flux, np.nan)
    mask = np.zeros(grid.size, bool)
    det = []
    for _ in range(2):          # the second pass in-paints the first pass's lines before the median
        cont = trace_continuum(f[:, None], fcfg, mask=mask)[:, 0]
        resid = np.where(good, f - cont, np.nan)
        snr = _smoothed_snr(resid, np.where(good, var, np.nan), int(c["stack_mask_width"]))
        seed = np.nan_to_num(snr, nan=0.0) >= float(c["stack_mask_snr"])
        grow = np.nan_to_num(snr, nan=0.0) >= float(c["stack_mask_grow_snr"])
        det, new = [], np.zeros(grid.size, bool)
        for lo, hi in runs(grow):
            if not seed[lo:hi].any():
                continue
            j = lo + int(np.nanargmax(snr[lo:hi]))
            pad = int(np.ceil(float(c["stack_mask_pad_A"]) / step))
            a, b = max(lo - pad, 0), min(hi + pad, grid.size)
            new[a:b] = True
            det.append({"center_A": float(grid[j]), "snr": float(snr[j]), "lo": float(grid[a]), "hi": float(grid[b - 1]),
                        "fwhm_A": float(max((hi - lo) * step, RESOLUTION_FWHM_A)), "kind": "det"})
        if not new.any() or np.array_equal(new, mask):
            mask = new
            break
        mask = new
    if not det and not len(redshifts):
        return out
    # strong lines -> their partners as Halpha / [OIII]5008; fitted widths from the line search's Gaussian fit
    resid_e = np.sqrt(np.where(good, var, np.nan))
    fitted = process_spectrum(grid[good], np.nan_to_num(resid[good]), resid_e[good],
                              min_snr=float(c["stack_mask_partner_snr"])) if det else []
    windows = []
    from .line_search import LINES

    for cen, fwhm, s, _ in fitted:
        for anchor in PARTNER_ANCHORS:
            z = cen / LINES[anchor] - 1.0
            for lo, hi, name in predicted_windows(z, PARTNERS, float(c["stack_mask_min_hw_A"]), fwhm, band):
                if name != anchor:
                    windows.append((lo, hi, "partner", float(s)))
    for z in redshifts:
        if np.isfinite(z) and z > 0:
            windows.extend((lo, hi, "z", np.inf) for lo, hi, _ in predicted_windows(z, None, float(c["stack_mask_min_hw_A"]),
                                                                                    band=band))
    total = band[1] - band[0]
    cap = float(c["stack_mask_max_frac"]) * total
    det.sort(key=lambda d: -d["snr"])
    keep_det, used = [], 0.0
    for d in det:                              # the strongest detections first, within the cap
        width = d["hi"] - d["lo"]
        if used + width > cap and keep_det:
            continue
        keep_det.append(d)
        used += width
    keep_win = []
    for lo, hi, kind, s in sorted(windows, key=lambda t: (t[2] != "z", -t[3])):   # catalogue z first, then strong lines
        if used + (hi - lo) > cap:
            continue
        keep_win.append((lo, hi, kind))
        used += hi - lo
    intervals = [(d["lo"], d["hi"]) for d in keep_det] + [(lo, hi) for lo, hi, _ in keep_win]
    out["intervals"] = _merge(intervals)
    out["lines"] = keep_det + [{"center_A": 0.5 * (lo + hi), "snr": np.nan, "lo": lo, "hi": hi, "fwhm_A": np.nan, "kind": k}
                               for lo, hi, k in keep_win]
    out["frac"] = float(sum(b - a for a, b in out["intervals"]) / total) if total > 0 else 0.0
    return out


def _merge(intervals):
    out = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((float(lo), float(hi)))
    return out


def load_redshift_tables(paths) -> dict:
    """``{ID: [z, ...]}`` from table(s) with ``ID`` and a redshift column (``z``, ``z_best``, ``z_phot``, ``z_spec``,
    ``zphot``; every one present is used); later files add to earlier ones."""

    from astropy.table import Table

    if not paths:
        return {}
    if isinstance(paths, (str, bytes)):
        paths = [paths]
    out: dict = {}
    for p in paths:
        t = Table.read(str(p))
        cols = [c for c in ("z", "z_best", "z_phot", "z_spec", "zphot", "z_ls") if c in t.colnames]
        ids = np.asarray(t["ID"], int)
        for col in cols:
            zz = np.asarray(t[col], float)
            for i, z in zip(ids, zz):
                if np.isfinite(z) and z > 0:
                    out.setdefault(int(i), []).append(float(z))
    return {k: sorted(set(round(z, 4) for z in v)) for k, v in out.items()}


# --------------------------------------------------------------------------------------------- per-line checks
def _box(L, var, j, half, rows):
    c = L.shape[0] // 2
    rs = slice(max(c - rows, 0), c + rows + 1)
    cs = slice(j - half, j + half + 1)
    blk, vb = L[rs, cs], var[rs, cs]
    ok = np.isfinite(blk) & np.isfinite(vb)
    if ok.mean() < 0.7:
        return np.nan, np.nan
    return float(np.sum(np.where(ok, blk, 0.0)) / ok.mean()), float(np.sqrt(np.sum(np.where(ok, vb, 0.0)) / ok.mean()))


def exposure_line_flux(wave_A, L, var, center_A, fwhm_A, rows: int = 3, min_half: int = 2):
    """``(flux, sigma)`` of a line in one exposure: ``LINE2D`` (rows, samples) summed over the central ``2 rows + 1``
    rows and +-max(min_half, 0.75 FWHM) samples; sigma = the larger of the propagated error and the robust scatter of
    the same box at off-line positions 8-30 samples away.  NaNs off the exposure / where the box is masked."""

    w = np.asarray(wave_A, float)
    if w.size < 40 or not (np.nanmin(w) <= center_A <= np.nanmax(w)):
        return np.nan, np.nan
    j = int(np.argmin(np.abs(w - center_A)))
    d = float(np.median(np.abs(np.diff(w))))
    half = max(int(min_half), int(round(0.75 * max(float(fwhm_A), RESOLUTION_FWHM_A) / d)))
    if j - half < 0 or j + half >= w.size:
        return np.nan, np.nan
    f, s = _box(L, var, j, half, rows)
    if not np.isfinite(f):
        return np.nan, np.nan
    off = [o for o in list(range(j - 30, j - 8 - half)) + list(range(j + 9 + half, j + 31))
           if half <= o < w.size - half]
    vals = [_box(L, var, o, half, rows)[0] for o in off[::max(1, half)]]
    vals = np.asarray([v for v in vals if np.isfinite(v)])
    if vals.size >= 5:
        emp = 1.4826 * np.median(np.abs(vals - np.median(vals)))
        s = max(s, emp)
    return f, s


def per_sca_presence(fluxes, scas, cfg: dict | None = None) -> dict:
    """Single-detector test of one line from per-exposure ``(flux, sigma)`` and each exposure's SCA (module doc)."""

    c = {**CHECK_DEFAULTS, **(cfg or {})}
    out = {"sca_n": 0, "sca_best": -1, "sca_snr_best": np.nan, "sca_snr_rest": np.nan, "sca_ratio_rest": np.nan,
           "sca_chi2nu": np.nan, "sca_check": "n/a", "single_sca": False}
    f = np.array([x[0] for x in fluxes], float)
    s = np.array([x[1] for x in fluxes], float)
    scas = np.asarray(scas, int)
    ok = np.isfinite(f) & np.isfinite(s) & (s > 0)
    if not ok.any():
        return out
    groups = {}
    for g in np.unique(scas[ok]):
        m = ok & (scas == g)
        w = 1.0 / s[m] ** 2
        groups[int(g)] = (float(np.sum(f[m] * w) / w.sum()), float(1.0 / np.sqrt(w.sum())))
    out["sca_n"] = len(groups)
    w = 1.0 / s[ok] ** 2
    F = float(np.sum(f[ok] * w) / w.sum())
    G = np.array(list(groups.values()))
    if len(groups) > 1:
        out["sca_chi2nu"] = float(np.sum(((G[:, 0] - F) / G[:, 1]) ** 2) / (len(groups) - 1))
    best = max(groups, key=lambda g: groups[g][0] / groups[g][1])
    fb, sb = groups[best]
    out.update(sca_best=best, sca_snr_best=fb / sb)
    if len(groups) < 2:
        return out
    m = ok & (scas != best)
    wr = 1.0 / s[m] ** 2
    fr, sr = float(np.sum(f[m] * wr) / wr.sum()), float(1.0 / np.sqrt(wr.sum()))
    out.update(sca_snr_rest=fr / sr, sca_ratio_rest=fr / fb if fb > 0 else np.nan)
    if fb <= 0 or fb / sr < float(c["sca_min_expected_snr"]):
        out["sca_check"] = "low_snr"           # the other detectors could not have seen it
        return out
    # the other detectors see < sca_ratio_min of it and do not detect it themselves (S/N < sca_rest_max_snr: real lines
    # scatter between exposures beyond their errors -- per-exposure wavelength offsets, contamination residuals), or see
    # < sca_strong_ratio of it whatever their S/N; and the difference is significant
    weak = fr < float(c["sca_ratio_min"]) * fb and fr / sr < float(c["sca_rest_max_snr"])
    single = (weak or fr < float(c["sca_strong_ratio"]) * fb) and (fb - fr) / np.hypot(sb, sr) > float(c["sca_nsig"])
    out.update(sca_check="single" if single else "ok", single_sca=bool(single))
    return out


def compact_blob(wave_A, C, center_A, fwhm_A, rows: int = 3, max_halfwidth: int = 4, min_half: int = 2):
    """Box flux of a compact peak of the contamination model ``C`` (rows, samples) at the line, else 0: a peak in
    the central-rows profile within the line box whose excess over the local baseline (median 8-30 samples away)
    falls below half within ``max_halfwidth`` samples on both sides (a zeroth-order image; first-order traces are
    smooth along the dispersion)."""

    w = np.asarray(wave_A, float)
    if C is None or w.size < 40 or not (np.nanmin(w) <= center_A <= np.nanmax(w)):
        return 0.0
    C = np.nan_to_num(np.asarray(C, float))
    j = int(np.argmin(np.abs(w - center_A)))
    d = float(np.median(np.abs(np.diff(w))))
    half = max(int(min_half), int(round(0.75 * max(float(fwhm_A), RESOLUTION_FWHM_A) / d)))
    cr = C.shape[0] // 2
    prof = C[max(cr - rows, 0):cr + rows + 1].sum(axis=0)
    side = np.r_[max(j - 30, 0):max(j - 8, 0), min(j + 9, w.size):min(j + 31, w.size)]
    if side.size < 5 or j - half < 0 or j + half >= w.size:
        return 0.0
    base = float(np.median(prof[side]))
    ex = prof - base
    k = j - half + int(np.argmax(ex[j - half:j + half + 1]))
    peak = ex[k]
    if peak <= 0:
        return 0.0
    lo, hi = max(k - max_halfwidth - 1, 0), min(k + max_halfwidth + 1, w.size - 1)
    if ex[lo:k].min(initial=np.inf) > 0.5 * peak or ex[k + 1:hi + 1].min(initial=np.inf) > 0.5 * peak:
        return 0.0
    return float(np.sum(ex[j - half:j + half + 1].clip(0, None)))


def line_checks(exposures, lines, cfg: dict | None = None) -> list[dict]:
    """Per line ``{center_A, ...}`` (dicts with ``center_A``, ``fwhm_A``): :func:`per_sca_presence` and the compact
    contamination blob test over ``exposures`` = dicts ``{wave_A, L, var, C (or None), sca}`` (planes as
    (rows, samples))."""

    c = {**CHECK_DEFAULTS, **(cfg or {})}
    rows = int(c["rows"])
    out = []
    for ln in lines:
        cen, fw = float(ln["center_A"]), float(ln.get("fwhm_A", RESOLUTION_FWHM_A) or RESOLUTION_FWHM_A)
        if not np.isfinite(fw):
            fw = RESOLUTION_FWHM_A
        fl = [exposure_line_flux(e["wave_A"], e["L"], e["var"], cen, fw, rows, int(c["min_box_half"])) for e in exposures]
        r = {"center_A": cen, **per_sca_presence(fl, [e["sca"] for e in exposures], c)}
        sig = [i for i, (f, s) in enumerate(fl) if np.isfinite(f) and s > 0 and f / s >= float(c["blob_signal_snr"])]
        nb = 0
        has_c = [i for i in sig if exposures[i].get("C") is not None]
        for i in has_c:
            b = compact_blob(exposures[i]["wave_A"], exposures[i]["C"], cen, fw, rows, int(c["blob_max_halfwidth_pix"]),
                             int(c["min_box_half"]))
            nb += int(b >= float(c["blob_frac"]) * fl[i][0])
        r.update(blob_n=nb, blob_tested=len(has_c), contam_blob=bool(has_c and nb >= 0.5 * len(has_c)))
        out.append(r)
    return out


#: Columns of the 2-D product's ``LINECHK`` table / the line-candidate columns they become.
LINECHK_COLUMNS = ("sca_n", "sca_best", "sca_snr_best", "sca_snr_rest", "sca_ratio_rest", "sca_chi2nu", "sca_check",
                   "single_sca", "blob_n", "blob_tested", "contam_blob")


def linechk_hdu(rows, mask: dict | None = None):
    """``LINECHK`` binary table: one row per stack line (``center_A``, ``snr_stack``, ``kind`` + :data:`LINECHK_COLUMNS`),
    header ``LMASKN`` / ``LMASKFR`` (masked windows, masked fraction of the band)."""

    from astropy.io import fits
    from astropy.table import Table

    names = ["center_A", "snr_stack", "kind", *LINECHK_COLUMNS]
    dtypes = [float, float, "U8", int, int, float, float, float, float, "U8", bool, int, int, bool]
    fill = {float: np.nan, int: -1, bool: False, "U8": ""}
    t = Table(rows=[[r.get(n, fill[d]) for n, d in zip(names, dtypes)] for r in rows] or None, names=names, dtype=dtypes)
    h = fits.BinTableHDU(t, name="LINECHK")
    m = mask or {}
    h.header["LMASKN"] = (len(m.get("intervals", [])), "masked windows (stack line mask before the continuum filter)")
    h.header["LMASKFR"] = (round(float(m.get("frac", 0.0)), 4), "masked fraction of the band")
    h.header["LMASK"] = (",".join(f"{lo / 1e4:.4f}-{hi / 1e4:.4f}" for lo, hi in m.get("intervals", []))[:4000],
                         "masked windows [um]")
    h.header["COMMENT"] = "per stack line: single-detector test (sca_*) and compact contamination blob (blob_*); grism/linevet.py"
    return h


def read_linechk(h):
    """The ``LINECHK`` table of an open 2-D product as a list of dicts ([] without one)."""

    from .spec2d import front_names

    if "LINECHK" not in front_names(h):
        return []
    d = h["LINECHK"].data
    if d is None:
        return []
    return [{n: (d[n][i].item() if hasattr(d[n][i], "item") else d[n][i]) for n in d.columns.names} for i in range(len(d))]


def match_linechk(chk: list, center_A: float, fwhm_A: float, cfg: dict | None = None):
    """The ``LINECHK`` row of the stack line nearest ``center_A`` within max(match_A, FWHM/2), or None."""

    c = {**CHECK_DEFAULTS, **(cfg or {})}
    tol = max(float(c["match_A"]), 0.5 * float(fwhm_A) if np.isfinite(fwhm_A) else 0.0)
    best, dist = None, np.inf
    for r in chk:
        if str(r.get("kind", "det")) != "det":
            continue
        d = abs(float(r["center_A"]) - float(center_A))
        if d <= tol and d < dist:
            best, dist = r, d
    return best


def product_exposures(h) -> list[dict]:
    """``{wave_A, L, var, C, sca}`` per exposure of an open 2-D product (v1 or v2; ``C`` None where the exposure's
    CONTAM2D is not kept, i.e. compact sources): the fallback of the line checks for lines missing from LINECHK."""

    from .extract2d import frame_count, frame_hdu

    st = h["STATS"].data
    scas = np.asarray(st["sca"], int)
    extended = bool(h[0].header.get("EXTENDED", True))
    out = []
    for k in range(frame_count(h)):
        try:
            w = np.asarray(frame_hdu(h, "WAVE", k).data["wavelength"], float) * 1e4
            L = np.asarray(frame_hdu(h, "LINE2D", k).data, float)
            W = np.asarray(frame_hdu(h, "WHT2D", k).data, float)
        except (KeyError, IndexError, AttributeError):
            continue
        C = None
        if extended:                 # compact sources keep no per-exposure CONTAM2D (and a v1 lookup reads every header)
            try:
                C = np.asarray(frame_hdu(h, "CONTAM2D", k).data, float)
            except (KeyError, IndexError, AttributeError):
                C = None
        with np.errstate(divide="ignore"):
            var = np.where(W > 0, 1.0 / W, np.nan)
        out.append({"wave_A": w, "L": L, "var": var, "C": C, "sca": int(scas[k]) if k < scas.size else -1})
    return out

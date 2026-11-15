"""One adopted redshift per source: ``z_best`` (``romanxyz run-post-group --step zbest``).

The line search (grism/line_search.py) finds and ranks the lines; its rank-1 redshift ``z_ls`` reads the strongest
line as Halpha/[OIII] and gets bright z < 0.5 galaxies wrong (e.g. a bright nearby galaxy's HeI 10830 read as
Halpha at z ~ 0.85, where [SIII], HeI, [FeII] and Pabeta put it at z ~ 0.12).  As SAPPHIRES adopts the line-template redshift and keeps
every mode with its log terms apart (``*_modes.ecsv``) for re-weighting, ``z_best`` is the best mode of the post line
ID (post/lineid.py, ``redshifts_lineid_modes.ecsv``) under

    ln P(mode) = ln_data + ln_prior(anchor) + ln_break + w_pz ln p_phot(z) + w_ms ln p(z | mag, r50)
                 + b_ls [z = z_ls] + b_line [a line of z on the line-search line]

* ``p_phot``: the source's photometric p(z) (``photz_pz``: npz files in order of preference, the first that has the
  source wins; e.g. EAZY on Roman forced photometry plus ancillary bands), with
  lineid.PhotPrior's 5% floor and +-0.05(1+z) smoothing;
* ``p(z | mag, r50)`` (:class:`MagSizePrior`): the stacked photo-z p(z) of the galaxies in the source's cell of
  detection magnitude and half-light radius, smoothed and floored: a bright, large galaxy is unlikely at z ~ 1;
* ``b_ls``: a bonus for the mode the line search also ranks first (it knows the contamination; the line ID does not);
* ``b_line``: a bonus for modes that explain the line-search rank-1 line (the line ID can leave a bright line whose
  identification implies a missing partner, e.g. Halpha without Hbeta, to a "nuisance" line and anchor on a weak one);
* ``require_snr``: if the best mode leaves a strong (S/N >= 10), clean, on-trace line-search line unexplained, the
  line-search z is adopted (``z_best_src = ls_required``; e.g. Halpha + [OIII]5008 with no Hbeta, where the line
  ID called [OIII] Halpha).
* ``require_peaks_snr`` (:func:`required_peaks`): every line-ID seed peak at matched-filter S/N >= this that is clean
  (contam_frac <= max_contam, not on a contamination edge) and on the source's trace is the source's own line, so a
  mode that leaves it to a nuisance line is not a solution: when some mode explains all of them, the best such mode
  is adopted (the line ID's nuisance cost, 7 in ln, is the price of an unrelated feature, cheap next to a 25 sigma
  line on the trace); ``p_best`` stays its posterior over all modes (the rule picks z, it adds no confidence), so a
  switched source is usually graded C.  Example: an extended rotating disc with blended [OIII]4960+5008 and Halpha; the line ID called the [OIII] blend Halpha or [OII] and left Halpha to a nuisance.
  The rank-1 rule above only checks the line search's strongest line.

``w_pz``, ``w_ms``, ``b_ls``, ``b_line`` and ``require_snr`` are chosen by cross-validation on spectroscopic truth.  Where the line ID has no mode (no matched-filter peak >= 4 sigma, crowded
spectra) the line-search rank-1 redshift is kept (``z_best_src = line_search``).

``n_req_peaks`` (required peaks), ``req_peaks_ok`` (z_best explains them all; True without any) ride along.

Columns (``redshifts_best.ecsv``): ``z_best``, ``z_best_src`` (lineid; line_search: no line-ID mode; ls_required: the
best mode does not explain a strong clean line-search line, :func:`require_line`; none), ``anchor_best`` (the
line-ID anchor; for line_search the line-search anchor), ``line_best`` (the line-search rank-1 line re-identified
at z_best: what the line the selections measure is), ``p_best`` (posterior of the adopted mode), ``z_second``,
``p_second``, ``p_cal`` (calibrated P(correct), isotonic map of p_best from ``calib``; NaN without), ``z_grade`` (A:
p >= 0.8, B: p >= 0.5, both with contam_frac <= 0.3; C), ``z_ls``, ``anchor_ls``, ``z_lineid`` (the unweighted
line-ID z), ``z_conflict`` (|z_best - z_ls| > conflict_tol (1 + z_ls)), ``ln_photz_best``, ``ln_magsize_best``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

#: Defaults (``post.zbest``).  Weights from a 2-fold cross-validation on spectroscopic truth.
ZBEST_DEFAULTS = {
    "enabled": True,
    "photz_pz": None,            # npz (ids, zgrid, pz) or list of them, in order of preference; None: no photo-z term
    "photz_weight": 1.0,
    "magsize_prior": None,       # npz from MagSizePrior.save; None: built from the photo-z files if given, else off
    "magsize_weight": 1.0,
    "ls_bonus": 2.0,
    "line_bonus": 0.0,
    "require_snr": 10.0,         # require_line: z_best must explain a clean line-search line at S/N >= this (0: off)
    "require_peaks_snr": 0.0,    # required_peaks: every clean on-trace line-ID peak at matched-filter S/N >= this must be
                                 # explained (modes that leave one to a nuisance line are dropped if any mode explains all; 0: off)
    "require_peaks_dln": np.inf, # ... only modes within this (ln posterior) of the best are eligible
    "conflict_tol": 0.02,
    "calib": None,               # json {"p": [...], "p_cal": [...]} (isotonic P(correct | p_best)); None: p_cal = NaN
    "grade_p": [0.8, 0.5],
    "max_contam": 0.3,
    "catalog": None,             # direct catalog with ID, mag_ab, flux_radius (default <group>/imaging/catalogs/direct_catalog.ecsv)
}

#: Rest wavelengths (A) used to re-identify the line-search line at z_best (the line-search names).
LINE_REST = {
    "Halpha": 6564.61, "[NII]6585": 6585.27, "[SII]6725": 6725.0, "[OIII]5008": 5008.24, "[OIII]4960": 4960.30,
    "Hbeta": 4862.68, "Hgamma": 4341.68, "[OII]3728": 3728.48, "[NeIII]3870": 3870.86, "HeI5877": 5877.25,
    "[OI]6302": 6302.05, "HeI7065": 7067.14, "[ArIII]7136": 7137.76, "[SIII]9071": 9071.10, "[SIII]9533": 9533.20,
    "Padelta": 10052.12, "HeI10833": 10833.2, "Pagamma": 10941.1, "[FeII]12570": 12570.24, "Pabeta": 12821.6,
    "[FeII]16440": 16439.99, "Paalpha": 18756.1, "Lya": 1215.67, "MgII": 2799.12, "CIII]": 1908.73,
}
#: Line-ID anchor names -> line-search names.
ANCHOR_NAMES = {"Ha": "Halpha", "OIII5007": "[OIII]5008", "OIII4959": "[OIII]4960", "Hb": "Hbeta", "OII3727": "[OII]3728",
                "SIII9531": "[SIII]9533", "SIII9069": "[SIII]9071", "HeI10830": "HeI10833", "Pag": "Pagamma",
                "Pab": "Pabeta", "Paa": "Paalpha", "Pad": "Padelta", "FeII12570": "[FeII]12570", "FeII16440": "[FeII]16440",
                "NeIII3869": "[NeIII]3870", "Hg": "Hgamma"}


def line_at(center_A: float, z: float, tol: float = 0.006, lines=None) -> str:
    """The line (line-search name; among ``lines``, default :data:`STRONG_LINES` first, then all of
    :data:`LINE_REST`) whose rest wavelength at ``z`` falls on ``center_A`` within ``tol`` in ln(lambda) ('' if none):
    the line-search line re-identified at z."""

    if not (np.isfinite(center_A) and np.isfinite(z)):
        return ""
    lam = center_A / (1.0 + z)
    for names in ((lines,) if lines else (STRONG_LINES, LINE_REST)):     # a strong line first: Halpha, not [NII]6585
        name = min(names, key=lambda n: abs(np.log(LINE_REST[n] / lam)))
        if abs(np.log(LINE_REST[name] / lam)) < tol:
            return name
    return ""


#: A mode "explains" the line-search line if one of its strong lines (:data:`STRONG_LINES`: a line that can be a
#: galaxy's brightest in the band) falls within this of it (ln lambda; ~3 resolution elements: an extended source's
#: line centroid moves with its morphology).
EXPLAIN_TOL = 0.006
STRONG_LINES = ("Halpha", "[OIII]5008", "Hbeta", "[OII]3728", "[SIII]9071", "[SIII]9533", "HeI10833",
                "Pagamma", "Pabeta", "Paalpha", "Lya")


def same_z(z1, z2, tol: float = 0.005):
    z1, z2 = np.asarray(z1, float), np.asarray(z2, float)
    with np.errstate(invalid="ignore"):
        return np.abs(z1 - z2) / (1.0 + z2) < tol


# ----------------------------------------------------------------------------- photo-z
def load_pz_files(paths) -> dict:
    """``{ID: (zgrid, pz)}`` from one or more npz files; earlier files win."""

    from .photz import load_pz

    if not paths:
        return {}
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    out = {}
    for p in paths:
        if p and Path(p).exists():
            for k, v in load_pz(p).items():
                out.setdefault(k, v)
    return out


def ln_photz(pz: tuple | None, z) -> np.ndarray:
    """ln p_phot(z) with lineid.PhotPrior's floor and smoothing (weight 1); zeros without a p(z)."""

    from .lineid import PhotPrior

    z = np.atleast_1d(np.asarray(z, float))
    if pz is None:
        return np.zeros_like(z)
    return PhotPrior(zgrid=pz[0], pz=pz[1], weight=1.0).log_pz(z)


# ----------------------------------------------------------------------------- magnitude-size prior
class MagSizePrior:
    """p(z | mag, r50): the mean normalised photo-z p(z) of the galaxies in each cell of detection magnitude and
    half-light radius, smoothed by ``smooth`` in ln(1+z), with a fraction ``floor`` spread flat over 0 < z < 6.
    Cells with fewer than ``min_n`` galaxies use their magnitude row (all sizes).  Point-like bright sources
    (r50 < 1.35 px and mag < 21.5: stars) are left out of the stack."""

    MAG_EDGES = (-np.inf, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, np.inf)
    R50_EDGES = (0.0, 1.5, 2.5, 4.0, 7.0, np.inf)
    FLOOR, ZMAX, SMOOTH, MIN_N = 0.1, 6.0, 0.03, 30

    def __init__(self, zgrid, prior, mag_edges=MAG_EDGES, r50_edges=R50_EDGES, counts=None):
        self.zgrid = np.asarray(zgrid, float)
        self.prior = np.asarray(prior, float)
        self.mag_edges = np.asarray(mag_edges, float)
        self.r50_edges = np.asarray(r50_edges, float)
        self.counts = np.asarray(counts if counts is not None else np.zeros(self.prior.shape[:2]), int)

    @classmethod
    def build(cls, pz: dict, mag: dict, r50: dict, exclude=(), mag_edges=MAG_EDGES, r50_edges=R50_EDGES):
        ids = [i for i in pz if i in mag and i in r50 and i not in exclude and np.isfinite(mag[i]) and np.isfinite(r50[i])]
        if not ids:
            raise ValueError("no source with photo-z, magnitude and radius")
        zg = np.asarray(pz[ids[0]][0], float)
        m = np.array([mag[i] for i in ids])
        r = np.array([r50[i] for i in ids])
        star = (r < 1.35) & (m < 21.5)
        im = np.clip(np.searchsorted(mag_edges, m, side="right") - 1, 0, len(mag_edges) - 2)
        ir = np.clip(np.searchsorted(r50_edges, r, side="right") - 1, 0, len(r50_edges) - 2)
        nm, nr = len(mag_edges) - 1, len(r50_edges) - 1
        acc = np.zeros((nm, nr, zg.size))
        cnt = np.zeros((nm, nr), int)
        for k, i in enumerate(ids):
            if star[k]:
                continue
            p = np.asarray(pz[i][1], float)
            norm = np.trapezoid(p, zg)
            if norm > 0:
                acc[im[k], ir[k]] += p / norm
                cnt[im[k], ir[k]] += 1
        row = acc.sum(1) / np.maximum(cnt.sum(1), 1)[:, None]
        prior = np.where((cnt >= cls.MIN_N)[..., None], acc / np.maximum(cnt, 1)[..., None], row[:, None, :])
        # smooth in ln(1+z) and floor
        lz = np.log1p(zg)
        fine = np.linspace(lz[0], lz[-1], 2000)
        from scipy.ndimage import gaussian_filter1d

        sig = cls.SMOOTH / (fine[1] - fine[0])
        out = np.empty_like(prior)
        flat = np.where(zg <= cls.ZMAX, 1.0 / cls.ZMAX, 0.0)
        for a in range(nm):
            for b in range(nr):
                f = gaussian_filter1d(np.interp(fine, lz, prior[a, b]), sig, mode="nearest")
                p = np.interp(lz, fine, f)
                p = p / max(np.trapezoid(p, zg), 1e-30)
                out[a, b] = (1 - cls.FLOOR) * p + cls.FLOOR * flat
        return cls(zg, out, mag_edges, r50_edges, cnt)

    def save(self, path):
        np.savez(path, zgrid=self.zgrid, prior=self.prior.astype(np.float32), mag_edges=self.mag_edges,
                 r50_edges=self.r50_edges, counts=self.counts)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["zgrid"], d["prior"], d["mag_edges"], d["r50_edges"], d["counts"])

    def ln_p(self, mag: float, r50: float, z) -> np.ndarray:
        z = np.atleast_1d(np.asarray(z, float))
        if not (np.isfinite(mag) and np.isfinite(r50)):
            return np.zeros_like(z)
        a = int(np.clip(np.searchsorted(self.mag_edges, mag, side="right") - 1, 0, len(self.mag_edges) - 2))
        b = int(np.clip(np.searchsorted(self.r50_edges, r50, side="right") - 1, 0, len(self.r50_edges) - 2))
        p = np.interp(z, self.zgrid, self.prior[a, b], left=self.prior[a, b, 0], right=0.0)
        return np.log(np.maximum(p, self.FLOOR / self.ZMAX * 0.5))


# ----------------------------------------------------------------------------- adoption
def modes_by_id(t) -> dict:
    """``{ID: dict of arrays}`` from a ``redshifts_lineid_modes.ecsv`` table."""

    ids = np.asarray(t["ID"], int)
    order = np.argsort(ids, kind="stable")
    ids = ids[order]
    names = ("z", "anchor", "ln_data", "ln_prior", "ln_break", "n_lines") + (("explains",) if "explains" in t.colnames else ())
    cols = {c: np.asarray(t[c])[order] for c in names}
    out = {}
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    ends = np.r_[starts[1:], len(ids)]
    for s, e in zip(starts, ends):
        out[int(ids[s])] = {c: v[s:e] for c, v in cols.items()}
    return out


def adopt(m: dict | None, ls: dict | None, pz=None, ms: tuple | None = None, w_pz: float = 0.0, w_ms: float = 0.0,
          ls_bonus: float = 0.0, line_bonus: float = 0.0, req_mask: int = 0, req_dln: float = np.inf) -> dict:
    """The adopted redshift of one source.  ``m``: its line-ID modes (:func:`modes_by_id`); ``ls``: its line-search
    rank-1 row (``z``, ``anchor``, ``center_A``, ``contam_frac``, ``clean``) or None; ``pz``: (zgrid, pz) or None;
    ``ms``: (MagSizePrior, mag, r50) or None.  ``ls_bonus``: added to the mode at the line-search z; ``line_bonus``:
    added to every mode that puts a line on the line-search rank-1 line (:func:`line_at`), ``inf`` = only such modes
    (the line search's z if the line ID has none: the line ID can hand a bright line whose identification implies
    a missing partner to a "nuisance" line); ``ls["require"]`` True (:func:`require_line`): if the best mode does not
    explain the line-search line, the line-search z is adopted (``z_best_src = line_search``).  ``req_mask``: bitmask
    of the required peaks (:func:`required_peaks`); if some mode within ``req_dln`` (ln posterior) of the best
    explains all of them (``m["explains"]``), the best such mode is adopted (``req_peaks_ok``; ``dln_req``: how much
    less likely it is than the best), its ``p_best`` still the posterior over all modes."""

    out = {"z_best": np.nan, "z_best_src": "none", "anchor_best": "", "p_best": np.nan, "z_second": np.nan, "p_second": 0.0,
           "n_lines_best": 0, "ln_photz_best": 0.0, "ln_magsize_best": 0.0, "z_lineid": np.nan,
           "n_req_peaks": int(bin(int(req_mask)).count("1")), "req_peaks_ok": not req_mask, "dln_req": 0.0}
    z_ls = float(ls["z"]) if ls is not None else np.nan
    if m is not None and len(m["z"]):
        z = np.asarray(m["z"], float)
        base = np.asarray(m["ln_data"], float) + np.asarray(m["ln_prior"], float) + np.asarray(m["ln_break"], float)
        out["z_lineid"] = float(z[np.argmax(base)])
        lp_pz = ln_photz(pz, z) if (pz is not None and w_pz) else np.zeros_like(z)
        lp_ms = ms[0].ln_p(ms[1], ms[2], z) if (ms is not None and w_ms) else np.zeros_like(z)
        bonus = np.where(same_z(z, z_ls), ls_bonus, 0.0) if (ls_bonus and np.isfinite(z_ls)) else np.zeros_like(z)
        explains = None
        if (line_bonus or (ls is not None and ls.get("require"))) and ls is not None and np.isfinite(float(ls["center_A"])):
            explains = np.array([line_at(float(ls["center_A"]), zk, EXPLAIN_TOL, STRONG_LINES) != "" for zk in z])
            if np.isinf(line_bonus):
                if not explains.any():
                    out.update(z_best=z_ls, z_best_src="line_search", anchor_best=str(ls["anchor"]))
                    return out
                bonus = np.where(explains, bonus, -np.inf)
            elif line_bonus:
                bonus = bonus + np.where(explains, line_bonus, 0.0)
        lp = base + w_pz * lp_pz + w_ms * lp_ms + bonus
        p = np.exp(lp - lp.max())
        p /= p.sum()
        o = np.argsort(-lp)
        k = o[0]
        if req_mask and "explains" in m:
            ok = (np.asarray(m["explains"], np.int64) & int(req_mask)) == int(req_mask)
            ok &= np.isfinite(lp) & (lp >= lp[k] - req_dln)
            if ok.any():        # the strong clean peaks are the source's: the best mode explaining them all
                k = int(np.argmax(np.where(ok, lp, -np.inf)))
                o = np.r_[k, o[o != k]]
                out["req_peaks_ok"] = True
                out["dln_req"] = float(lp[o[1:]].max() - lp[k]) if len(o) > 1 and lp[o[1:]].max() > lp[k] else 0.0
            # p_best stays the posterior over all modes: the rule picks the redshift, it does not add confidence
        if explains is not None and ls.get("require") and not explains[k]:
            # the best mode leaves the strong, clean line-search line to a "nuisance" line (e.g. Halpha with
            # [OIII] but no Hbeta, which costs the line ID more than a nuisance): the line search's identification
            out.update(z_best=z_ls, z_best_src="ls_required", anchor_best=str(ls["anchor"]))
            return out
        # the runner-up: the best mode at a distinct redshift (|dz| > 0.005 (1 + z))
        k2 = next((j for j in o[1:] if np.isfinite(lp[j]) and not same_z(z[j], z[k])), None)
        near = same_z(z, z[k])
        out.update(z_best=float(z[k]), z_best_src="lineid", anchor_best=str(m["anchor"][k]), p_best=float(p[near].sum()),
                   n_lines_best=int(m["n_lines"][k]), ln_photz_best=float(lp_pz[k]), ln_magsize_best=float(lp_ms[k]))
        if k2 is not None:
            out.update(z_second=float(z[k2]), p_second=float(p[same_z(z, z[k2])].sum()))
        return out
    if ls is not None and np.isfinite(z_ls):
        out.update(z_best=z_ls, z_best_src="line_search", anchor_best=str(ls["anchor"]))
    return out


def require_line(row, min_snr: float = 10.0, max_contam: float = 0.3) -> bool:
    """Must z_best explain this line-search rank-1 line?  A strong (S/N >= ``min_snr``), uncontaminated
    (contam_frac <= ``max_contam``, not on a contamination edge) line on the source's trace (``line_ontrace`` where
    measured) is the source's own: e.g. a strong Halpha with [OIII]5008 and no Hbeta,
    which the line ID leaves to a nuisance line (missing Hbeta costs more than a nuisance) and anchors on [OIII] as
    Halpha.  ``min_snr`` <= 0 or inf: never."""

    if not (0 < min_snr < np.inf):
        return False
    get = (lambda k, d: row[k] if k in row.keys() else d) if hasattr(row, "keys") else (lambda k, d: row.get(k, d))
    snr, cf = float(get("snr", np.nan)), float(get("contam_frac", np.nan))
    return bool(snr >= min_snr and np.isfinite(cf) and cf <= max_contam and not bool(get("contam_edge", False))
                and bool(get("line_ontrace", True)))


def required_peaks(peaks, min_snr: float = 0.0, max_contam: float = 0.3) -> int:
    """Bitmask of the line-ID seed peaks z_best must explain: matched-filter S/N >= ``min_snr``, contam_frac <=
    ``max_contam``, not on a contamination edge and on the source's trace (measured: ``ontrace`` True).  ``peaks``:
    the ``peaks`` column of ``redshifts_lineid.ecsv`` (JSON or list of ``[wave_A, snr, contam_frac, contam_edge,
    ontrace]``, bit k = entry k).  ``min_snr`` <= 0 or inf: none."""

    if not (0 < min_snr < np.inf) or peaks is None:
        return 0
    if isinstance(peaks, (str, bytes)):
        peaks = json.loads(peaks) if str(peaks).strip() not in ("", "--") else []
    mask = 0
    for k, pk in enumerate(peaks):
        _, snr, cf, edge, on = (list(pk) + [None] * 5)[:5]
        if (snr is not None and float(snr) >= min_snr and cf is not None and np.isfinite(float(cf)) and float(cf) <= max_contam
                and edge is False and on is True):
            mask |= 1 << k
    return mask


def grade(p, contam, grade_p=(0.8, 0.5), max_contam: float = 0.3) -> str:
    """A: p >= grade_p[0] and contam <= max_contam; B: p >= grade_p[1] and contam <= max_contam; C otherwise."""

    c = float(contam) if np.isfinite(contam) else 0.0
    if not np.isfinite(p) or c > max_contam:
        return "C"
    return "A" if p >= grade_p[0] else ("B" if p >= grade_p[1] else "C")


def calibrate(p, calib: dict | None):
    """Isotonic P(correct | p_best) (``calib``: {"p": [...], "p_cal": [...]}); NaN without a map."""

    p = np.asarray(p, float)
    if not calib:
        return np.full(p.shape, np.nan)
    return np.where(np.isfinite(p), np.interp(p, calib["p"], calib["p_cal"]), np.nan)


def fit_isotonic(p, correct) -> dict:
    """Weighted isotonic (non-decreasing) P(correct | p) by pool-adjacent-violators: ``{"p": block mean p,
    "p_cal": block fraction correct, "n": ...}`` (piecewise-linear between blocks in :func:`calibrate`).  The blocks
    are kept as they are: posteriors pile up near 1, where a fixed grid would lose the calibration."""

    p, y = np.asarray(p, float), np.asarray(correct, float)
    ok = np.isfinite(p)
    o = np.argsort(p[ok], kind="stable")
    x, y = p[ok][o], y[ok][o]
    vals, wts, sums = [], [], []
    for xi, yi in zip(x, y):
        vals.append(yi), wts.append(1.0), sums.append(xi)
        while len(vals) > 1 and vals[-2] >= vals[-1]:
            w = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            vals[-2:], wts[-2:], sums[-2:] = [v], [w], [sums[-2] + sums[-1]]
    centers = [sm / w for sm, w in zip(sums, wts)]
    return {"p": [float(c) for c in centers], "p_cal": [float(v) for v in vals], "n_block": [int(w) for w in wts],
            "n": int(ok.sum())}


def run_zbest(root, post_dir, cfg: dict | None = None, pz_path=None) -> Path:
    """Write ``<post_dir>/redshifts_best.ecsv`` for the group at ``root`` (module docstring)."""

    from astropy.table import Table

    from ..grism.line_search import best_per_source

    c = {**ZBEST_DEFAULTS, **(cfg or {})}
    root, post_dir = Path(root), Path(post_dir)
    modes = modes_by_id(Table.read(post_dir / "redshifts_lineid_modes.ecsv", format="ascii.ecsv"))
    lc_path = root / "grism" / "line_search" / "line_candidates.ecsv"
    ls = {}
    if lc_path.exists():
        best = best_per_source(Table.read(lc_path, format="ascii.ecsv"))
        for r in best:
            ls[int(r["ID"])] = {k: r[k] for k in ("z", "anchor", "center_A", "contam_frac", "clean", "snr") if k in best.colnames}
            ls[int(r["ID"])]["require"] = require_line(r, float(c["require_snr"]), float(c["max_contam"]))
    req = {}
    if 0 < float(c["require_peaks_snr"]) < np.inf and (post_dir / "redshifts_lineid.ecsv").exists():
        li = Table.read(post_dir / "redshifts_lineid.ecsv", format="ascii.ecsv")
        if "peaks" in li.colnames:
            for i, pk in zip(li["ID"], li["peaks"]):
                mk = required_peaks(str(pk), float(c["require_peaks_snr"]), float(c["max_contam"]))
                if mk:
                    req[int(i)] = mk
    cat = Table.read(c["catalog"] or root / "imaging" / "catalogs" / "direct_catalog.ecsv", format="ascii.ecsv")
    mag = {int(i): float(v) for i, v in zip(cat["ID"], cat["mag_ab"])}
    r50 = {int(i): float(v) for i, v in zip(cat["ID"], cat["flux_radius"])}
    art = {int(i): int(v) for i, v in zip(cat["ID"], cat["artifact_flag"])} if "artifact_flag" in cat.colnames else None
    pz_files = pz_path or c["photz_pz"]
    pzs = load_pz_files(pz_files)
    msp = None
    if float(c["magsize_weight"]) > 0:
        if c["magsize_prior"] and Path(c["magsize_prior"]).exists():
            msp = MagSizePrior.load(c["magsize_prior"])
        elif pzs:
            msp = MagSizePrior.build(pzs, mag, r50)
            msp.save(post_dir / "zprior_magsize.npz")
    calib = json.loads(Path(c["calib"]).read_text()) if c["calib"] and Path(c["calib"]).exists() else None
    rows = []
    for sid in sorted(set(modes) | set(ls)):
        r = adopt(modes.get(sid), ls.get(sid), pzs.get(sid), (msp, mag.get(sid, np.nan), r50.get(sid, np.nan)) if msp else None,
                  float(c["photz_weight"]), float(c["magsize_weight"]) if msp else 0.0, float(c["ls_bonus"]),
                  float(c["line_bonus"]), req.get(sid, 0), float(c["require_peaks_dln"]))
        l1 = ls.get(sid)
        r.update(ID=sid, z_ls=float(l1["z"]) if l1 else np.nan, anchor_ls=str(l1["anchor"]) if l1 else "",
                 center_A=float(l1["center_A"]) if l1 else np.nan,
                 contam_frac=float(l1["contam_frac"]) if l1 and np.isfinite(l1["contam_frac"]) else np.nan,
                 has_photz=sid in pzs, mag_ab=mag.get(sid, np.nan), flux_radius=r50.get(sid, np.nan))
        r["line_best"] = line_at(r["center_A"], r["z_best"]) if r["z_best_src"] == "lineid" else (r["anchor_ls"] if l1 else "")
        r["z_conflict"] = bool(np.isfinite(r["z_ls"]) and np.isfinite(r["z_best"])
                               and abs(r["z_best"] - r["z_ls"]) / (1 + r["z_ls"]) > float(c["conflict_tol"]))
        rows.append(r)
    cols = ["ID", "z_best", "z_best_src", "anchor_best", "line_best", "p_best", "z_second", "p_second", "n_lines_best",
            "z_ls", "anchor_ls", "center_A", "contam_frac", "z_lineid", "z_conflict", "has_photz", "ln_photz_best",
            "ln_magsize_best", "mag_ab", "flux_radius", "n_req_peaks", "req_peaks_ok", "dln_req"]
    t = Table(rows=[[r[k] for k in cols] for r in rows] or None, names=cols,
              dtype=[int, float, str, str, str, float, float, float, int, float, str, float, float, float, bool, bool, float,
                     float, float, float, int, bool, float])
    if art is not None:              # direct-image artefact flag (1 dot, 2 string, 4 streak): a flag, never a cut
        t["artifact_flag"] = np.array([art.get(int(i), 0) for i in t["ID"]], int)
    t["p_cal"] = calibrate(t["p_best"], calib)
    pg = np.where(np.isfinite(t["p_cal"]), t["p_cal"], t["p_best"])
    t["z_grade"] = [grade(p, cf, c["grade_p"], float(c["max_contam"])) if s == "lineid" else "C"
                    for p, cf, s in zip(pg, t["contam_frac"], t["z_best_src"])]
    t.meta.update({
        "description": "adopted redshift per source (romanxyz.post.zbest): line-ID modes x photo-z^w_pz x p(z|mag,r50)^w_ms "
                       "x exp(ls_bonus) if the mode is the line-search rank-1 z; line-search z where the line ID has none",
        "photz_pz": json.dumps([str(p) for p in ([pz_files] if isinstance(pz_files, (str, Path)) else (pz_files or []))]),
        "photz_weight": float(c["photz_weight"]), "magsize_weight": float(c["magsize_weight"]) if msp else 0.0,
        "ls_bonus": float(c["ls_bonus"]), "line_bonus": float(c["line_bonus"]), "require_snr": float(c["require_snr"]),
        "require_peaks_snr": float(c["require_peaks_snr"]), "require_peaks_dln": float(c["require_peaks_dln"]),
        "conflict_tol": float(c["conflict_tol"]),
        "calib": str(c["calib"] or ""),
        "z_grade": f"A: p >= {c['grade_p'][0]}, B: p >= {c['grade_p'][1]} (p_cal if calibrated, else p_best), "
                   f"contam_frac <= {c['max_contam']}; line_search fallback: C",
    })
    path = post_dir / "redshifts_best.ecsv"
    t.write(path, format="ascii.ecsv", overwrite=True)
    return path


def load_zbest(group, path=None):
    """``{ID: row}`` of a group's ``redshifts_best.ecsv`` (``path`` or ``<group>/post/redshifts_best.ecsv``); None if
    absent."""

    from astropy.table import Table

    p = Path(path) if path else Path(group) / "post" / "redshifts_best.ecsv"
    if not p.exists():
        return None
    t = Table.read(p, format="ascii.ecsv")
    return {int(r["ID"]): r for r in t}


#: Columns :func:`apply_zbest` adds to a line-search based table (besides z_ls / anchor_ls).
APPLY_COLUMNS = ("z_best_src", "z_grade", "p_zbest", "p_cal", "z_conflict", "z_lineid", "anchor_zbest")


def apply_zbest(t, zb: dict | None, warn=print):
    """Adopt ``z_best`` in a table of line-search rows (``ID``, ``z``, ``anchor``, ``center_A``), in place:
    ``z_ls`` / ``anchor_ls`` keep the line-search values; ``z`` becomes z_best and ``anchor`` the line-search line
    re-identified at z_best (:func:`line_at`; ``unid`` if no line of z_best falls there), and :data:`APPLY_COLUMNS`
    are added (``p_zbest`` = zbest's p_best, ``anchor_zbest`` = the line-ID anchor of z_best).  ``zb``: from
    :func:`load_zbest`; None keeps the line-search z (``z_best_src = line_search``).  A table that already has
    ``z_ls`` is left alone."""

    if "z_ls" in t.colnames:
        return t
    n = len(t)
    t["z_ls"] = np.asarray(t["z"], float).copy()
    t["anchor_ls"] = np.asarray(t["anchor"]).astype("U16")
    z = np.asarray(t["z"], float).copy()
    anchor = np.asarray(t["anchor"]).astype("U16")
    cols = {"z_best_src": np.full(n, "line_search", "U12"), "z_grade": np.full(n, "C", "U1"), "p_zbest": np.full(n, np.nan),
            "p_cal": np.full(n, np.nan), "z_conflict": np.zeros(n, bool), "z_lineid": np.full(n, np.nan),
            "anchor_zbest": np.full(n, "", "U16")}
    if zb is None:
        warn("no redshifts_best.ecsv: keeping the line-search z (run romanxyz run-post-group --step zbest)")
    else:
        for k, sid in enumerate(np.asarray(t["ID"], int)):
            r = zb.get(int(sid))
            if r is None:
                continue
            cols["z_lineid"][k] = float(r["z_lineid"])
            src = str(r["z_best_src"])
            if src == "lineid" and np.isfinite(float(r["z_best"])):
                z[k] = float(r["z_best"])
                anchor[k] = line_at(float(t["center_A"][k]), z[k]) or "unid"
                cols["z_best_src"][k] = "lineid"
                cols["z_grade"][k] = str(r["z_grade"])
                cols["p_zbest"][k], cols["p_cal"][k] = float(r["p_best"]), float(r["p_cal"])
                cols["anchor_zbest"][k] = str(r["anchor_best"])
            cols["z_conflict"][k] = bool(abs(z[k] - t["z_ls"][k]) / (1 + t["z_ls"][k]) > 0.02)
            if "artifact_flag" in (r.colnames if hasattr(r, "colnames") else r):
                cols.setdefault("artifact_flag", np.zeros(n, int))[k] = int(r["artifact_flag"])
    t["z"], t["anchor"] = z, anchor
    for c, v in cols.items():
        t[c] = v
    t.meta["zbest"] = ("z = z_best (romanxyz.post.zbest: line-ID modes x photo-z x magnitude-size prior, line-search z "
                       "where the line ID has none), anchor = the line-search line at z_best ('unid': none); the "
                       "line-search values in z_ls, anchor_ls; z_conflict: |z - z_ls| > 0.02 (1 + z_ls)")
    return t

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

Grades (:func:`assign_grades`; next round, 2026-12-13).  ``z_grade_raw`` is the p-threshold grade; ``z_grade`` applies
the demotions, each recorded in ``grade_flags`` (comma-separated; flags, so nothing is thrown away):

* ``conflict``: z_conflict -> C (the line ID and the line search disagree: ~55% pure in EDF-N grade A, 2% in FLO);
* ``oii_highz``: a single-line [OII] identification (anchor OII3727, <= 1 line) at z_best > ``demote_oii_zmin`` -> C
  (a lone line read as [OII] at z 3-3.8: 0/12 right against NIRSpec / DESI / Euclid);
* line-search flags of the rank-1 line: each of ``demote_columns`` that is True -> C (the zeroth-order hits ``order0``
  and ``order0_ext`` -- the extraction's external veto --, ``single_sca``: seen on one detector only, ``contam_blob``: a
  compact contamination residual); each of ``flag_columns`` that is True is only recorded (``order0_nearby``,
  ``order0_unchecked``: the culprit's position is off the imaging, ~95% of such lines are real; ``line_cont_offset``:
  the line is off its continuum).  Absent columns are ignored;
* ``few_exp``: fewer than ``min_exp_A`` extracted exposures (``n_exp``: ``n_frames`` of extract2d/roll_check.ecsv or
  ``nexp_table``) -> grade A becomes B;
* ``transfer``: the p_cal map is not the field's own and ``transfer_max_grade`` is B -> grade A becomes B.

``p_cal`` is calibrated per field (:func:`field_calibration`): with ``calib_refs`` (spectroscopic references) and at
least ``calib_min_ref`` of them on line-ID sources that survive the demotions, an isotonic P(correct | p_best) is fitted
on the field itself (correct: |dz| < ``calib_tol`` (1 + z_ref); a reference of purity pi < 1 counts 1/pi per agreement,
so an impure reference such as the Euclid wide SPE does not drag the map down) and written to
``<post>/calib_zbest_field.json``; otherwise the ``calib`` map (a donor field's) is transferred.  ``calibration_source``
says which: ``field:<refs>(N)``, ``transfer:<file>`` or ``none``.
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
    # grade demotions (assign_grades)
    "demote_conflict": True,     # z_conflict -> C
    "demote_oii_zmin": 3.0,      # single-line [OII] at z_best > this -> C (None / inf: off)
    "demote_columns": ["order0", "order0_ext", "single_sca", "contam_blob"],   # rank-1 line flags -> C (absent: ignored)
    "flag_columns": ["order0_nearby", "order0_unchecked", "line_cont_offset"],  # rank-1 line flags recorded only
    "min_exp_A": 3,              # grade A needs >= this many extracted exposures, else B (0: off)
    "nexp_table": None,          # table with ID, n_frames (or n_exp); None: <group>/grism/extract2d/roll_check.ecsv
    # per-field calibration (field_calibration)
    "calib_refs": [],            # list of {path, name, purity, z_col, ra_col, dec_col, radius_arcsec, where: {col: [lo, hi]}}
    "calib_min_ref": 100,        # >= this many usable references: the field's own map; else `calib` is transferred
    "calib_tol": 0.02,           # correct: |z_best - z_ref| < calib_tol (1 + z_ref)
    "transfer_max_grade": "A",   # best grade allowed under a transferred map ("B": no grade A without own references)
}

#: Demotion flags (``grade_flags``) that send a redshift to grade C.
DEMOTE_TO_C = ("conflict", "oii_highz")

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
    # tied p (posteriors saturate at 1) form one point: otherwise blocks at the same p make the map ill-defined
    x, inv, cnt = np.unique(p[ok], return_inverse=True, return_counts=True)
    ysum = np.bincount(inv, weights=y[ok], minlength=x.size)
    vals, wts, sums = [], [], []
    for xi, ys, ci in zip(x, ysum, cnt):
        vals.append(ys / ci), wts.append(float(ci)), sums.append(xi * ci)
        while len(vals) > 1 and vals[-2] >= vals[-1]:
            w = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            vals[-2:], wts[-2:], sums[-2:] = [v], [w], [sums[-2] + sums[-1]]
    centers = [sm / w for sm, w in zip(sums, wts)]
    return {"p": [float(c) for c in centers], "p_cal": [float(v) for v in vals], "n_block": [int(w) for w in wts],
            "n": int(ok.sum())}


# ----------------------------------------------------------------------------- grades: demotions + per-field calibration
def _col(t, name, default, dtype=float):
    if name not in t.colnames:
        return np.full(len(t), default, dtype=dtype)
    c = t[name]
    if hasattr(c, "filled"):
        c = c.filled(default)
    return np.asarray(c).astype(dtype)


def grade_flags(t, cfg: dict | None = None, line_flags: dict | None = None, nexp: dict | None = None) -> np.ndarray:
    """Comma-separated demotion flags per row of a ``redshifts_best`` table (module docstring): ``conflict``,
    ``oii_highz``, the rank-1 line flags (``line_flags``: {ID: [column, ...]} from :func:`grade_inputs`), ``few_exp``
    (``nexp``: {ID: extracted exposures}; sources without an entry are not flagged)."""

    c = {**ZBEST_DEFAULTS, **(cfg or {})}
    ids = _col(t, "ID", -1, int)
    flags = [[] for _ in ids]
    if c["demote_conflict"]:
        for k in np.flatnonzero(_col(t, "z_conflict", False, bool)):
            flags[k].append("conflict")
    zmin = c["demote_oii_zmin"]
    if zmin is not None and np.isfinite(float(zmin)):
        oii = ((_col(t, "anchor_best", "", str) == "OII3727") & (_col(t, "n_lines_best", 0, int) <= 1)
               & (_col(t, "z_best", np.nan) > float(zmin)))
        for k in np.flatnonzero(oii):
            flags[k].append("oii_highz")
    if line_flags:
        for k, i in enumerate(ids):
            flags[k].extend(line_flags.get(int(i), []))
    if nexp and int(c["min_exp_A"] or 0) > 0:
        for k, i in enumerate(ids):
            n = nexp.get(int(i))
            if n is not None and n < int(c["min_exp_A"]):
                flags[k].append("few_exp")
    return np.array([",".join(f) for f in flags], dtype="U160")


def _read_table(path):
    from astropy.table import Table

    p = str(path)
    return Table.read(p, format="ascii.ecsv") if p.endswith(".ecsv") else Table.read(p, hdu=1) if p.endswith((".fits", ".fit")) else Table.read(p)


def match_references(refs_cfg, catalog=None):
    """Spectroscopic references of a field -> Table ``ID``, ``z_ref``, ``ref`` (name), ``purity``; one row per ID, the
    earlier entry of ``refs_cfg`` winning.  Each entry: ``path`` (ecsv / fits); ``name``; ``purity`` (fraction of the
    reference redshifts that are right, default 1); ``z_col`` (default ``z_ref``); either an ``ID`` column (``id_col``)
    or sky positions (``ra_col`` / ``dec_col``, default RA/DEC, matched to ``catalog`` within ``radius_arcsec``, default
    0.4); ``where``: {column: [lo, hi]} inclusive ranges (e.g. Euclid SPE ``spe_rank: [0, 0]``, ``spe_z_prob: [0.99, 1]``)."""

    from astropy.table import Table

    rows = {}
    for e in refs_cfg or []:
        e = dict(e)
        r = _read_table(e["path"])
        keep = np.ones(len(r), bool)
        for col, (lo, hi) in (e.get("where") or {}).items():
            v = np.asarray(r[col], float)
            keep &= (v >= float(lo)) & (v <= float(hi))
        r = r[keep]
        z = np.asarray(r[e.get("z_col", "z_ref")], float)
        idc = e.get("id_col", "ID")
        if idc in r.colnames and not e.get("ra_col"):
            ids = np.asarray(r[idc], int)
            ok = np.ones(len(r), bool)
        else:
            if catalog is None:
                raise ValueError(f"reference {e.get('name', e['path'])}: no ID column and no catalog to match positions")
            from astropy.coordinates import SkyCoord
            import astropy.units as u

            cc = SkyCoord(np.asarray(catalog["RA"], float) * u.deg, np.asarray(catalog["DEC"], float) * u.deg)
            rc = SkyCoord(np.asarray(r[e.get("ra_col", "RA")], float) * u.deg, np.asarray(r[e.get("dec_col", "DEC")], float) * u.deg)
            i, s, _ = rc.match_to_catalog_sky(cc)
            ok = s.arcsec < float(e.get("radius_arcsec", 0.4))
            ids = np.asarray(catalog["ID"], int)[i]
        name, pur = str(e.get("name", Path(e["path"]).stem)), float(e.get("purity", 1.0))
        for sid, zz, good in zip(ids, z, ok):
            if good and np.isfinite(zz) and int(sid) not in rows:
                rows[int(sid)] = (int(sid), float(zz), name, pur)
    v = list(rows.values())
    return Table(rows=v or None, names=("ID", "z_ref", "ref", "purity"), dtype=(int, float, "U32", float))


def field_calibration(t, refs, cfg: dict | None = None, flags=None, transfer: dict | None = None,
                      transfer_name: str = "") -> tuple[dict | None, str]:
    """``(calib, calibration_source)``: the field's own isotonic P(correct | p_best) fitted on the line-ID sources with
    a reference (``refs``: :func:`match_references`) that no demotion sends to C (``flags``: :func:`grade_flags`), when
    there are at least ``calib_min_ref`` of them -- an agreement with a reference of purity pi counts 1/pi, the map is
    capped at 1; else the ``transfer`` map (``transfer:<name>``), else none."""

    c = {**ZBEST_DEFAULTS, **(cfg or {})}
    n_use = 0
    if refs is not None and len(refs):
        rd = {int(i): (float(z), float(p), str(n)) for i, z, p, n in zip(refs["ID"], refs["z_ref"], refs["purity"], refs["ref"])}
        ids = _col(t, "ID", -1, int)
        fl = flags if flags is not None else grade_flags(t, c)
        demote = set(DEMOTE_TO_C) | set(c["demote_columns"] or [])
        hard = np.array([any(f in demote for f in s.split(",")) for s in fl])
        use = ((_col(t, "z_best_src", "", str) == "lineid") & np.isfinite(_col(t, "p_best", np.nan)) & ~hard
               & np.array([int(i) in rd for i in ids]))
        n_use = int(use.sum())
        if n_use >= int(c["calib_min_ref"]):
            zr = np.array([rd[int(i)][0] for i in ids[use]])
            pur = np.array([rd[int(i)][1] for i in ids[use]])
            ok = np.abs(_col(t, "z_best", np.nan)[use] - zr) / (1 + zr) < float(c["calib_tol"])
            cal = fit_isotonic(_col(t, "p_best", np.nan)[use], ok / np.clip(pur, 1e-3, 1.0))
            cal["p_cal"] = [min(1.0, v) for v in cal["p_cal"]]
            names = sorted({rd[int(i)][2] for i in ids[use]})
            cal.update(source="field", refs=names, n_ref=n_use, tol=float(c["calib_tol"]),
                       raw_correct_frac=float(np.mean(ok)))
            return cal, f"field:{'+'.join(names)}({n_use})"
    if transfer:
        return transfer, f"transfer:{transfer_name or 'calib'}"
    return None, "none"


def assign_grades(t, cfg: dict | None = None, calib: dict | None = None, calibration_source: str = "none",
                  line_flags: dict | None = None, nexp: dict | None = None, flags=None):
    """Add ``p_cal``, ``z_grade_raw``, ``grade_flags``, ``z_grade``, ``calibration_source`` (and ``n_exp`` when ``nexp``
    is given) to a ``redshifts_best`` table, in place (module docstring)."""

    c = {**ZBEST_DEFAULTS, **(cfg or {})}
    fl = flags if flags is not None else grade_flags(t, c, line_flags, nexp)
    if nexp is not None:
        t["n_exp"] = np.array([nexp.get(int(i), -1) for i in t["ID"]], int)
    t["p_cal"] = calibrate(_col(t, "p_best", np.nan), calib)
    pg = np.where(np.isfinite(t["p_cal"]), t["p_cal"], _col(t, "p_best", np.nan))
    raw = np.array([grade(p, cf, c["grade_p"], float(c["max_contam"])) if s == "lineid" else "C"
                    for p, cf, s in zip(pg, _col(t, "contam_frac", np.nan), _col(t, "z_best_src", "", str))], dtype="U1")
    transfer_cap = calibration_source.startswith("transfer") and str(c["transfer_max_grade"]).upper() == "B"
    g = raw.copy()
    fl = [s for s in fl]
    demote = set(DEMOTE_TO_C) | set(c["demote_columns"] or [])
    for k, s in enumerate(fl):
        f = s.split(",") if s else []
        if any(x in demote for x in f):
            g[k] = "C"
        elif g[k] == "A" and "few_exp" in f:
            g[k] = "B"
        if transfer_cap and raw[k] == "A":
            fl[k] = ",".join(f + ["transfer"])
            if g[k] == "A":
                g[k] = "B"
    t["z_grade_raw"] = raw
    t["grade_flags"] = np.array(fl, dtype="U160")
    t["z_grade"] = g
    t["calibration_source"] = np.full(len(t), calibration_source, dtype=f"U{max(8, len(calibration_source))}")
    t.meta["z_grade"] = (f"A: p >= {c['grade_p'][0]}, B: p >= {c['grade_p'][1]} (p_cal if calibrated, else p_best), contam_frac <= "
                         f"{c['max_contam']}; line_search fallback: C; then demotions (grade_flags): "
                         f"{'conflict, ' if c['demote_conflict'] else ''}oii_highz (single-line [OII] z > {c['demote_oii_zmin']}), "
                         f"{', '.join(c['demote_columns'] or [])} -> C; few_exp (< {c['min_exp_A']} exposures) A -> B; "
                         f"recorded only: {', '.join(c['flag_columns'] or [])}"
                         + ("; transfer: A -> B" if transfer_cap else ""))
    t.meta["calibration_source"] = calibration_source
    return t


def grade_inputs(root, cfg: dict | None = None, best=None) -> tuple[dict, dict | None]:
    """``(line_flags, nexp)`` for :func:`grade_flags` from a group: ``line_flags`` {ID: [column, ...]}, the
    ``demote_columns`` / ``flag_columns`` set on the source's line-search rank-1 line (``best``: the rank-1 rows, read
    from the line candidates if None); ``nexp`` {ID: n} from
    ``nexp_table`` or ``<root>/grism/extract2d/roll_check.ecsv`` (None if absent)."""

    from astropy.table import Table

    c = {**ZBEST_DEFAULTS, **(cfg or {})}
    root = Path(root)
    if best is None:
        lc = root / "grism" / "line_search" / "line_candidates.ecsv"
        if lc.exists():
            from ..grism.line_search import best_per_source

            best = best_per_source(Table.read(lc, format="ascii.ecsv"))
    line_flags = {}
    cols = [k for k in list(c["demote_columns"] or []) + list(c["flag_columns"] or []) if best is not None and k in best.colnames]
    for k in cols:
        for i in np.asarray(best["ID"], int)[_col(best, k, False, bool)]:
            line_flags.setdefault(int(i), []).append(k)
    p = Path(c["nexp_table"]) if c["nexp_table"] else root / "grism" / "extract2d" / "roll_check.ecsv"
    nexp = None
    if p.exists():
        n = _read_table(p)
        col = "n_frames" if "n_frames" in n.colnames else "n_exp"
        nexp = {int(i): int(v) for i, v in zip(n["ID"], n[col])}
    return line_flags, nexp


def _calibrate_field(t, root, c, flags, catalog=None):
    """The calibration of a ``redshifts_best`` table (:func:`field_calibration`) from the config; writes the field's
    own map to ``calib_out`` when one is fitted."""

    transfer = json.loads(Path(c["calib"]).read_text()) if c["calib"] and Path(c["calib"]).exists() else None
    refs = None
    if c["calib_refs"]:
        if catalog is None and any(not dict(e).get("id_col") and "ID" not in _read_table(dict(e)["path"]).colnames
                                   for e in c["calib_refs"]):
            from astropy.table import Table

            catalog = Table.read(c["catalog"] or Path(root) / "imaging" / "catalogs" / "direct_catalog.ecsv", format="ascii.ecsv")
        refs = match_references(c["calib_refs"], catalog)
    return field_calibration(t, refs, c, flags, transfer, Path(c["calib"]).name if c["calib"] else "")


def regrade(root, post_dir, cfg: dict | None = None, out=None) -> Path:
    """Re-grade an existing ``<post_dir>/redshifts_best.ecsv`` (z_best unchanged): demotions and the per-field
    calibration of :func:`assign_grades`; written to ``out`` (default: in place) with the field map next to it
    (``calib_zbest_field.json``) when one is fitted.  Inputs are only read."""

    from astropy.table import Table

    c = {**ZBEST_DEFAULTS, **(cfg or {})}
    post_dir = Path(post_dir)
    t = Table.read(post_dir / "redshifts_best.ecsv", format="ascii.ecsv")
    for k in ("z_grade", "p_cal"):
        if k in t.colnames and f"{k}_prev" not in t.colnames:
            t[f"{k}_prev"] = t[k]
    for k in ("z_grade", "p_cal", "z_grade_raw", "grade_flags", "calibration_source", "n_exp"):
        if k in t.colnames:
            t.remove_column(k)
    line_flags, nexp = grade_inputs(root, c)
    flags = grade_flags(t, c, line_flags, nexp)
    calib, src = _calibrate_field(t, root, c, flags)
    assign_grades(t, c, calib, src, line_flags, nexp, flags)
    out = Path(out) if out else post_dir / "redshifts_best.ecsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if calib is not None and src.startswith("field"):
        (out.parent / "calib_zbest_field.json").write_text(json.dumps(calib, indent=1))
    t.write(out, format="ascii.ecsv", overwrite=True)
    return out


def run_zbest(root, post_dir, cfg: dict | None = None, pz_path=None) -> Path:
    """Write ``<post_dir>/redshifts_best.ecsv`` for the group at ``root`` (module docstring)."""

    from astropy.table import Table

    from ..grism.line_search import best_per_source

    c = {**ZBEST_DEFAULTS, **(cfg or {})}
    root, post_dir = Path(root), Path(post_dir)
    modes = modes_by_id(Table.read(post_dir / "redshifts_lineid_modes.ecsv", format="ascii.ecsv"))
    lc_path = root / "grism" / "line_search" / "line_candidates.ecsv"
    ls = {}
    best = None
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
    line_flags, nexp = grade_inputs(root, c, best)
    flags = grade_flags(t, c, line_flags, nexp)
    calib, calib_src = _calibrate_field(t, root, c, flags, cat)
    assign_grades(t, c, calib, calib_src, line_flags, nexp, flags)
    if calib is not None and calib_src.startswith("field"):
        (post_dir / "calib_zbest_field.json").write_text(json.dumps(calib, indent=1))
    t.meta.update({
        "description": "adopted redshift per source (romanxyz.post.zbest): line-ID modes x photo-z^w_pz x p(z|mag,r50)^w_ms "
                       "x exp(ls_bonus) if the mode is the line-search rank-1 z; line-search z where the line ID has none",
        "photz_pz": json.dumps([str(p) for p in ([pz_files] if isinstance(pz_files, (str, Path)) else (pz_files or []))]),
        "photz_weight": float(c["photz_weight"]), "magsize_weight": float(c["magsize_weight"]) if msp else 0.0,
        "ls_bonus": float(c["ls_bonus"]), "line_bonus": float(c["line_bonus"]), "require_snr": float(c["require_snr"]),
        "require_peaks_snr": float(c["require_peaks_snr"]), "require_peaks_dln": float(c["require_peaks_dln"]),
        "conflict_tol": float(c["conflict_tol"]),
        "calib": str(c["calib"] or ""),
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
            keys = r.colnames if hasattr(r, "colnames") else r
            if "artifact_flag" in keys:
                if "artifact_flag" not in cols:     # allocate once (setdefault's default was built on every row: O(n^2))
                    cols["artifact_flag"] = np.zeros(n, int)
                cols["artifact_flag"][k] = int(r["artifact_flag"])
            if "grade_flags" in keys:       # demotions of z_grade (assign_grades)
                if "grade_flags" not in cols:
                    cols["grade_flags"] = np.full(n, "", "U160")
                cols["grade_flags"][k] = ("" if np.ma.is_masked(r["grade_flags"]) else str(r["grade_flags"])) if src == "lineid" else ""
    t["z"], t["anchor"] = z, anchor
    for c, v in cols.items():
        t[c] = v
    t.meta["zbest"] = ("z = z_best (romanxyz.post.zbest: line-ID modes x photo-z x magnitude-size prior, line-search z "
                       "where the line ID has none), anchor = the line-search line at z_best ('unid': none); the "
                       "line-search values in z_ls, anchor_ls; z_conflict: |z - z_ls| > 0.02 (1 + z_ls)")
    return t

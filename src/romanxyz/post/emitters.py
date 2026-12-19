"""Robust emission-line galaxies from the line search, with a per-exposure check.

    romanxyz run-post-group ... --step emitters        (or scripts/select_emitters.py <group> [options])

From ``grism/line_search/line_candidates.ecsv`` (best row per source: ``rank`` 1, or the highest score in tables
without ``rank``): ``clean`` (the line search's own quality flags, roll check and contamination edge included), anchor-line S/N >= ``--snr``, contamination fraction <= ``--max-contam``, FWHM
between ``--fwhm`` limits (Angstrom), and the line confirmed in the exposures: the flux in a 5 x 5 px box of each exposure's
contamination-subtracted 2-D cutout at the line wavelength, and

* with up to ``--max-each`` (4) exposures: S/N >= ``--exp-snr`` in every exposure and all within 3 sigma of the mean
  (a hot pixel or cosmic ray is in one exposure only);
* with more (a deep visit has tens, so a line at S/N 20 has only a few per exposure): S/N >= ``--exp-snr`` in each of two
  interleaved halves of the exposures (a one-exposure artefact cannot pass both), and the exposures consistent,
  reduced chi^2 < 3.

The consistency tests (3 sigma, chi^2) add a systematic floor of ``EXP_SYS_FRAC`` (15 %) of the mean flux to each
exposure's error (:func:`exposure_test`); the S/N tests use the statistical errors.

The line must sit on the source's trace (``line_ontrace`` from the line search,
:func:`romanxyz.grism.line_search.line_trace_alignment`: cross-dispersion centroid within ``max_dy_pix`` of the
source's and a spatial width like the source's; tables without it need the line search rerun with
``line_search_quality.ontrace``); ``--no-ontrace`` switches that off.

``--ignore-roll-check``: rebuild ``clean`` from contam_frac < 0.3, FWHM < 100 A, no order-0 hit and no contamination
edge, without the roll check.  Off by default: extract2d now groups rolls by the dispersion direction at the source
(``roll_group_tol_deg``) and judges the check per roll; the option is for products made before that (v0.1,
whose 0.5 deg per-SCA roll grouping could split one roll into fake ones and mark most sources "missing").
Candidates run in parallel (``--n-workers``); 2-D products are opened lazily and memory-mapped, exposures looked up
by index (only the WAVE-k tables and the planes at the line are read).

Stars are vetoed last (:func:`star_veto`): bright stars have absorption-band spectra whose small pseudo-peaks (e.g.
a few-per-cent bump between Al I 1.313 um and the H2O edge) reach S/N 10-35 on a continuum S/N of
hundreds and pass every cut above as "Halpha+[NII]" (a false spike in the redshift distribution).  A source
is a star if it is point-like and bright (flux_radius < ``--star-r50``, 1.35 px, and F146 < ``--star-mag``, 21.5) or its
spectrum matches the group's own stellar absorption template (median continuum-normalised spectrum of bright point
sources) at amplitude > 0.5 and > 5 sigma, measured only near the stellar dips and away from the line.  Vetoed sources
go to ``<out stem>_stars.ecsv``; ``--keep-stars`` keeps them (flagged ``star_flag``).  With the source classification
(``--star-class``, default ``<group>/imaging/catalogs/star_class.ecsv`` when it exists): sources classified ``star`` or
``artifact`` are vetoed too, and ``uncertain`` ones (stellar-looking but with a real emission line, a QSO / NIRSpec
redshift, or in the broad_line / cbe lists: QSOs, LRDs, AGN) are kept with ``star_class`` instead of being vetoed by
the point-like rule.  ``--star-table`` writes to ``--out`` when given (else <group>/star_flags.ecsv).  ``--veto-only`` applies the
veto to an existing ``--out`` table without redoing the exposure checks.

Writes all that pass, with ``oiii_halpha`` = both [OIII]5008 and Halpha at the adopted redshift, S/N >=
``--pair-snr`` in the 1-D spectrum and >= ``--exp-snr`` in every exposure; prints those first.

Redshift: the selection tests the line-search line (``center_A``) only.  Its redshift is the adopted ``z_best``
(``<group>/post/redshifts_best.ecsv``, :mod:`romanxyz.post.zbest`; ``--zbest``): ``z`` = z_best, ``anchor`` = the
line re-identified at z_best (``unid`` if z_best puts no line there), with ``z_best_src``, ``z_grade``, ``p_cal``,
``z_conflict``; the line-search values stay in ``z_ls`` / ``anchor_ls``.  Without the table the line-search z is kept.

Tilted lines (:func:`add_tilt_flags`, columns added to the robust table; a flag, never a cut): A real line is an image of the galaxy at that wavelength, so it is no wider than the galaxy along the dispersion (and any tilt follows the galaxy's shape); a scattered-light / contamination streak crossing the cutout is a broad tilted band over most rows, much wider than a compact source. On the continuum-filtered coadd ``LINE2D`` in a +- 1.5 FWHM window about the line (3..15 px):
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.table import Table

from ..grism.extract2d import frame_count, frame_hdu
from ..grism.line_search import LINES, _snr_at, best_per_source, ontrace_mask, read_1d_spectrum
from ..grism.spec2d import open_2d
from ..grism.store import exists_1d, exists_2d, store_1d
from ..parallel import pool_context, worker_pool_initializer
from .zbest import apply_zbest, load_zbest

NOT_USABLE = ("star", "artifact")    # star_class values that are not sources


def _resolve(group: Path, path, name: str):
    if path is None or str(path).lower() == "none":
        return None
    p = Path(group) / "imaging/catalogs" / name if str(path).lower() == "auto" else Path(path)
    if not p.exists():
        if str(path).lower() == "auto":
            return None
        raise SystemExit(f"{p} not found")
    return p


def load_star_class(group: Path, path="auto") -> dict | None:
    """``{ID: (star_class, star_prob, star_reason)}`` or None."""
    p = _resolve(group, path, "star_class.ecsv")
    if p is None:
        return None
    t = Table.read(p, format="ascii.ecsv")
    return {int(i): (str(c), float(pr), str(r)) for i, c, pr, r in zip(t["ID"], t["star_class"], t["star_prob"], t["star_reason"])}


def add_star_columns(t: Table, sc: dict | None) -> np.ndarray:
    """Add ``star_class``, ``star_prob``, ``star_reason`` to ``t`` (in place); return the not-usable mask
    (star / artifact).  Without a classification: columns ``""`` / NaN and an all-False mask."""
    ids = np.asarray(t["ID"], int)
    if sc is None:
        return np.zeros(len(t), bool)
    v = [sc.get(int(i), ("", np.nan, "")) for i in ids]
    t["star_class"] = [x[0] for x in v]
    t["star_prob"] = np.array([x[1] for x in v], float)
    t["star_reason"] = [x[2] for x in v]
    return np.isin(np.asarray(t["star_class"]), NOT_USABLE)



STAR_DIPS_UM = (1.1395, 1.1775, 1.1975, 1.2825, 1.3125, 1.4875, 1.5035, 1.5755, 1.5895, 1.6745, 1.7105)


def _norm_spectrum(path, wave=None):
    """``(wave_um, f / running-median continuum - 1, err / continuum)`` of a 1-D product (boxcar total flux)."""
    from scipy.ndimage import median_filter

    if Path(path).exists():
        t = np.loadtxt(path)
        w, f, e = t[:, 0], t[:, 1], t[:, 2]
    else:                                    # 1-D run store (Parquet), as read_1d_spectrum
        from ..grism.extract1d import read_1d_spectrum as _read1d

        tt = _read1d(path)
        w, f, e = (np.asarray(tt[c], float) for c in tt.colnames[:3])
    if wave is not None and (len(w) != len(wave) or not np.allclose(w, wave)):
        f = np.interp(wave, w, f, left=np.nan, right=np.nan)
        e = np.interp(wave, w, e, left=np.nan, right=np.nan)
        w = wave
    cont = median_filter(np.nan_to_num(f), 61, mode="nearest")
    with np.errstate(all="ignore"):
        return w, f / cont - 1.0, e / np.abs(cont), float(np.nanmedian(cont))


def star_template(group: Path, cat: Table, n_max: int = 500, seed: int = 2):
    """The group's stellar absorption template: median continuum-normalised spectrum of bright point sources
    (17.5 < F146 < 20, flux_radius < 1.3 px) with a 1-D product.  ``(wave_um, template)`` or None."""
    d1 = group / "grism/extract1d"
    s = (np.asarray(cat["flux_radius"], float) < 1.3) & (np.asarray(cat["mag_ab"], float) > 17.5) & (np.asarray(cat["mag_ab"], float) < 20)
    ids = np.asarray(cat["ID"])[s]
    files = [d1 / f"spec_1d_{group.name}_GRISM_ID{int(i)}_comb.dat" for i in ids]
    files = [f for f in files if exists_1d(f)]
    if len(files) < 30:
        return None
    rng = np.random.default_rng(seed)
    files = [files[i] for i in rng.choice(len(files), min(n_max, len(files)), replace=False)]
    st = store_1d(d1)
    if st is not None:                       # 1-D run store: read in part / row order (median: order-independent)
        loc = st._scan()
        files.sort(key=lambda f: (str(loc.get(f.name, ("", 0))[0]), loc.get(f.name, ("", 0))[1]))
    wave, rows = None, []
    for f in files:
        w, y, _, c = _norm_spectrum(f, wave)
        if wave is None:
            wave = w
        if c > 0:
            rows.append(y)
    return wave, np.nan_to_num(np.nanmedian(np.array(rows), axis=0))


def star_veto(group: Path, t: Table, r50_max: float = 1.35, mag_max: float = 21.5, amp_min: float = 0.5,
              sig_min: float = 5.0, tmpl_mag_max: float = 23.0, star_class="auto", template_fn=None):
    """Adds ``star_amp``, ``star_sig`` and ``star_flag`` to ``t`` (see the module docstring); returns the flag."""
    cat = Table.read(group / "imaging/catalogs/direct_catalog.ecsv", format="ascii.ecsv")
    crow = {int(i): k for k, i in enumerate(cat["ID"])}
    k = [crow.get(int(i), -1) for i in t["ID"]]
    r50 = np.array([float(cat["flux_radius"][j]) if j >= 0 else np.nan for j in k])
    mag = np.array([float(cat["mag_ab"][j]) if j >= 0 else np.nan for j in k])
    amp, sig = np.full(len(t), np.nan), np.full(len(t), np.nan)
    tm = (template_fn or star_template)(group, cat)
    if tm is not None:
        wave, tpl = tm
        near = np.zeros(len(wave), bool)
        for d in STAR_DIPS_UM:
            near |= np.abs(wave - d) < 0.008
        order = range(len(t))
        st = store_1d(group / "grism/extract1d")
        if st is not None:                   # 1-D run store: visit rows in part / row order (each part decoded once)
            loc = st._scan()
            order = sorted(order, key=lambda j: (str(loc.get(str(t["file"][j]), ("", 0))[0]), loc.get(str(t["file"][j]), ("", 0))[1]))
        for i in order:
            r = t[i]
            if not (mag[i] < tmpl_mag_max):
                continue
            try:
                _, y, ey, _ = _norm_spectrum(group / "grism/extract1d" / str(r["file"]), wave)
            except Exception:  # noqa: BLE001
                continue
            m = near & np.isfinite(y) & np.isfinite(ey) & (ey > 0) & (wave > 1.0) & (wave < 1.85)
            m &= np.abs(wave - float(r["center_A"]) / 1e4) > 0.01
            if m.sum() < 20:
                continue
            W = 1.0 / ey[m] ** 2
            a = np.sum(W * tpl[m] * y[m]) / np.sum(W * tpl[m] ** 2)
            ae = 1.0 / np.sqrt(np.sum(W * tpl[m] ** 2))
            chi = np.sum(W * (y[m] - a * tpl[m]) ** 2) / (m.sum() - 1)
            amp[i], sig[i] = a, a / (ae * np.sqrt(max(chi, 1.0)))
    flag = ((r50 < r50_max) & (mag < mag_max)) | ((sig > sig_min) & (amp > amp_min))
    t["star_amp"], t["star_sig"] = amp, sig
    t.meta["star_veto"] = (f"star_flag: flux_radius < {r50_max} px and F146 < {mag_max}, or stellar-template amplitude > {amp_min} "
                           f"at > {sig_min} sigma (romanxyz.post.emitters.star_veto; template from the group's bright point sources)")
    sc = load_star_class(group, star_class)
    if sc is not None:
        # the source classification (imaging/catalogs/star_class.ecsv): star / artifact are vetoed; "uncertain"
        # (stellar-looking but with a real line, a QSO / NIRSpec redshift, or in the broad_line / cbe lists) is kept and
        # flagged even if the rule above fires (point-like AGN); the rule above still vetoes the rest
        t["star_flag_rule"] = flag
        notuse = add_star_columns(t, sc)
        flag = notuse | (flag & (np.asarray(t["star_class"]) != "uncertain"))
        t.meta["star_veto"] += ("; with imaging/catalogs/star_class.ecsv: star_flag = star_class in (star, artifact) or (the rule "
                                "and star_class != uncertain); uncertain rows are kept (star_class column)")
    t["star_flag"] = flag
    return flag


def apply_star_veto(group: Path, t: Table, out: Path, keep: bool = False, star_class="auto", template_fn=None, log=print) -> Table:
    flag = star_veto(group, t, star_class=star_class, template_fn=template_fn)
    stars = t[flag]
    stars.write(out.with_name(out.stem + "_stars.ecsv"), format="ascii.ecsv", overwrite=True)
    log(f"star veto: {int(flag.sum())} of {len(t)} flagged as stars -> {out.with_name(out.stem + '_stars.ecsv')}"
          + (" (kept, flagged)" if keep else " (removed)"))
    return t if keep else t[~flag]


def exposure_snr(path: Path, center_A: float):
    """S/N and flux of the line in each exposure's 2-D cutout (5 x 5 px about the line, contamination removed):
    ``SPEC2D-k - CONTAM2D-k``, or ``LINE2D-k`` (continuum-filtered) for compact sources, which keep no
    per-exposure SPEC2D (the 2-D product policy)."""

    out = []
    with open_2d(path) as h:
        compact = not h[0].header.get("EXTENDED", True)      # compact products keep no SPEC2D-k (do not look it up)
        for k in range(frame_count(h)):
            wave_hdu = frame_hdu(h, "WAVE", k)
            if wave_hdu is None:
                break
            wave = np.asarray(wave_hdu.data["wavelength"], float) * 1e4
            if not (wave.min() < center_A < wave.max()):
                continue
            spec = None if compact else frame_hdu(h, "SPEC2D", k)
            plane = spec if spec is not None else frame_hdu(h, "LINE2D", k)
            wht = frame_hdu(h, "WHT2D", k)
            if plane is None or wht is None:
                continue
            j = int(np.argmin(np.abs(wave - center_A)))
            s = np.asarray(plane.data, float)
            cont_hdu = frame_hdu(h, "CONTAM2D", k) if spec is not None else None
            c = np.asarray(cont_hdu.data, float) if cont_hdu is not None else 0.0
            w = np.asarray(wht.data, float)
            mid = s.shape[0] // 2
            sl = (slice(mid - 2, mid + 3), slice(max(j - 2, 0), j + 3))
            # line over the local continuum: the same rows 8-20 px either side along the dispersion
            side = np.r_[max(j - 20, 0):max(j - 8, 0), j + 9:j + 21]
            side = side[side < s.shape[1]]
            cont = np.nanmedian((s - c)[sl[0]][:, side], axis=1, keepdims=True) if side.size else 0.0
            box = (s - c)[sl] - cont
            var = np.where(w[sl] > 0, 1.0 / w[sl], np.nan)
            f, e = np.nansum(box), np.sqrt(np.nansum(var))
            out.append((f, e))
    return out


EXP_SYS_FRAC = 0.15   # systematic floor of the per-exposure flux, as a fraction of the mean (consistency tests only)


def exposure_test(ex, exp_snr: float, max_each: int = 4, sys_frac: float = EXP_SYS_FRAC):
    """``(passes, n_exp, statistic)``: every exposure (few exposures) or two interleaved halves (many).

    The S/N tests use the statistical errors; the consistency tests (3 sigma from the mean, reduced chi^2) add
    ``sys_frac`` x |mean| in quadrature.  Without it bright lines fail on exposure-to-exposure scatter that the
    weight maps do not carry (correlated resampled pixels, roll-dependent extraction): on flight data the excess
    scatter of S/N 10-80 lines is 12-15 % of the flux, and with no floor the pass rate fell from 0.5 at S/N 10-15 to
    0.14 at S/N 80-150 (0.53-0.65 with the floor)."""

    if not ex:
        return False, 0, np.nan
    f = np.array([v[0] for v in ex], float)
    e = np.array([v[1] for v in ex], float)
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0)
    f, e = f[ok], e[ok]
    if f.size == 0:
        return False, 0, np.nan
    w = 1.0 / e ** 2
    mean = np.sum(f * w) / np.sum(w)
    es = np.sqrt(e ** 2 + (sys_frac * abs(mean)) ** 2)          # consistency errors (systematic floor)
    ws = 1.0 / es ** 2
    if f.size <= max_each:
        snr = f / e
        return bool(np.all(snr >= exp_snr) and np.max(np.abs(f - mean) / es) < 3.0), int(f.size), float(np.min(snr))
    halves = [np.sum(f[h] * w[h]) / np.sqrt(np.sum(w[h])) for h in (slice(0, None, 2), slice(1, None, 2))]
    mean_s = np.sum(f * ws) / np.sum(ws)
    chi2r = float(np.sum((f - mean_s) ** 2 * ws) / max(f.size - 1, 1))
    return bool(min(halves) >= exp_snr and chi2r < 3.0), int(f.size), float(min(halves))


def _check_one(task):
    group, file, center_A, z, exp_snr, max_each, pair_snr = task
    path = group / "grism/extract2d" / str(file).replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")
    if not exists_2d(path):
        return False, 0, np.nan, np.nan, np.nan, False
    passes, n_exp, stat = exposure_test(exposure_snr(path, center_A), exp_snr, max_each)
    if not passes:
        return False, n_exp, stat, np.nan, np.nan, False
    w, f, e, _, _, cov = read_1d_spectrum(group / "grism/extract1d" / str(file))
    snr = {k: _snr_at(w, f, e, LINES[k] * (1 + z), cov=cov) for k in ("[OIII]5008", "Halpha")}
    pair = all(np.isfinite(v) and v >= pair_snr for v in snr.values()) and \
        all(exposure_test(exposure_snr(path, LINES[k] * (1 + z)), exp_snr, max_each)[0] for k in snr)
    return True, n_exp, stat, snr["[OIII]5008"], snr["Halpha"], bool(pair)

#: Defaults of the robust selection (config ``post.emitters``; ``scripts/select_emitters.py`` options).
EMITTER_DEFAULTS = {"enabled": True, "snr": 10.0, "max_contam": 0.2, "exp_snr": 3.0, "max_each": 4, "fwhm": (15.0, 250.0),
                    "pair_snr": 5.0, "ontrace": True, "ignore_roll_check": False, "star_class": "auto", "keep_stars": False,
                    "tilt": True}


def star_flags_table(group: Path, out: Path | None = None, star_class="auto", template_fn=None, log=print) -> Table:
    """``<group>/star_flags.ecsv``: :func:`star_veto` of every line-search source (rank 1)."""

    group = Path(group)
    t = best_per_source(Table.read(group / "grism/line_search/line_candidates.ecsv", format="ascii.ecsv"))
    star_veto(group, t, star_class=star_class, template_fn=template_fn)
    keep = ["ID", "z", "anchor", "center_A", "snr", "star_amp", "star_sig", "star_flag", "star_flag_rule", "star_class", "star_prob"]
    st = t[[c for c in keep if c in t.colnames]]
    out = Path(out) if out is not None else group / "star_flags.ecsv"
    st.write(out, format="ascii.ecsv", overwrite=True)
    log(f"star flags: {int(np.sum(st['star_flag']))} of {len(st)} line-search sources -> {out}")
    return st


def select_robust(group: Path, cfg: dict | None = None, out: Path | None = None, zbest=None, strict_roll=None,
                  n_workers: int = 8, template_fn=None, log=print) -> Table:
    """The robust emitters of a group (module docstring), written to ``out`` (default ``<group>/emitters_robust.ecsv``;
    the vetoed stars to ``<out stem>_stars.ecsv``).  ``cfg``: :data:`EMITTER_DEFAULTS` keys; ``strict_roll``: a table
    whose IDs set the ``strict_roll`` column; ``template_fn(group, catalog)``: the stellar template (default
    :func:`star_template` of this group)."""

    from concurrent.futures import ProcessPoolExecutor

    group = Path(group)
    c = {**EMITTER_DEFAULTS, **(cfg or {})}
    out = Path(out) if out is not None else group / "emitters_robust.ecsv"
    t = best_per_source(Table.read(group / "grism/line_search/line_candidates.ecsv", format="ascii.ecsv"))
    clean = np.asarray(t["clean"], bool)
    if c["ignore_roll_check"]:
        clean = (np.nan_to_num(np.asarray(t["contam_frac"], float), nan=1.0) < 0.3) & (np.asarray(t["fwhm_A"], float) < 100.0)
        if "order0" in t.colnames:
            clean &= ~np.asarray(t["order0"], bool)
        if "contam_edge" in t.colnames:
            clean &= ~np.asarray(t["contam_edge"], bool)
    lo, hi = c["fwhm"]
    sel = (clean & (t["snr"] >= float(c["snr"])) & (t["contam_frac"] <= float(c["max_contam"]))
           & (t["fwhm_A"] >= float(lo)) & (t["fwhm_A"] <= float(hi)))
    on = ontrace_mask(t, bool(c["ontrace"]))
    n_off = int(np.sum(sel & ~on))
    sel &= on
    t = t[sel]
    # the adopted redshift (z_best) labels the line; the line-search z / anchor stay in z_ls / anchor_ls
    apply_zbest(t, load_zbest(group, zbest))
    tasks = [(group, str(r["file"]), float(r["center_A"]), float(r["z"]), float(c["exp_snr"]), int(c["max_each"]),
              float(c["pair_snr"])) for r in t]
    if n_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max(1, n_workers), initializer=worker_pool_initializer, mp_context=pool_context()) as ex:
            res = list(ex.map(_check_one, tasks, chunksize=8))
    else:
        res = [_check_one(task) for task in tasks]
    t["n_exp"] = [r[1] for r in res]
    t["min_exp_snr"] = [r[2] for r in res]
    t["snr_oiii5008"] = [r[3] for r in res]
    t["snr_halpha"] = [r[4] for r in res]
    t["oiii_halpha"] = [r[5] for r in res]
    log(f"{len(t)} candidates after the 1-D cuts{' (roll check ignored)' if c['ignore_roll_check'] else ''}"
        + (f" and on the trace ({n_off} off the trace removed)" if c["ontrace"] else ""))
    t = t[np.array([r[0] for r in res], bool)] if len(t) else t
    t.sort(["oiii_halpha", "snr"], reverse=True)
    t.meta["selection"] = (f"romanxyz.post.emitters.select_robust{' (roll check ignored)' if c['ignore_roll_check'] else ''}"
                           f"{' (line_ontrace not required)' if not c['ontrace'] else ' (line_ontrace required)'}")
    if strict_roll:
        strict = set(int(i) for i in Table.read(strict_roll, format="ascii.ecsv")["ID"])
        t["strict_roll"] = np.array([int(i) in strict for i in t["ID"]], bool)
        t.meta["selection"] += f"; strict_roll: also passes the per-roll check ({Path(strict_roll).name})"
    t = apply_star_veto(group, t, out, keep=bool(c["keep_stars"]), star_class=c["star_class"], template_fn=template_fn, log=log)
    if c["tilt"] and len(t):
        add_tilt_flags(group, t, n_workers=n_workers)
    t.write(out, format="ascii.ecsv", overwrite=True)
    log(f"{len(t)} robust emitters ({int(np.sum(t['oiii_halpha']))} with [OIII]5008 + Halpha) -> {out}")
    return t


# ---------------------------------------------------------------------------------------------------- tilted lines
TILT_COLS = ("tilt_nrow", "tilt_slope", "tilt_snr", "tilt_wratio")


def _rms_width(img, x):
    img = np.clip(np.nan_to_num(img), 0, None)
    tot = img.sum()
    if tot <= 0:
        return np.nan
    xm = (img * x).sum() / tot
    return float(np.sqrt((img * (x - xm) ** 2).sum() / tot))


def line_tilt(L, W, j0: int, hw: int, stamp=None) -> dict:
    """Tilt metrics of the line at column ``j0`` (+- ``hw``) of a continuum-filtered 2-D plane ``L`` (weights ``W``)."""

    out = dict(tilt_nrow=0, tilt_slope=np.nan, tilt_snr=np.nan, tilt_wratio=np.nan)
    a, b = max(j0 - hw, 0), min(j0 + hw + 1, L.shape[1])
    if b - a < 3:
        return out
    s = np.nan_to_num(np.asarray(L, float)[:, a:b])
    w = np.asarray(W, float)[:, a:b]
    var = np.where(w > 0, 1.0 / np.where(w > 0, w, 1.0), 0.0)
    F, E = s.sum(1), np.sqrt(var.sum(1))
    det = np.where(E > 0, F / np.maximum(E, 1e-30), 0.0) >= 3
    x = np.arange(a, b, dtype=float)
    pos = np.clip(s, 0, None)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (pos * x).sum(1) / pos.sum(1)
        ce = np.sqrt((var * (x - c[:, None]) ** 2).sum(1)) / np.maximum(pos.sum(1), 1e-30)
    out["tilt_nrow"] = int(det.sum())
    rows = np.flatnonzero(det & np.isfinite(c) & (ce > 0))
    if rows.size >= 4:
        wt = 1.0 / np.maximum(ce[rows], 0.1) ** 2
        A = np.vstack([rows - rows.mean(), np.ones(rows.size)]).T
        cov = np.linalg.inv(A.T @ (A * wt[:, None]))
        p = cov @ (A.T @ (wt * c[rows]))
        out["tilt_slope"], out["tilt_snr"] = float(p[0]), float(abs(p[0]) / np.sqrt(cov[0, 0]))
    if det.any() and stamp is not None:
        dw = _rms_width(np.asarray(stamp, float), np.arange(np.shape(stamp)[1], dtype=float))
        out["tilt_wratio"] = _rms_width(s[det], x) / dw if dw and np.isfinite(dw) else np.nan
    return out


def tilted(t) -> np.ndarray:
    return ((np.asarray(t["tilt_nrow"]) >= 15) & (np.nan_to_num(np.asarray(t["tilt_snr"], float)) > 5)
            & (np.abs(np.nan_to_num(np.asarray(t["tilt_slope"], float))) > 0.3)
            & (np.nan_to_num(np.asarray(t["tilt_wratio"], float)) > 1.5))


def _tilt_measure(task):
    sid, cA, path, center_A, fwhm_A = task
    res = {"ID": sid, "cA": cA}
    try:
        with open_2d(path) as h:
            hd = h["LINE2D"].header
            j0 = int(round((center_A / 1e4 - hd["WAVE_1"]) / hd["D_WAVE"]))
            hw = int(np.clip(np.ceil(1.5 * (fwhm_A if np.isfinite(fwhm_A) else 30.0) / (hd["D_WAVE"] * 1e4)), 3, 15))
            try:
                stamp = np.nansum(np.asarray(h["ALIGNROLL_F146"].data, float), 0)
            except KeyError:
                stamp = None
            res.update(line_tilt(h["LINE2D"].data, h["WHT2D"].data, j0, hw, stamp))
    except (OSError, KeyError, ValueError):
        pass
    return res


def add_tilt_flags(group: Path, t: Table, n_workers: int = 8) -> Table:
    """Add :data:`TILT_COLS` and ``tilted_line`` (a flag, not a cut) to a table of lines (``ID``, ``file``, ``center_A``,
    ``fwhm_A``), in place."""

    group = Path(group)
    tasks = [(int(r["ID"]), int(round(float(r["center_A"]))),
              str(group / "grism/extract2d" / str(r["file"]).replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")),
              float(r["center_A"]), float(r["fwhm_A"]) if "fwhm_A" in t.colnames else np.nan) for r in t]
    if n_workers > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(n_workers, initializer=worker_pool_initializer, mp_context=pool_context()) as ex:
            res = list(ex.map(_tilt_measure, tasks, chunksize=16))
    else:
        res = [_tilt_measure(task) for task in tasks]
    for col in TILT_COLS:
        t[col] = [r.get(col, 0 if col == "tilt_nrow" else np.nan) for r in res]
    t["tilted_line"] = tilted(t)
    t.meta["tilted_line"] = ("flag, not a cut: broad tilted band over >= 15 rows, > 1.5x the direct image's width "
                             "(grism streak); romanxyz.post.emitters.add_tilt_flags")
    return t

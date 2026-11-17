"""Quick-look science candidates for VI (four lists), from one reduced group.

    pixi run python scripts/quicklook_candidates.py <output_root>/<group> --out <dir> [--highz-group <forced group>]
        [--nexus <spectroscopic-redshift catalogue .ecsv>] [--n-workers 16]

1. ``broad_line``: intrinsic FWHM 1000-5000 km/s (line-spread function and source size removed,
   products.science.intrinsic_fwhm_kms), compact (r50 <= 3 px), S/N >= 15, contamination <= 0.2, not on scattered
   light or a bright source's order 0, the line on its own continuum (observed EW 30-1500 A), line-shaped and on
   the trace, confirmed in two interleaved halves of the exposures (select_emitters.exposure_test), and not shaped
   like a zeroth order;
2. ``multi_line``: robust emitters (emitters_robust.ecsv) with [OIII]5008 + Halpha, each line S/N >= 5 in the 1-D
   spectrum and in both halves of the exposures (the line search's own partner count, at S/N 2, is only a hint;
   [OII] + [OIII] pairs at z > 2 are in ``highz_forced``);
3. ``kinematic`` ("everything usable for KL": the KL pipeline forward-models the 2-D spectra, so cuts
   that only reject false lines in simple 1-D analyses -- the robust FWHM < 100 A, contamination < 0.2-0.3 and the
   exposure-consistency chi^2 -- are not applied; they removed most bright, extended, rotation-broadened galaxies):
   the line search's rank-1 line of every source (not the robust sample), anchored on Halpha or [OIII]5008, on the
   source's trace, not a star (``<group>/star_flags.ecsv``; and not classified star / artifact in
   ``<group>/imaging/catalogs/star_class.ecsv`` when present, ``--star-class``), not on a zeroth-order image, not on a contamination-model
   edge, F146 >= 17 and not saturated, extended (r50 >= 2.0 px; PSF r50 ~1.2 px), line S/N >= 15 in the line search or
   in the Halpha matched filter (``<group>/stats/halpha_snr_by_roll.ecsv`` snr_all), contamination share of the
   continuum <= 0.5; a line flagged on scattered light (bright-star halo / ghost DQ pixels in any exposure) is kept
   only if the exposures free of those pixels detect it at S/N >= 5 or it is a robust emitter (otherwise vetoed: the
   halo / ghost structure is broad and broadband, so it also fakes partner lines); and a line that only some exposures show is vetoed as an artefact (``exp_artefact``: reduced
   chi^2 of the per-exposure fluxes > 25 and their rms > the mean exposure flux, ``exp_scatter`` > 1 -- unlike the
   robust chi^2 < 3 this does not grow with S/N; ``--no-artefact-veto`` keeps them flagged).  Vetoed rows go to
   ``kinematic_vetoed.ecsv``.  Each object carries the flags
   a user may cut on (``robust``, ``strict_roll``, ``in_v02_list``, ``z_grade``, ``zflag``, ``fwhm_A``,
   ``contam_frac``, ``exp_chi2r``, ``split_snr``, ...; see the table meta); ranked by S/N x r50.
   ``--kinematic-selection v02`` writes the earlier (v0.2) robust-based list instead (robust emitters, r50 >= 2.5 px, S/N >= 20,
   contamination <= 0.1, mag >= 17);
4. ``highz_forced``: the forced extraction of z >= 2.5 sources of a spectroscopic-redshift catalogue (``--nexus``,
   ``--highz-group``): S/N at every line of the spectroscopic redshift inside 1.0-1.9 um (Lya, CIV, HeII, CIII], MgII,
   [OII], Hbeta, [OIII]); all z > 4 kept, others
   when a line has S/N >= 3; a line on a sharp edge of the contamination model (a neighbour's trace starting or
   ending) or under a contamination > 3x its peak is flagged "[contam edge]" and not used as the anchor.

Every list built from the line search requires the line on the source's trace (``line_ontrace``,
romanxyz.grism.line_search.line_trace_alignment; robust emitters carry it from select_emitters); ``--no-ontrace``
switches that off.  The roll check is not used (a per-SCA roll grouping can make fake rolls).  Writes ``<list>.ecsv`` with ID, z,
category, family, anchor, anchor_snr, a short ``why``, and the 1-D / 2-D file paths; prints counts only.

Redshifts: ``z`` is the adopted z_best (``<group>/post/redshifts_best.ecsv``, romanxyz.post.zbest; ``--zbest``) and
``anchor`` the line-search line re-identified at it; the line-search values are kept in ``z_ls`` / ``anchor_ls``, with
``z_best_src``, ``z_grade``, ``p_cal`` and ``z_conflict`` as flags (nothing is cut on them).
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
from select_emitters import exposure_test  # noqa: E402

from romanxyz.grism.line_search import LINES, _snr_at, best_per_source, ontrace_mask, read_1d_spectrum  # noqa: E402
from romanxyz.products import emitters as E  # noqa: E402
from romanxyz.products.science import intrinsic_fwhm_kms  # noqa: E402
from romanxyz.post.zbest import apply_zbest, load_zbest  # noqa: E402

FAMILY = {"Halpha": "Halpha", "[OIII]5008": "[OIII]+Hbeta", "Hbeta": "[OIII]+Hbeta", "[OII]3728": "[OII]",
          "[SIII]9533": "[SIII]/HeI/Paschen", "[SIII]9071": "[SIII]/HeI/Paschen", "HeI10833": "[SIII]/HeI/Paschen",
          "Pagamma": "[SIII]/HeI/Paschen", "Pabeta": "[SIII]/HeI/Paschen", "Paalpha": "[SIII]/HeI/Paschen"}
HIGHZ_LINES = {"Lya": 1215.67, "CIV": 1549.48, "HeII1640": 1640.42, "CIII]": 1908.73, "MgII": 2799.12, "[OII]": 3728.48,
               "Hbeta": 4862.69, "[OIII]": 5008.24}


def best_rows(group: Path, zbest: Path | None = None) -> Table:
    """One row per source: the line search's rank-1 candidate (the highest score in tables without ``rank``), with the
    adopted redshift (``z`` = z_best, ``anchor`` = the line at z_best; line-search values in z_ls / anchor_ls;
    romanxyz.post.zbest.apply_zbest)."""

    t = best_per_source(Table.read(group / "grism/line_search/line_candidates.ecsv", format="ascii.ecsv"))
    return apply_zbest(t, load_zbest(group, zbest))


def _paths(group, file1d):
    p1 = group / "grism/extract1d" / str(file1d)
    p2 = group / "grism/extract2d" / str(file1d).replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")
    return str(p1), str(p2)


def _broad_check(task):
    group, r = task
    p2 = Path(_paths(group, r["file"])[1])
    try:
        with fits.open(p2, memmap=True, lazy_load_hdus=True) as h:
            ex = E.exposure_line_flux(h, float(r["center_A"]))
            shape = E.line_shape(h, float(r["center_A"]), r50_pix=float(r["flux_radius"]), fwhm_A=float(r["fwhm_A"]), max_outer=0.3)
            off, snr2d = E.line_on_trace(h, float(r["center_A"]))
    except Exception:  # noqa: BLE001
        return False
    return bool(shape and np.isfinite(off) and abs(off) <= 1.0 and snr2d >= 10.0 and exposure_test(ex, 3.0)[0])


def broad_line(group: Path, best: Table, n_workers: int, ontrace: bool = True, star_class: dict | None = None) -> Table:
    import source_class as SC
    t = best[ontrace_mask(best, ontrace)]
    notuse = SC.add_star_columns(t, star_class)       # classified stars / artefacts (QSO / LRD / AGN are never "star")
    if notuse.any():
        print(f"broad_line: {int(notuse.sum())} classified star / artifact sources removed before the cuts")
    t = t[~notuse]
    r50 = np.nan_to_num(np.asarray(t["flux_radius"], float))
    t["fwhm_kms"] = intrinsic_fwhm_kms(t["fwhm_A"], t["center_A"], r50)
    v = np.nan_to_num(np.asarray(t["fwhm_kms"], float))
    sel = (t["snr"] >= 15) & (v >= 1000) & (v <= 5000) & (np.nan_to_num(np.asarray(t["contam_frac"], float), nan=1.0) <= 0.2) \
        & ~np.asarray(t["scattered_light"], bool) & ~np.asarray(t["order0"], bool) & (r50 <= 3.0)
    t = t[sel]
    t["ew_obs_A"] = [E.equivalent_width(group, r) for r in t]
    t = t[(np.asarray(t["ew_obs_A"], float) >= 30) & (np.asarray(t["ew_obs_A"], float) <= 1500)]
    t["line_band_ratio"] = [E.asymmetry_and_band_ratio(group, r)[1] for r in t]
    t = t[~(np.asarray(t["line_band_ratio"], float) > 0.8)]
    with ProcessPoolExecutor(n_workers) as ex:
        keep = list(ex.map(_broad_check, [(group, r) for r in t], chunksize=4))
    t = t[np.array(keep, bool)] if len(t) else t
    if len(t):
        template = E.order0_template(group, best)
        t["order0_dchi2"] = [E.order0_dchi2(group, r, template) for r in t]
        t = t[~(np.nan_to_num(np.asarray(t["order0_dchi2"], float), nan=-1.0) > 25.0)]
    t["why"] = [f"intrinsic FWHM {r['fwhm_kms']:.0f} km/s, S/N {r['snr']:.0f}, EW_obs {r['ew_obs_A']:.0f} A" for r in t]
    t.sort("snr", reverse=True)
    return t


#: kinematic list: lines that confirm the anchor's redshift (independent of it at G150 resolution: [NII] and
#: [OIII]4960 blend with Halpha / [OIII]5008 for extended sources and are not counted)
_LOWZ = ("[SIII]9071", "[SIII]9533", "HeI10833", "Pagamma", "[FeII]12570", "Pabeta", "[FeII]16440")
KIN_PARTNERS = {"Halpha": ("[SII]6718", "[SII]6733", "[OIII]5008", "Hbeta", "[SIII]9071", "[SIII]9533"),
                "[OIII]5008": ("Hbeta", "[OII]3728", "Halpha", "[NeIII]3870", "Hgamma"),
                # z < 0.8 (z_best): the near-IR lines ([SIII]9533 and Paepsilon, HeI10833 and Pagamma blend: not counted)
                **{a: tuple(q for q in _LOWZ + ("Halpha",) if q != a and {a, q} not in ({"HeI10833", "Pagamma"},))
                   for a in ("[SIII]9533", "[SIII]9071", "HeI10833", "Pagamma", "Pabeta")}}
KIN_REST = {**LINES, "[SIII]9071": 9071.1, "[SIII]9533": 9533.2}
#: kinematic list: the line-search line must be one of these, at the line-search z (the v0.2 rule) or at z_best
KIN_ANCHORS = ("Halpha", "[OIII]5008", "[SIII]9533", "[SIII]9071", "HeI10833", "Pagamma", "Pabeta")
KIN_PARTNER_SNR = 3.0
#: texp_pa84 / texp_pa91 split the exposure time between two roll directions: rows at a position angle (ROWPA) below /
#: above a split, by default the midpoint of the largest gap between the group's ROWPA values (:func:`rowpa_split`;
#: ``--rowpa-split`` fixes it).  A gap smaller than this (deg) is not a second roll: everything goes to texp_pa84.
KIN_ROWPA_MIN_GAP = 2.0
KIN_CLEAN_SNR = 5.0              # a scattered-light-flagged line must reach this S/N in the unflagged exposures
KIN_ART_CHI2, KIN_ART_SCATTER = 25.0, 1.0   # exposure-artefact veto: exp_chi2r above and exp_scatter above


def rowpa_split(rowpa, min_gap: float = KIN_ROWPA_MIN_GAP) -> float:
    """The ROWPA (deg, 0-180) separating two roll directions: the midpoint of the largest gap between the sorted finite
    values; ``inf`` (one direction) when there are fewer than two values or no gap reaches ``min_gap``."""

    v = np.unique(np.asarray([x for x in rowpa if np.isfinite(x)], float))
    if v.size < 2:
        return np.inf
    gaps = np.diff(v)
    i = int(np.argmax(gaps))
    return float(0.5 * (v[i] + v[i + 1])) if gaps[i] >= min_gap else np.inf


def z_grade(p_best, contam):
    """Line-ID redshift grade: A p_best >= 0.8, B >= 0.5, both with contam <= 0.3; C."""

    if not np.isfinite(p_best):
        return "C"
    if p_best >= 0.8 and contam <= 0.3:
        return "A"
    if p_best >= 0.5 and contam <= 0.3:
        return "B"
    return "C"


def exptime_map(group: Path) -> dict:
    """{grism file stem: exposure time [s]} from ``<group>/../group_manifests/<group>.ecsv`` (empty if absent)."""

    p = group.parent / "group_manifests" / f"{group.name}.ecsv"
    if not p.exists():
        return {}
    m = Table.read(p, format="ascii.ecsv")
    m = m[np.asarray(m["kind"]) == "grism"]
    return {str(n).replace(".asdf", ""): float(e) for n, e in zip(m["filename"], m["exptime"])}


def _kin_check(task):
    """Per-exposure line measurements of one kinematic candidate: the 5 x 5 px line flux of each exposure that covers
    the line (select_emitters.exposure_snr), whether the line box touches scattered-light DQ pixels, the exposure
    time per dispersion direction, and the partner lines' S/N in the 1-D spectrum at the anchor's redshift."""

    from romanxyz.grism.background import SCATTERED_LIGHT
    from romanxyz.grism.extract2d import frame_count, frame_hdu

    group, file1d, center, z, anchor, texp = task
    p1, p2 = _paths(group, file1d)
    out = {"n_exp": 0, "split_snr": np.nan, "exp_chi2r": np.nan, "box_snr": np.nan, "exp_scatter": np.nan, "n_exp_scat": 0, "clean_snr": np.nan,
           "texp_pa84": 0.0, "texp_pa91": 0.0, "partners_conf": "", "n_partner": 0, "pa_texp": []}
    try:
        w, f, e, _, _, cov = read_1d_spectrum(Path(p1))
        conf = []
        for q in KIN_PARTNERS.get(anchor, ()):
            s = _snr_at(w, f, e, KIN_REST[q] * (1 + z), cov=cov)
            if np.isfinite(s) and s >= KIN_PARTNER_SNR:
                conf.append(f"{q}:{s:.1f}")
        out["partners_conf"], out["n_partner"] = ",".join(conf), len(conf)
        fl, er, scat = [], [], []
        with fits.open(p2, memmap=True, lazy_load_hdus=True) as h:
            compact = not h[0].header.get("EXTENDED", True)
            st = Table(h["STATS"].data) if "STATS" in h else None
            al = next((h[n].header for n in ("ALIGN_F146", "ALIGN_F158", "ALIGN_F106", "ALIGN_F184") if n in h), {})
            name = {int(i): str(n) for i, n in zip(st["index"], st["name"])} if st is not None else {}
            pad = {int(i): float(p) for i, p in zip(st["index"], st["pa_disp"])} if st is not None else {}
            for k in range(frame_count(h)):
                wh = frame_hdu(h, "WAVE", k)
                if wh is None:
                    break
                wave = np.asarray(wh.data["wavelength"], float) * 1e4
                if not (wave.min() < center < wave.max()):
                    continue
                j = int(np.argmin(np.abs(wave - center)))
                rowpa = float(al.get(f"ROWPA{k}", (pad.get(k, np.nan) - 88.0) % 180.0))
                t = float(texp.get(name.get(k, "").replace("_prep.fits", ""), np.nan))
                if np.isfinite(t):
                    out["pa_texp"].append((rowpa, t))       # split into texp_pa84 / texp_pa91 per group
                dq = frame_hdu(h, "DQ2D", k)
                hit = False
                if dq is not None:
                    d = np.asarray(dq.data).astype(np.int64)
                    mid = d.shape[0] // 2
                    hit = bool(np.any(d[mid - 3:mid + 4, max(j - 3, 0):j + 4] & SCATTERED_LIGHT))
                spec = None if compact else frame_hdu(h, "SPEC2D", k)
                plane = spec if spec is not None else frame_hdu(h, "LINE2D", k)
                wht = frame_hdu(h, "WHT2D", k)
                if plane is None or wht is None:
                    continue
                s = np.asarray(plane.data, float)
                ch = frame_hdu(h, "CONTAM2D", k) if spec is not None else None
                c = np.asarray(ch.data, float) if ch is not None else 0.0
                ww = np.asarray(wht.data, float)
                mid = s.shape[0] // 2
                sl = (slice(mid - 2, mid + 3), slice(max(j - 2, 0), j + 3))
                side = np.r_[max(j - 20, 0):max(j - 8, 0), j + 9:j + 21]
                side = side[side < s.shape[1]]
                with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
                    __import__("warnings").simplefilter("ignore", RuntimeWarning)
                    cont = np.nanmedian((s - c)[sl[0]][:, side], axis=1, keepdims=True) if side.size else 0.0
                    var = np.where(ww[sl] > 0, 1.0 / ww[sl], np.nan)
                    fl.append(np.nansum((s - c)[sl] - cont))
                    er.append(np.sqrt(np.nansum(var)))
                scat.append(hit)
        fl, er, scat = np.array(fl, float), np.array(er, float), np.array(scat, bool)
        ok = np.isfinite(fl) & np.isfinite(er) & (er > 0)
        fl, er, scat = fl[ok], er[ok], scat[ok]
        out["n_exp"], out["n_exp_scat"] = int(fl.size), int(scat.sum())
        if fl.size:
            wt = 1.0 / er ** 2
            mean = np.sum(fl * wt) / np.sum(wt)
            out["exp_chi2r"] = float(np.sum((fl - mean) ** 2 * wt) / max(fl.size - 1, 1))
            out["box_snr"] = float(np.sum(fl * wt) / np.sqrt(np.sum(wt)))
            # exposure-to-exposure rms of the line flux in units of the mean exposure flux (chi^2 normalised by S/N^2):
            # ~0.2-0.5 for real lines at any S/N, > 1 for a feature that only some exposures show (artefact)
            if out["box_snr"] > 0:
                out["exp_scatter"] = float(np.sqrt(max(out["exp_chi2r"] - 1.0, 0.0) * fl.size) / out["box_snr"])
            if fl.size >= 2:
                out["split_snr"] = float(min(np.sum(fl[q] * wt[q]) / np.sqrt(np.sum(wt[q])) for q in (slice(0, None, 2), slice(1, None, 2))))
            g = ~scat
            if g.any():
                out["clean_snr"] = float(np.sum(fl[g] * wt[g]) / np.sqrt(np.sum(wt[g])))
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def kinematic_v02(rob: Table) -> Table:
    """The earlier (v0.2) kinematic list: robust emitters, r50 >= 2.5 px, Halpha or
    [OIII]5008, S/N >= 20, contamination <= 0.1, mag >= 17; ranked by S/N x r50."""

    k = rob[(np.asarray(rob["flux_radius"], float) >= 2.5) & np.isin(np.asarray(rob["anchor"]), ["Halpha", "[OIII]5008"])
            & (np.asarray(rob["snr"], float) >= 20) & (np.asarray(rob["contam_frac"], float) <= 0.1)
            & (np.asarray(rob["mag_ab"], float) >= 17.0)]          # bright stars' halos pass the size cut (mag 12.8, unflagged)
    k["rank_key"] = np.asarray(k["snr"], float) * np.asarray(k["flux_radius"], float)
    k.sort("rank_key", reverse=True)
    k["why"] = [f"r50 {r['flux_radius']:.1f} px, {r['anchor']} S/N {r['snr']:.0f}, contam {r['contam_frac']:.2f}" for r in k]
    return k


KIN_MIN_R50, KIN_MIN_SNR, KIN_MAX_CONTAM, KIN_MIN_MAG = 2.0, 15.0, 0.5, 17.0

KIN_COLUMNS = {
    "snr": "anchor-line S/N of the line search (1-D, combined spectrum)",
    "snr_all": "Halpha matched-filter S/N on the all-exposure LINE2D coadd (stats/halpha_snr_by_roll.ecsv; NaN: not an Halpha emitter there)",
    "contam_frac": "share of the continuum near the line that the contamination model attributes to neighbours",
    "fwhm_A": "line-search FWHM (A): includes the source size along the dispersion and rotation; not cut",
    "flux_radius": "F146 half-light radius r50 (px, 0.11\"; PSF ~1.2 px), as observed",
    "robust": "also in emitters_robust.ecsv (select_emitters.py --ignore-roll-check: FWHM, contamination, exposure chi^2 cuts)",
    "strict_roll": "robust and passes the per-roll check (emitters_robust_strictroll.ecsv)",
    "in_v02_list": "in the v0.2 kinematic list (robust, r50 >= 2.5 px, S/N >= 20, contam <= 0.1, mag >= 17)",
    "z": "adopted redshift z_best (romanxyz.post.zbest: line-ID modes x photo-z p(z) x magnitude-size prior, bonus for "
         "explaining the line-search line; the line-search z where the line ID has none); anchor: the line-search line at z",
    "z_ls": "line-search rank-1 redshift (the line read as anchor_ls); z_conflict: |z - z_ls| > 0.02 (1 + z_ls)",
    "z_best_src": "lineid (z_best from the line-ID modes) or line_search (no line-ID mode: z = z_ls)",
    "z_lineid": "post line-ID redshift without priors (romanxyz.post.lineid); p_best: posterior of z (z_best)",
    "z_grade": "A: p >= 0.8 & contam_frac <= 0.3; B: p >= 0.5 & contam_frac <= 0.3; C: rest (p = p_cal, the posterior "
               "calibrated on spectroscopic truth, else p_best; line_search fallback: C)",
    "snr_all": "Halpha matched-filter S/N on the all-exposure LINE2D coadd at the line-search line (stats/halpha_snr_by_roll.ecsv)",
    "partners_conf": f"partner lines at the anchor's z with S/N >= {KIN_PARTNER_SNR:g} in the 1-D spectrum (name:S/N); Halpha: "
                     "[SII] 6718/6733, [OIII]5008, Hbeta, [SIII] 9071/9533; [OIII]5008: Hbeta, [OII], Halpha, [NeIII], Hgamma "
                     "([NII] and [OIII]4960 blend with the anchor and are not counted)",
    "n_lines": "line search's partner count at S/N >= 2 ([NII] included): a hint only",
    "zflag": "redshift reliability: 2 = a confirming partner line at z (n_partner >= 1); 1 = no partner but z_grade A/B "
             "from the line ID; 0 = single-line redshift without that support (not dropped)",
    "exp_chi2r": "reduced chi^2 of the per-exposure 5x5-px line fluxes about their mean (grows as S/N^2 for bright lines; not cut)",
    "box_snr": "line S/N of the inverse-variance mean of the per-exposure 5x5-px fluxes",
    "exp_scatter": "exposure-to-exposure rms of those fluxes / mean exposure flux = sqrt((exp_chi2r - 1) n_exp) / box_snr "
                   "(~0.2-0.5 for real lines at any S/N); exp_artefact: exp_chi2r > 25 and exp_scatter > 1 (vetoed)",
    "split_snr": "line S/N in the weaker of two interleaved halves of the exposures (5x5 px box)",
    "n_exp": "exposures whose strip covers the line; n_exp_scat: of those, with scattered-light DQ pixels in the line box",
    "clean_snr": "line S/N in the exposures without scattered-light pixels at the line (5x5 px box)",
    "texp_pa84": "summed exposure time [s] of the exposures covering the line with rows at PA below the ROWPA split "
                 "(meta rowpa_split_deg; texp_pa91: at or above it)",
}


def kinematic_all(group: Path, best: Table, rob: Table, n_workers: int, ontrace: bool = True, dump: Path | None = None,
                  artefact_veto: bool = True, star_class: dict | None = None, star_flags: Path | None = None,
                  rowpa_split_deg: float | None = None) -> Table:
    """The kinematic list: everything usable for kinematic lensing (module docstring, item 3)."""

    G = group
    t = best[ontrace_mask(best, ontrace)]
    # a strong line for kinematics, as the line search read it or at the adopted z (z_best relabels, it never drops)
    al = np.asarray(t["anchor_ls"]) if "anchor_ls" in t.colnames else np.asarray(t["anchor"])
    t = t[np.isin(al, ["Halpha", "[OIII]5008"]) | np.isin(np.asarray(t["anchor"]), KIN_ANCHORS)]
    ids = np.asarray(t["ID"], int)
    sf = star_flags or G / "star_flags.ecsv"
    if not sf.exists():
        raise SystemExit(f"{sf} missing: run scripts/select_emitters.py {G} --star-table first")
    star = {int(r["ID"]): bool(r["star_flag"]) for r in Table.read(sf, format="ascii.ecsv")}
    cat = Table.read(G / "imaging/catalogs/direct_catalog.ecsv", format="ascii.ecsv")
    sat = {int(i): bool(s) for i, s in zip(cat["ID"], cat["saturated"])}
    mfp = G / "stats/halpha_snr_by_roll.ecsv"
    mf = {int(r["ID"]): float(r["snr_all"]) for r in Table.read(mfp, format="ascii.ecsv")} if mfp.exists() else {}
    t["snr_all"] = np.array([mf.get(i, np.nan) for i in ids], float)
    r50 = np.nan_to_num(np.asarray(t["flux_radius"], float))
    snr, snra = np.asarray(t["snr"], float), np.asarray(t["snr_all"], float)
    cf = np.nan_to_num(np.asarray(t["contam_frac"], float), nan=1.0)
    import source_class as SC
    notuse = SC.add_star_columns(t, star_class)        # star / artifact from imaging/catalogs/star_class.ecsv
    steps = [("not a star", ~np.array([star.get(i, False) for i in ids]) & ~notuse),
             ("not on an order-0 image", ~np.asarray(t["order0"], bool)),
             ("not on a contamination edge", ~np.asarray(t["contam_edge"], bool)),
             (f"F146 >= {KIN_MIN_MAG:g}, not saturated", (np.asarray(t["mag_ab"], float) >= KIN_MIN_MAG) & ~np.array([sat.get(i, False) for i in ids])),
             (f"r50 >= {KIN_MIN_R50:g} px", r50 >= KIN_MIN_R50),
             (f"S/N >= {KIN_MIN_SNR:g} (line search or matched filter)", (snr >= KIN_MIN_SNR) | (np.nan_to_num(snra) >= KIN_MIN_SNR)),
             (f"contam_frac <= {KIN_MAX_CONTAM:g}", cf <= KIN_MAX_CONTAM)]
    keep = np.ones(len(t), bool)
    print(f"kinematic: {len(t)} rank-1 lines (Halpha/[OIII]5008 in the line search, or {'/'.join(KIN_ANCHORS)} at z_best)"
          + (" on the trace" if ontrace else ""))
    for label, m in steps:
        keep &= m
        print(f"  + {label}: {int(keep.sum())}")
    t = t[keep]
    texp = exptime_map(G)
    tasks = [(G, str(r["file"]), float(r["center_A"]), float(r["z"]), str(r["anchor"]), texp) for r in t]
    with ProcessPoolExecutor(n_workers) as ex:
        res = list(ex.map(_kin_check, tasks, chunksize=4))
    split = rowpa_split([pa for r in res for pa, _ in r["pa_texp"]]) if rowpa_split_deg is None else float(rowpa_split_deg)
    for r in res:
        for pa, tt in r.pop("pa_texp"):
            r["texp_pa84" if pa < split else "texp_pa91"] += tt
    print(f"  ROWPA split: {split:.2f} deg" + (" (automatic)" if rowpa_split_deg is None else ""))
    for c in ("n_exp", "n_exp_scat", "split_snr", "exp_chi2r", "box_snr", "exp_scatter", "clean_snr", "texp_pa84", "texp_pa91", "partners_conf", "n_partner"):
        t[c] = [r[c] for r in res]
    errs = [(int(sid), r["error"]) for sid, r in zip(t["ID"], res) if "error" in r]
    if errs:
        print(f"  exposure check failed for {len(errs)}: {errs[:3]}")
    # annotations
    robd = {int(r["ID"]): r for r in rob}
    t["robust"] = np.array([int(i) in robd for i in t["ID"]], bool)
    t["strict_roll"] = np.array([bool(robd[int(i)]["strict_roll"]) if int(i) in robd and "strict_roll" in rob.colnames else False
                                 for i in t["ID"]], bool)
    v02 = set(int(i) for i in kinematic_v02(rob)["ID"])
    t["in_v02_list"] = np.array([int(i) in v02 for i in t["ID"]], bool)
    if "z_best_src" in t.colnames:
        # z = z_best (romanxyz.post.zbest): its grade (calibrated posterior and contamination) and posterior
        t["p_best"] = np.asarray(t["p_zbest"], float)
        ab = np.isin(np.asarray(t["z_grade"]), ["A", "B"]) & (np.asarray(t["z_best_src"]) == "lineid")
    else:
        post_p = G / "post/redshifts_lineid.ecsv"
        post = {int(r["ID"]): r for r in Table.read(post_p, format="ascii.ecsv")} if post_p.exists() else {}
        zl = np.array([float(post[int(i)]["z"]) if int(i) in post else np.nan for i in t["ID"]], float)
        pb = np.array([float(post[int(i)]["p_best"]) if int(i) in post else np.nan for i in t["ID"]], float)
        t["z_lineid"], t["p_best"] = zl, pb
        t["z_grade"] = [z_grade(p, c) for p, c in zip(pb, np.nan_to_num(np.asarray(t["contam_frac"], float), nan=0.0))]
        z = np.asarray(t["z"], float)
        ab = np.isin(np.asarray(t["z_grade"]), ["A", "B"]) & (np.abs(zl - z) / (1 + z) < 0.005)
    t["zflag"] = np.where(np.asarray(t["n_partner"]) >= 1, 2, np.where(ab, 1, 0)).astype(int)
    # scattered light (bright-star halo / ghost DQ pixels at the line in any exposure) is a false-line flag: keep such a
    # line only if the unflagged exposures detect it (clean_snr) or it is a robust emitter (narrow, exposure-consistent:
    # halo and ghost structure is broad).  A partner line does not rescue it: the halo is broadband and fakes partners.
    scat = np.asarray(t["scattered_light"], bool)
    cln = np.nan_to_num(np.asarray(t["clean_snr"], float)) >= KIN_CLEAN_SNR
    scat_ok = ~scat | cln | np.asarray(t["robust"], bool)
    print(f"  + scattered light: {int(scat.sum())} flagged, {int(np.sum(scat & ~scat_ok))} vetoed (S/N < {KIN_CLEAN_SNR:g} without the "
          f"flagged exposures, not robust; {int(np.sum(scat & ~cln & scat_ok))} kept as robust): {int(scat_ok.sum())}")
    # artefacts: a feature that some exposures show and others do not (hot pixels, persistence, zeroth orders and
    # ghosts the flags miss).  Not the robust chi^2 < 3 test, which grows as S/N^2 and fails real bright lines: the
    # exposure-to-exposure rms must exceed the mean exposure flux (exp_scatter > 1) at chi^2 > 25
    chi, sc = np.asarray(t["exp_chi2r"], float), np.asarray(t["exp_scatter"], float)
    t["exp_artefact"] = (chi > KIN_ART_CHI2) & ~(np.nan_to_num(sc, nan=np.inf) <= KIN_ART_SCATTER)
    art_ok = ~np.asarray(t["exp_artefact"], bool) if artefact_veto else np.ones(len(t), bool)
    print(f"  + exposure artefacts: {int(np.sum(t['exp_artefact']))} flagged (exp_chi2r > {KIN_ART_CHI2:g} and exp_scatter > "
          f"{KIN_ART_SCATTER:g}), {int(np.sum(scat_ok & ~art_ok))} more vetoed: {int(np.sum(scat_ok & art_ok))}")
    if dump is not None:
        t[~(scat_ok & art_ok)].write(dump, format="ascii.ecsv", overwrite=True)
    t = t[scat_ok & art_ok]
    t["rank_key"] = snr_rank = np.asarray(t["snr"], float) * np.asarray(t["flux_radius"], float)
    t = t[np.argsort(-snr_rank, kind="stable")]
    t["why"] = [f"r50 {r['flux_radius']:.1f} px, {r['anchor']} S/N {r['snr']:.0f}"
                + (f" (MF {r['snr_all']:.0f})" if np.isfinite(r["snr_all"]) else "")
                + f", contam {r['contam_frac']:.2f}, zflag {r['zflag']}" + (", robust" if r["robust"] else "")
                + (f"; line search {r['anchor_ls']} z={r['z_ls']:.4f}" if "z_conflict" in t.colnames and r["z_conflict"] else "")
                for r in t]
    t.meta["selection"] = (
        "kinematic (everything usable for KL forward modelling): line-search rank-1 line, Halpha or "
        f"[OIII]5008 in the line search or {'/'.join(KIN_ANCHORS)} at z_best, line_ontrace, not star_flag{' nor star_class star/artifact (uncertain kept, flagged)' if star_class is not None else ''}, not order0, not contam_edge, F146 >= {KIN_MIN_MAG:g} and not saturated, "
        f"flux_radius >= {KIN_MIN_R50:g} px, snr >= {KIN_MIN_SNR:g} or snr_all >= {KIN_MIN_SNR:g}, contam_frac <= {KIN_MAX_CONTAM:g}; "
        f"scattered_light lines kept only with clean_snr >= {KIN_CLEAN_SNR:g} or robust; "
        f"exp_artefact (exp_chi2r > {KIN_ART_CHI2:g} and exp_scatter > {KIN_ART_SCATTER:g}) vetoed{'' if artefact_veto else ' (off)'}; no FWHM, robust or exposure-chi^2 < 3 cut; "
        "ranked by snr x flux_radius")
    t.meta["columns"] = KIN_COLUMNS
    t.meta["rowpa_split_deg"] = split
    return t


def _highz_one(task):
    group, sid, z, zconf = task
    p1 = group / "grism/extract1d" / f"spec_1d_{group.name}_GRISM_ID{sid}_comb.dat"
    if not p1.exists():
        return None
    w, f, e, _, _, cov = read_1d_spectrum(p1)
    raw = np.loadtxt(p1, comments="#", ndmin=2)            # columns: wavelength_um flux fluxerr line_flux contam ...
    wl, lf, cm = raw[:, 0] * 1e4, raw[:, 3], np.nan_to_num(raw[:, 4])
    out, flags = {}, {}
    for name, rest in HIGHZ_LINES.items():
        lam = rest * (1 + z)
        if 10000 < lam < 19000:
            out[name] = float(_snr_at(w, f, e, lam, cov=cov))
            j = int(np.argmin(np.abs(wl - lam)))
            peak = np.nanmax(np.abs(lf[max(j - 3, 0):j + 4]))
            edge = np.nanmax(np.abs(np.diff(cm[max(j - 6, 0):j + 7]))) if j > 0 else 0.0
            # a line on a sharp edge of the contamination model (a neighbour's trace starting / ending) or under a
            # contamination several times its own peak is not trusted
            flags[name] = bool(np.isfinite(peak) and peak > 0 and (edge > 0.5 * peak or np.nanmedian(np.abs(cm[max(j - 3, 0):j + 4])) > 3 * peak))
    return sid, z, zconf, out, str(p1), flags


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--highz-group", type=Path, default=None)
    ap.add_argument("--nexus", type=Path, default=None)
    ap.add_argument("--n-workers", type=int, default=16)
    ap.add_argument("--no-ontrace", action="store_true", help="do not require line_ontrace (the line on the source's trace)")
    ap.add_argument("--lists", nargs="+", default=["broad_line", "multi_line", "kinematic", "highz_forced"],
                    help="lists to (re)write; the others are left as they are")
    ap.add_argument("--no-artefact-veto", action="store_true", help="kinematic: keep exp_artefact lines (flag only)")
    ap.add_argument("--kinematic-selection", choices=["all", "v02"], default="all",
                    help="all: everything usable for KL (default); v02: the earlier (v0.2) robust-based list")
    ap.add_argument("--rowpa-split", type=float, default=None,
                    help="kinematic: ROWPA (deg) splitting texp_pa84 / texp_pa91 (default: midpoint of the largest gap)")
    ap.add_argument("--star-flags", type=Path, default=None, help="star flags table (default <group>/star_flags.ecsv)")
    ap.add_argument("--robust", type=Path, default=None, help="robust emitters table (default <group>/emitters_robust.ecsv)")
    ap.add_argument("--star-class", default="auto",
                    help="star/galaxy classification (auto: <group>/imaging/catalogs/star_class.ecsv if present; none: off): "
                         "star / artifact removed from broad_line and kinematic, star_class column on every list")
    ap.add_argument("--zbest", type=Path, default=None,
                    help="adopted redshifts (default <group>/post/redshifts_best.ecsv; romanxyz run-post-group --step zbest)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    G = a.group
    import source_class as SC
    sc = SC.load_star_class(G, a.star_class)
    best = best_rows(G, a.zbest)
    robust_path = a.robust or G / "emitters_robust.ecsv"
    rob = Table.read(robust_path, format="ascii.ecsv")
    rob = rob[ontrace_mask(rob, not a.no_ontrace)]
    cols = ["ID", "z", "anchor", "center_A", "fwhm_A", "snr", "contam_frac", "mag_ab", "flux_radius", "file"]

    def finish(t, name, category):
        t = t.copy()
        if sc is not None and "star_class" not in t.colnames:
            SC.add_star_columns(t, sc)
        t["category"] = category
        t["family"] = [FAMILY.get(str(x), str(x)) for x in t["anchor"]]
        p = [_paths(G, f) for f in t["file"]]
        t["spec1d"], t["spec2d"] = [x[0] for x in p], [x[1] for x in p]
        extra = ["snr_all", "n_lines", "partners_conf", "n_partner", "z_lineid", "p_best", "p_cal", "z_grade", "zflag", "robust", "strict_roll",
                 "in_v02_list", "scattered_light", "n_exp", "n_exp_scat", "clean_snr", "split_snr", "exp_chi2r", "texp_pa84",
                 "texp_pa91", "line_ontrace", "box_snr", "exp_scatter", "exp_artefact", "rank_key"] if name == "kinematic" and a.kinematic_selection == "all" else []
        keep = [c for c in cols + ["z_ls", "anchor_ls", "z_best_src", "z_conflict", "z_grade", "p_cal", "anchor_zbest", "artifact_flag",
                                   "category", "family", "why", "spec1d", "spec2d", "fwhm_kms", "snr_oiii5008", "snr_halpha", "n_lines",
                                   "ew_obs_A", "line_dy_pix", "line_width_ratio", "star_class", "star_prob", "star_reason"] + extra
                if c in t.colnames]
        keep = list(dict.fromkeys(keep))
        t = t[keep]
        t.write(a.out / f"{name}.ecsv", format="ascii.ecsv", overwrite=True)
        print(f"{name}: {len(t)}")
        return t

    if "broad_line" in a.lists:
        bl = broad_line(G, best, a.n_workers, not a.no_ontrace, star_class=sc)
        finish(bl, "broad_line", "broad-line (AGN candidate)")

    if "multi_line" in a.lists:
        ml = rob[np.asarray(rob["oiii_halpha"], bool)]
        ml["why"] = [("[OIII]+Halpha" if r["oiii_halpha"] else f"{int(r['n_lines'])} lines ({r['partners']})") for r in ml]
        ml.sort("snr", reverse=True)
        finish(ml, "multi_line", "multi-line emitter")

    if "kinematic" in a.lists:
        if a.kinematic_selection == "v02":
            finish(kinematic_v02(rob), "kinematic", "extended kinematic candidate")
        else:
            rob_all = Table.read(robust_path, format="ascii.ecsv")
            k = kinematic_all(G, best, rob_all, a.n_workers, not a.no_ontrace, dump=a.out / "kinematic_vetoed.ecsv",
                              artefact_veto=not a.no_artefact_veto, star_class=sc, star_flags=a.star_flags,
                              rowpa_split_deg=a.rowpa_split)
            k = finish(k, "kinematic", "extended kinematic candidate")
            snr, r50 = np.asarray(k["snr"], float), np.asarray(k["flux_radius"], float)
            zf, gr = np.asarray(k["zflag"]), np.asarray(k["z_grade"])
            an = np.asarray(k["anchor"])
            print(f"  in the v0.2 list: {int(np.sum(k['in_v02_list']))}; robust: {int(np.sum(k['robust']))}; "
                  f"Halpha {int(np.sum(an == 'Halpha'))}, [OIII]5008 {int(np.sum(an == '[OIII]5008'))}, "
                  f"z < 0.8 lines {int(np.sum(np.isin(an, KIN_ANCHORS[2:])))}, other/unid {int(np.sum(~np.isin(an, KIN_ANCHORS)))}"
                  + (f"; z_conflict {int(np.sum(k['z_conflict']))}" if "z_conflict" in k.colnames else ""))
            print(f"  zflag 2 (partner line) {int(np.sum(zf == 2))}, 1 (z_grade A/B) {int(np.sum(zf == 1))}, 0 {int(np.sum(zf == 0))}; "
                  f"grade A/B {int(np.sum(np.isin(gr, ['A', 'B'])))}; partner or grade A/B {int(np.sum((zf == 2) | np.isin(gr, ['A', 'B'])))}")
            for lo, hi in ((0, 20), (20, 50), (50, np.inf)):
                m = (snr >= lo) & (snr < hi)
                print(f"  S/N {lo}-{hi}: {int(m.sum())} (r50 2-2.5: {int(np.sum(m & (r50 < 2.5)))}, 2.5-4: {int(np.sum(m & (r50 >= 2.5) & (r50 < 4)))}, "
                      f">=4: {int(np.sum(m & (r50 >= 4)))}; zflag>0 {int(np.sum(m & (zf > 0)))})")

    if "highz_forced" in a.lists and a.highz_group and a.nexus:
        from astropy.coordinates import SkyCoord
        import astropy.units as u

        H = a.highz_group
        N = Table.read(a.nexus, format="ascii.ecsv")
        N = N[(N["z_conf"] >= 1) & ~N["is_star"] & np.isfinite(N["z_spec"]) & (N["z_spec"] >= 2.5)]
        C = Table.read(H / "imaging/catalogs/direct_catalog.ecsv", format="ascii.ecsv")
        sr, sn = SkyCoord(C["RA"], C["DEC"], unit="deg"), SkyCoord(N["ra"], N["dec"], unit="deg")
        i, d, _ = sn.match_to_catalog_sky(sr)
        m = d < 0.3 * u.arcsec
        tasks = [(H, int(C["ID"][i[k_]]), float(N["z_spec"][k_]), int(N["z_conf"][k_])) for k_ in np.flatnonzero(m)]
        with ProcessPoolExecutor(a.n_workers) as ex:
            res = [r for r in ex.map(_highz_one, tasks) if r is not None]
        rows = []
        crow = {int(r["ID"]): r for r in C}
        for sid, z, zc, s, p1, fl in res:
            clean = {q: v for q, v in s.items() if not fl.get(q)}
            pool = clean or s
            best_line = max(pool, key=lambda q: np.nan_to_num(pool[q], nan=-99)) if pool else ""
            smax = float(np.nan_to_num(pool.get(best_line, np.nan), nan=-99)) if pool else -99
            if z > 4 or smax >= 3:
                why = "; ".join(f"{q} {v:.1f}" + (" [contam edge]" if fl.get(q) else "") for q, v in s.items())
                rows.append((sid, z, zc, best_line, smax, why, float(crow[sid]["mag_ab"]),
                             float(crow[sid]["snr"]), float(crow[sid]["flux_radius"]), p1, p1.replace("extract1d", "extract2d")
                             .replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")))
        t = Table(rows=rows or None, names=["ID", "z", "z_conf", "anchor", "anchor_snr", "why", "mag_ab", "snr_direct", "flux_radius",
                                           "spec1d", "spec2d"],
                  dtype=[int, float, int, str, float, str, float, float, float, str, str])
        t["category"] = "high-z (spectroscopic z, forced extraction)"
        t["family"] = t["anchor"]
        t.sort("anchor_snr", reverse=True)
        if len(t):                       # one row per source: a catalogue can list the same galaxy twice (keep the strongest line)
            _, first = np.unique(np.asarray(t["ID"]), return_index=True)
            t = t[np.sort(first)]
        # would the blind run have found it?  in the main extraction (line search), and its adopted z_best vs the spec-z
        lcp, zbp = a.group / "grism/line_search/line_candidates.ecsv", a.group / "post/redshifts_best.ecsv"
        blind = set(int(i) for i in Table.read(lcp, format="ascii.ecsv")["ID"]) if lcp.exists() else set()
        zb = ({int(r["ID"]): (float(r["z_best"]), str(r["z_grade"])) for r in Table.read(zbp, format="ascii.ecsv")}
              if zbp.exists() else {})
        zbl = [zb.get(int(i), (np.nan, "")) for i in t["ID"]]
        t["blind_extracted"] = np.array([int(i) in blind for i in t["ID"]], bool)
        t["z_blind"] = np.array([z for z, _ in zbl], float)
        t["z_blind_grade"] = np.array([g for _, g in zbl], str) if len(t) else np.array([], str)
        t["blind_ok"] = np.abs(t["z_blind"] - np.asarray(t["z"], float)) / (1 + np.asarray(t["z"], float)) < 0.02
        t["why"] = [w + (f"; blind run: z_best {zz:.3f} grade {g} ({'agrees' if ok else 'differs'})" if ex and np.isfinite(zz) else
                         "; blind run: extracted, no redshift" if ex else "; blind run: below the extraction cut (direct S/N < 30 or not repeated)")
                    for w, ex, zz, g, ok in zip(t["why"], t["blind_extracted"], t["z_blind"], t["z_blind_grade"], t["blind_ok"])]
        print(f"  blind run: {int(t['blind_extracted'].sum())} extracted; z_best agrees for {int(t['blind_ok'].sum())} "
              f"(grade A/B {int(np.sum(t['blind_ok'] & np.isin(t['z_blind_grade'], ['A', 'B'])))})")
        t.write(a.out / "highz_forced.ecsv", format="ascii.ecsv", overwrite=True)
        zz = np.asarray(t["z"], float)
        print(f"highz_forced: {len(t)} (z>4: {int(np.sum(zz > 4))}; any line S/N>=3: {int(np.sum(np.asarray(t['anchor_snr']) >= 3))}; "
              f">=5: {int(np.sum(np.asarray(t['anchor_snr']) >= 5))})")
        by = {}
        for r in t:
            if r["anchor_snr"] >= 5:
                by[r["anchor"]] = by.get(r["anchor"], 0) + 1
        print("  strongest line (S/N>=5) by line:", by)


if __name__ == "__main__":
    main()

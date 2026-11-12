"""Quick-look science candidates for VI (four lists), from one reduced group.

    pixi run python scripts/quicklook_candidates.py <output_root>/<group> --out <dir> [--highz-group <forced group>]
        [--nexus <nexus_specz_master.ecsv>] [--n-workers 16]

1. ``broad_line``: intrinsic FWHM 1000-5000 km/s (line-spread function and source size removed,
   products.science.intrinsic_fwhm_kms), compact (r50 <= 3 px), S/N >= 15, contamination <= 0.2, not on scattered
   light or a bright source's order 0, the line on its own continuum (observed EW 30-1500 A), line-shaped and on
   the trace, confirmed in two interleaved halves of the exposures (select_emitters.exposure_test), and not shaped
   like a zeroth order;
2. ``multi_line``: robust emitters (emitters_robust.ecsv) with [OIII]5008 + Halpha, each line S/N >= 5 in the 1-D
   spectrum and in both halves of the exposures (the line search's own partner count, at S/N 2, is only a hint;
   [OII] + [OIII] pairs at z > 2 are in ``highz_forced``);
3. ``kinematic``: robust emitters that are extended (r50 >= 2.5 px), Halpha or [OIII]5008 anchored, line S/N >= 20,
   contamination <= 0.1, mag >= 17 (no bright stars); ranked by S/N x r50 (resolved, bright lines for kinematic lensing);
4. ``highz_forced``: the forced extraction of NEXUS z >= 2.5 sources (``--highz-group``): S/N at every line of the
   NIRSpec redshift inside 1.0-1.9 um (Lya, CIV, HeII, CIII], MgII, [OII], Hbeta, [OIII]); all z > 4 kept, others
   when a line has S/N >= 3; a line on a sharp edge of the contamination model (a neighbour's trace starting or
   ending) or under a contamination > 3x its peak is flagged "[contam edge]" and not used as the anchor.

The roll check is not used (T0002: the per-SCA roll grouping makes fake rolls).  Writes ``<list>.ecsv`` with ID, z,
category, family, anchor, anchor_snr, a short ``why``, and the 1-D / 2-D file paths; prints counts only.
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

from romanxyz.grism.line_search import _snr_at, read_1d_spectrum  # noqa: E402
from romanxyz.products import emitters as E  # noqa: E402
from romanxyz.products.science import intrinsic_fwhm_kms  # noqa: E402

FAMILY = {"Halpha": "Halpha", "[OIII]5008": "[OIII]+Hbeta", "Hbeta": "[OIII]+Hbeta", "[OII]3728": "[OII]"}
HIGHZ_LINES = {"Lya": 1215.67, "CIV": 1549.48, "HeII1640": 1640.42, "CIII]": 1908.73, "MgII": 2799.12, "[OII]": 3728.48,
               "Hbeta": 4862.69, "[OIII]": 5008.24}


def best_rows(group: Path) -> Table:
    t = Table.read(group / "grism/line_search/line_candidates.ecsv", format="ascii.ecsv")
    t.sort("score", reverse=True)
    _, first = np.unique(np.asarray(t["ID"]), return_index=True)
    return t[np.sort(first)]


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


def broad_line(group: Path, best: Table, n_workers: int) -> Table:
    t = best.copy()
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
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    G = a.group
    best = best_rows(G)
    rob = Table.read(G / "emitters_robust.ecsv", format="ascii.ecsv")
    cols = ["ID", "z", "anchor", "center_A", "fwhm_A", "snr", "contam_frac", "mag_ab", "flux_radius", "file"]

    def finish(t, name, category):
        t = t.copy()
        t["category"] = category
        t["family"] = [FAMILY.get(str(x), str(x)) for x in t["anchor"]]
        p = [_paths(G, f) for f in t["file"]]
        t["spec1d"], t["spec2d"] = [x[0] for x in p], [x[1] for x in p]
        keep = [c for c in cols + ["category", "family", "why", "spec1d", "spec2d", "fwhm_kms", "snr_oiii5008", "snr_halpha", "n_lines"]
                if c in t.colnames]
        t = t[keep]
        t.write(a.out / f"{name}.ecsv", format="ascii.ecsv", overwrite=True)
        print(f"{name}: {len(t)}")
        return t

    bl = broad_line(G, best, a.n_workers)
    finish(bl, "broad_line", "broad-line (AGN candidate)")

    ml = rob[np.asarray(rob["oiii_halpha"], bool)]
    ml["why"] = [("[OIII]+Halpha" if r["oiii_halpha"] else f"{int(r['n_lines'])} lines ({r['partners']})") for r in ml]
    ml.sort("snr", reverse=True)
    finish(ml, "multi_line", "multi-line emitter")

    k = rob[(np.asarray(rob["flux_radius"], float) >= 2.5) & np.isin(np.asarray(rob["anchor"]), ["Halpha", "[OIII]5008"])
            & (np.asarray(rob["snr"], float) >= 20) & (np.asarray(rob["contam_frac"], float) <= 0.1)
            & (np.asarray(rob["mag_ab"], float) >= 17.0)]          # bright stars' halos pass the size cut (mag 12.8, unflagged)
    k["rank_key"] = np.asarray(k["snr"], float) * np.asarray(k["flux_radius"], float)
    k.sort("rank_key", reverse=True)
    k["why"] = [f"r50 {r['flux_radius']:.1f} px, {r['anchor']} S/N {r['snr']:.0f}, contam {r['contam_frac']:.2f}" for r in k]
    finish(k, "kinematic", "extended kinematic candidate")

    if a.highz_group and a.nexus:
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
        t["category"] = "high-z (NEXUS z, forced extraction)"
        t["family"] = t["anchor"]
        t.sort("anchor_snr", reverse=True)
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

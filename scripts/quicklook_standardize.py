"""Write the second set of quick-look lists in the common list format (ID, z, anchor, anchor_snr, family, why,
contam_frac, mag_ab, flux_radius, spec1d, spec2d) used by the portal and the first set (quicklook_candidates.py).

    pixi run python scripts/quicklook_standardize.py <group> [--dropout-group <forced group>]
        [--lists lae overdensity dropouts cbe lens] [--top-structures 10]

Inputs: <group>/quicklook/{lae,overdensities,overdensity_members,dropouts,cbe_raw,lens_raw}.ecsv; writes <group>/quicklook/<list>.ecsv.
dropouts: the raw selection is kept as dropouts_raw.ecsv (read from there on reruns).  Both the F106-vs-F158/F184
selection (quicklook_highz_structure.py --dropout-selection f106, forced photometry) and the older F146 one are read.
lae / dropouts: the classification and cross-validation columns of the raw tables are carried along when present
(star_class, star_prob, spike_flag, phot_flag, blue_det, veto; lae: drop_consistent, in_dropouts, f106_snr;
dropouts: lya_z, lya_snr, lya_found, in_lae, f106_f158_min).
cbe (formerly lrd): every compact broad-line emitter of cbe_raw.ecsv (quicklook_lrd.py; lrd_raw_veto.ecsv for older
runs), type-1 QSO-like ones included (family says so); extra columns ``tier`` (LRD-like / LBD-like / CBE) and ``qso_like``.
lens: lens_raw.ecsv (quicklook_lens.py), best first; extra columns ``grade``, ``score``, ``z_bg``.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.table import Table


def paths(group: Path, sid: int):
    p1 = group / "grism/extract1d" / f"spec_1d_{group.name}_GRISM_ID{sid}_comb.dat"
    p2 = group / "grism/extract2d" / f"spec_2d_{group.name}_GRISM_ID{sid}_comb.fits"
    return (str(p1), str(p2)) if p1.exists() and p2.exists() else ("", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--dropout-group", type=Path, default=None)
    ap.add_argument("--lists", nargs="+", default=["lae", "overdensity", "dropouts", "cbe", "lens"])
    ap.add_argument("--top-structures", type=int, default=10)
    ap.add_argument("--quicklook", type=Path, default=None, help="list directory (default <group>/quicklook)")
    a = ap.parse_args()
    G, Q = a.group, (a.quicklook or a.group / "quicklook")
    cat = {int(r["ID"]): r for r in Table.read(G / "imaging/catalogs/direct_catalog.ecsv", format="ascii.ecsv")}
    lc = Table.read(G / "grism/line_search/line_candidates.ecsv", format="ascii.ecsv")
    if "rank" in lc.colnames:
        lc = lc[np.asarray(lc["rank"]) == 1]
    best = {int(r["ID"]): r for r in lc}
    cols = ["ID", "z", "anchor", "anchor_snr", "family", "why", "contam_frac", "mag_ab", "flux_radius", "spec1d", "spec2d"]

    def write(name, rows, extra=None):
        t = Table(rows=rows or None, names=cols, dtype=[int, float, str, float, str, str, float, float, float, str, str])
        for k, v in (extra or {}).items():
            t[k] = v
        t.write(Q / f"{name}.ecsv", format="ascii.ecsv", overwrite=True)
        print(f"{name}: {len(t)} rows ({int(np.sum([bool(r[9]) for r in rows]))} with spectra)")

    def base(sid):
        c = cat.get(sid)
        return (float(c["mag_ab"]), float(c["flux_radius"])) if c is not None else (np.nan, np.nan)

    if "lae" in a.lists and (Q / "lae_raw.ecsv").exists():
        t = Table.read(Q / "lae_raw.ecsv", format="ascii.ecsv")
        if True:
            rows = []
            for r in t:
                sid = int(r["ID"]); m, r50 = base(sid); b = best.get(sid)
                rows.append((sid, float(r["z_lya"]), "Lya", float(r["snr"]), "Lya (single line)",
                             f"single line at {r['center_A']:.0f} A as Lya; blue/red continuum ratio {r['break_ratio']:.2f}; FWHM {r['fwhm_A']:.0f} A",
                             float(b["contam_frac"]) if b is not None else np.nan, m, r50, *paths(G, sid)))
            carry = ["star_class", "star_prob", "spike_flag", "phot_flag", "blue_det", "veto", "drop_consistent", "in_dropouts",
                     "f106_snr", "f106_expected_frac"]
            write("lae", rows, extra={k: t[k] for k in carry if k in t.colnames})

    if "overdensity" in a.lists and (Q / "overdensities.ecsv").exists():
        S = Table.read(Q / "overdensities.ecsv", format="ascii.ecsv")
        S.sort("excess_sigma", reverse=True)
        top = {int(s["structure"]): (i + 1, s) for i, s in enumerate(S[: a.top_structures])}
        M = Table.read(Q / "overdensity_members.ecsv", format="ascii.ecsv")
        rows = []
        for r in M:
            k = int(r["structure"])
            if k not in top:
                continue
            rank, s = top[k]
            sid = int(r["ID"]); m, r50 = base(sid); b = best.get(sid)
            rows.append((sid, float(r["z"]), str(b["anchor"]) if b is not None else "", float(b["snr"]) if b is not None else np.nan,
                         f"structure {rank} (z={s['z']:.3f})",
                         f"structure {rank}: z={s['z']:.4f}, {int(s['n_members'])} members, {int(s['n_nbr_peak'])} neighbours vs "
                         f"{s['n_nbr_expected']:.1f} expected",
                         float(b["contam_frac"]) if b is not None else np.nan, m, r50, *paths(G, sid)))
        write("overdensity", rows)

    if "dropouts" in a.lists and (Q / "dropouts.ecsv").exists():
        # the selection (quicklook_highz_structure.py) is kept as dropouts_raw.ecsv: dropouts.ecsv is overwritten below
        if not (Q / "dropouts_raw.ecsv").exists():
            Table.read(Q / "dropouts.ecsv", format="ascii.ecsv").write(Q / "dropouts_raw.ecsv", format="ascii.ecsv")
        D = Table.read(Q / "dropouts_raw.ecsv", format="ascii.ecsv")
        DG = a.dropout_group
        rows = []
        new = "f106_f158_min" in D.colnames
        red = "f184" if ("f_f184" in D.colnames or "mag_f184" in D.colnames) else "f213"   # F213 where the group has no F184
        for r in D:
            sid = int(r["ID"])
            p = paths(DG, sid) if DG else ("", "")
            if not p[0]:
                p = paths(G, sid)
            if new:
                m = {b: (23.9 - 2.5 * np.log10(r[f"f_{b}"]) if r[f"f_{b}"] > 0 else np.nan) for b in ("f158", red)}
                own = [b.upper() for b in ("f158", red) if f"snr_{b}" in D.colnames and np.nan_to_num(float(r[f"snr_{b}"])) >= 5]
                why = (f"forced F158 {m['f158']:.2f}, {red.upper()} {m[red]:.2f}; F106 S/N {r['f106_forced_snr']:.1f}, F106-F158 > "
                       f"{r['f106_f158_min']:.1f}; detected in F146" + (" + " + "/".join(own) if own else "")
                       + ("; compact" if r["compact"] else "")
                       + (f"; Lya? z={r['lya_z']:.2f} S/N {r['lya_snr']:.0f}" if "lya_found" in D.colnames and r["lya_found"] else ""))
                snr_det = float(r["f_f146"] / r["e_f146"]) if r["e_f146"] > 0 else np.nan
            else:
                why = (f"F146 {r['mag_f146']:.2f}, F158 {r['mag_f158']:.2f}, {red.upper()} {r['mag_' + red]:.2f}; F106 forced S/N "
                       f"{r['f106_forced_snr']:.1f}, F106-F146 > {r['f106_f146_min']:.1f}" + ("; compact" if r["compact"] else ""))
                snr_det = float(r["snr_f146"])
            rows.append((sid, float(r["lya_z"]) if new and "lya_found" in D.colnames and r["lya_found"] else np.nan,
                         "Lya" if new and "lya_found" in D.colnames and r["lya_found"] else "", snr_det, "F106 dropout", why,
                         np.nan, float(r["mag_ab"]), float(r["flux_radius"]), *p))
        carry = ["star_class", "star_prob", "spike_flag", "phot_flag", "blue_det", "veto", "f106_f158_min", "f158_f184",
                 "lya_z", "lya_snr", "lya_found", "in_lae", "f_f106", "e_f106", "f_f158", "e_f158", f"f_{red}", f"e_{red}"]
        write("dropouts", rows, extra={("lya_z_grism" if k == "lya_z" else k): D[k] for k in carry if k in D.colnames})

    cbe_in = next((Q / f for f in ("cbe_raw.ecsv", "lrd_raw_veto.ecsv", "lrd_raw.ecsv") if (Q / f).exists()), None)
    if "cbe" in a.lists and cbe_in is not None:
        L = Table.read(cbe_in, format="ascii.ecsv")
        rows, tiers = [], []
        for r in L:
            sid = int(r["ID"])
            tier = str(r["tier"]) if "tier" in L.colnames else "CBE"
            cls = str(r["class"]) if "class" in L.colnames else ""
            rows.append((sid, float(r["z"]), str(r["anchor"]), float(r["snr"]),
                         f"{tier}" + (" (type-1 QSO-like)" if cls == "type-1 QSO-like" else ""), str(r["why"]),
                         float(r["contam_frac"]), float(r["mag_ab"]), float(r["flux_radius"]), *paths(G, sid)))
            tiers.append(tier)
        write("cbe", rows, extra={"tier": tiers, "qso_like": [bool(x) for x in L["qso_like"]] if "qso_like" in L.colnames else
                                  [False] * len(rows)})

    if "lens" in a.lists and (Q / "lens_raw.ecsv").exists():
        L = Table.read(Q / "lens_raw.ecsv", format="ascii.ecsv")
        rows = []
        for r in L:
            sid = int(r["ID"]); b = best.get(sid); m, r50 = base(sid)
            z = float(r["z_defl"]) if np.isfinite(float(r["z_defl"])) else (float(b["z"]) if b is not None else np.nan)
            rows.append((sid, z, str(b["anchor"]) if b is not None else "", float(b["snr"]) if b is not None else np.nan,
                         f"lens candidate (grade {r['grade']})", str(r["why"]),
                         float(b["contam_frac"]) if b is not None else np.nan, m, r50, *paths(G, sid)))
        write("lens", rows, extra={"grade": [str(g) for g in L["grade"]], "score": [float(x) for x in L["score"]],
                                   "z_bg": [float(x) for x in L["z_bg"]]})


if __name__ == "__main__":
    main()

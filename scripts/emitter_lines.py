"""Which strong lines each robust emitter shows: the 1-D S/N at every line's expected wavelength at the emitter's
redshift (the line search's ``_snr_at``, with the drizzle covariance), for the line-family filter of the portal.

    python scripts/emitter_lines.py <group> [--min-snr 3] [--n-workers 16]

Output ``<group>/quicklook/emitter_lines.ecsv``: ``ID``, ``z`` (the robust emitter's line z), ``anchor``, ``lines``
(comma-separated families detected at S/N >= min_snr inside the grism range, the anchor always included) and one
``snr_<family>`` column per family (NaN outside the range).  Doublets / blends count as one family.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.table import Table

from romanxyz.grism.line_search import _snr_at, read_1d_spectrum

#: family -> rest wavelengths [A] (vacuum); a family is detected when its strongest member is
FAMILIES = {"Halpha": (6564.61,), "[OIII]": (5008.24,), "Hbeta": (4862.69,), "[OII]": (3728.5,), "[NeIII]": (3869.86,),
            "Hgamma": (4341.69,), "[SII]": (6718.29, 6732.67), "[SIII]": (9071.1, 9533.2), "HeI10830": (10833.2,),
            "Pagamma": (10941.1,), "Pabeta": (12821.6,), "[FeII]": (12570.24, 16439.99), "Paalpha": (18756.1,)}
ANCHOR = {"Halpha": "Halpha", "[OIII]5008": "[OIII]", "Hbeta": "Hbeta", "[OII]3728": "[OII]", "[SIII]9533": "[SIII]",
          "[SIII]9071": "[SIII]", "HeI10833": "HeI10830", "Pabeta": "Pabeta", "Pagamma": "Pagamma"}
RANGE_UM = (1.0, 1.9)


def _one(task):
    sid, path, z, anchor, min_snr = task
    out = {f: np.nan for f in FAMILIES}
    try:
        w, f, e, _, _, cov = read_1d_spectrum(Path(path))
    except Exception:  # noqa: BLE001
        return sid, out
    for fam, lams in FAMILIES.items():
        best = np.nan
        for lam in lams:
            obs = lam * (1 + z) / 1e4
            if RANGE_UM[0] < obs < RANGE_UM[1]:
                s = _snr_at(w, f, e, lam * (1 + z), cov=cov)
                if np.isfinite(s) and not (np.nan_to_num(best, nan=-99) >= s):
                    best = s
        out[fam] = best
    return sid, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--min-snr", type=float, default=3.0)
    ap.add_argument("--n-workers", type=int, default=16)
    a = ap.parse_args()
    G = a.group
    rob = Table.read(G / "emitters_robust.ecsv", format="ascii.ecsv")
    tasks = []
    for r in rob:
        p = G / "grism" / "extract1d" / f"spec_1d_{G.name}_GRISM_ID{int(r['ID'])}_comb.dat"
        z = float(r["z_ls"]) if "z_ls" in rob.colnames and np.isfinite(float(r["z_ls"])) else float(r["z"])
        anchor = str(r["anchor_ls"]) if "anchor_ls" in rob.colnames and str(r["anchor_ls"]) else str(r["anchor"])
        tasks.append((int(r["ID"]), str(p), z, anchor, a.min_snr))
    with ProcessPoolExecutor(a.n_workers) as ex:
        res = dict(ex.map(_one, tasks, chunksize=16))
    rows = []
    for sid, path, z, anchor, _ in tasks:
        s = res.get(sid, {f: np.nan for f in FAMILIES})
        fam_a = ANCHOR.get(anchor, anchor)
        det = [f for f in FAMILIES if f == fam_a or (np.isfinite(s[f]) and s[f] >= a.min_snr)]
        rows.append([sid, z, anchor, ",".join(det)] + [s[f] for f in FAMILIES])
    t = Table(rows=rows, names=["ID", "z", "anchor", "lines"] + [f"snr_{f}" for f in FAMILIES])
    t.meta["comment"] = (f"robust emitters: line families at S/N >= {a.min_snr:g} in the 1-D spectrum at the emitter's z "
                         f"({RANGE_UM[0]}-{RANGE_UM[1]} um; the anchor always counts)")
    t.write(G / "quicklook" / "emitter_lines.ecsv", format="ascii.ecsv", overwrite=True)
    from collections import Counter

    c = Counter(x for r in rows for x in r[3].split(",") if x)
    print(f"emitter_lines: {len(t)} robust emitters; families: {dict(c.most_common())}")


if __name__ == "__main__":
    main()

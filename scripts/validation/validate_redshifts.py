"""Line-search redshifts vs simulation truth, split by contamination.

    pixi run python scripts/validation/validate_redshifts.py ../work_rdsim/group_001_RDSIM --tol 0.005
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.table import Table, join


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group_dir")
    ap.add_argument("--tol", type=float, default=0.005, help="|dz|/(1+z) tolerance")
    args = ap.parse_args()
    g = Path(args.group_dir)
    from romanxyz.grism.line_search import best_per_source

    cand = best_per_source(Table.read(g / "grism/line_search/line_candidates.ecsv"))   # rank 1 per source
    truth = Table.read(g / "imaging/catalogs/direct_catalog_truth.ecsv")
    j = join(cand, truth, keys="ID")
    j = j[(j["truth_id"] > 0) & (~j["truth_star"])]
    j["dz"] = (j["z"] - j["truth_z"]) / (1 + j["truth_z"])
    j["ok"] = np.abs(j["dz"]) < args.tol
    print(f"{len(cand)} candidates; {len(j)} matched to truth galaxies (tol |dz|/(1+z) < {args.tol})")
    for cmax in (1.01, 0.5, 0.2, 0.1):
        for smin in (5, 10, 20):
            s = (j["contam_frac"] < cmax) & (j["snr"] >= smin)
            if s.sum():
                print(f"  contam_frac<{cmax:<4} S/N>={smin:<3} N={s.sum():5d}  correct z: {j['ok'][s].mean():.2f}"
                      f"  (median dz of correct {np.median(j['dz'][s & j['ok']]) if np.any(s & j['ok']) else np.nan:+.5f})")
    good = j[j["ok"]]
    if len(good):
        print("  anchors of correct:", dict(zip(*np.unique(good["anchor"], return_counts=True))))


if __name__ == "__main__":
    main()

"""Train the placeholder spectral model (random forest, romanxyz.post.model) on simulated spectra.

The features are those of ``post.model.features`` (1-D line S/N and the 2-D
coadd's cross-dispersion line profile), the target is the true redshift of
every galaxy of a reduced simulation.  The weights are restricted: they are
written only under the restricted root (``$ROMANXYZ_RESTRICTED_ROOT``) and the
script refuses any other destination.

    ROMANXYZ_RESTRICTED_ROOT=/home/yongdaz/roman_restricted \\
    pixi run -e post python scripts/validation/train_model_placeholder.py ../work_rdsim/group_001_RDSIM \\
        ../test_data/rdsim/direct_catalog_truth.ecsv $ROMANXYZ_RESTRICTED_ROOT/models/rf_placeholder_v1.joblib
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import numpy as np
from astropy.table import Table


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("group_dir")
    ap.add_argument("truth")
    ap.add_argument("out")
    ap.add_argument("--n-trees", type=int, default=200)
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from sklearn.ensemble import RandomForestRegressor

    from romanxyz.grism.extract1d import read_1d_spectrum
    from romanxyz.post.model import RandomForestModel, features
    from romanxyz.post.workflow import source_id
    from romanxyz.restricted import RestrictedDataError, is_under, restricted_root

    root = restricted_root()
    if root is None or not is_under(args.out, root):
        raise RestrictedDataError(f"weights must be written under the restricted root ({root}), not {args.out}")
    truth = Table.read(args.truth, format="ascii.ecsv")
    z_of = {int(r["ID"]): float(r["truth_z"]) for r in truth if not r["truth_star"] and r["truth_z"] > 0}
    group = Path(args.group_dir)
    X, y, ids = [], [], []
    for f in sorted((group / "grism" / "extract1d").glob("spec_1d_*.dat")):
        sid = source_id(f)
        if sid not in z_of:
            continue
        s2 = group / "grism" / "extract2d" / f.name.replace("spec_1d", "spec_2d").replace(".dat", ".fits")
        X.append(features(read_1d_spectrum(f), s2))
        y.append(z_of[sid])
        ids.append(sid)
    X, y, ids = np.array(X), np.array(y), np.array(ids)
    rng = np.random.default_rng(args.seed)
    test = rng.random(len(y)) < 0.3
    rf = RandomForestRegressor(n_estimators=args.n_trees, min_samples_leaf=3, n_jobs=args.n_workers, random_state=args.seed)
    rf.fit(X[~test], y[~test])
    model = RandomForestModel(rf, {"trained_on": str(group), "n_train": int((~test).sum()), "date": datetime.date.today().isoformat(),
                                   "note": "placeholder; restricted"})
    dz = np.array([model.predict(x)["z"] for x in X[test]]) - y[test]
    dz /= 1 + y[test]
    stats = {"n_train": int((~test).sum()), "n_test": int(test.sum()), "nmad": float(1.4826 * np.median(np.abs(dz - np.median(dz)))),
             "frac_within_0.005": float(np.mean(np.abs(dz) < 0.005)), "frac_within_0.05": float(np.mean(np.abs(dz) < 0.05))}
    model.meta["test"] = stats
    model.save(args.out)
    Path(args.out).chmod(0o600)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()

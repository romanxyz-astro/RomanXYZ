"""Validation numbers on the Wang et al. 2022 run: imaging completeness and grism flux calibration (stars).

    pixi run python scripts/validation/validate_wang.py ../work_wang2022/group_001_FOV0 ../test_data/wang2022a   # writes validation_wang.json in the group
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table, join

from romanxyz.grism.extract1d import read_1d_spectrum
from romanxyz.io import read_mot

g = Path(sys.argv[1])
data = Path(sys.argv[2])
out = {}
# --- imaging completeness vs truth magnitude (all SCAs) ---
truth = Table.read(g / "imaging/catalogs/direct_catalog_truth.ecsv")
cat = Table.read(g / "imaging/catalogs/direct_catalog.ecsv")
det = set(int(v) for v in truth["truth_id"] if v > 0)
mags, found = [], []
for f in glob.glob(str(data / "FOV0/roll_0/dither_0x_0y/SCA*/MOT*.txt")):
    m = read_mot(f)
    m = m[(m["x"] > 10) & (m["x"] < 4078) & (m["y"] > 10) & (m["y"] < 4078)]
    mags += list(m["MAG_F158W"])
    found += [int(n) in det for n in m["NUMBER"]]
mags, found = np.array(mags), np.array(found)
bins = np.arange(17, 28.01, 0.5)
comp = [float(found[(mags >= a) & (mags < a + 0.5)].mean()) if np.any((mags >= a) & (mags < a + 0.5)) else None for a in bins[:-1]]
out["completeness"] = {"mag_lo": bins[:-1].tolist(), "frac": comp, "n_truth": int(len(mags)), "n_catalog": int(len(cat))}
j = join(cat["ID", "mag_ab", "snr"], truth, keys="ID")
ok = (j["truth_id"] > 0) & (j["snr"] > 30)
out["mag_offset_median"] = float(np.median(j["mag_ab"][ok] - j["truth_mag"][ok]))

# --- grism flux calibration: synthetic F158-band mean f_lambda of stars vs truth ---
rows = []
for r in j[(j["truth_star"]) & (j["truth_mag"] > 16) & (j["truth_mag"] < 21)]:
    f = list((g / "grism/extract1d").glob(f"spec_1d_*_ID{r['ID']}_comb.dat"))
    if not f:
        continue
    d = read_1d_spectrum(f[0])
    w, fl, ct = (np.asarray(d[c], float) for c in ("wavelength_um", "flux_opt", "contam_opt"))
    band = (w > 1.40) & (w < 1.75) & np.isfinite(fl)
    if band.sum() < 200 or np.nanmedian(ct[band]) > 0.1 * np.nanmedian(fl[band]):
        continue  # skip contaminated stars
    flam = np.nanmean(fl[band]) * 1e-17
    lam = 15800.0
    fnu_truth = 10 ** (-0.4 * (r["truth_mag"] + 48.6))
    flam_truth = fnu_truth * 2.998e18 / lam**2
    rows.append((r["truth_mag"], flam / flam_truth))
rows = np.array(rows)
out["star_flux_ratio"] = {"n": int(len(rows)), "median": float(np.median(rows[:, 1])),
                          "robust_rms": float(1.4826 * np.median(np.abs(rows[:, 1] - np.median(rows[:, 1])))),
                          "mag": rows[:, 0].tolist(), "ratio": rows[:, 1].tolist()}
(g / "validation_wang.json").write_text(json.dumps(out))
print(json.dumps({k: (v if k != "star_flux_ratio" else {kk: vv for kk, vv in v.items() if kk in ("n", "median", "robust_rms")}) for k, v in out.items() if k != "completeness"}, indent=1))
print("completeness:", [(m, round(c, 2)) for m, c in zip(out["completeness"]["mag_lo"], out["completeness"]["frac"]) if c is not None])

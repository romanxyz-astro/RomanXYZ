"""Score the roman_disperser self-consistent run: redshifts and flux calibration against exact truth.

    pixi run python scripts/validation/validate_rdsim.py ../work_rdsim/group_001_RDSIM rdsim_validation.json
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr
from astropy.io import fits
from astropy.table import Table, join
from roman_disperser import paths

from romanxyz.grism.extract1d import read_1d_spectrum

g, out = Path(sys.argv[1]), Path(sys.argv[2])
CAT = Path(paths.catalog_dir())
meta = pd.read_parquet(CAT / "metadata.parquet")
z = zarr.open(str(CAT / "seds.zarr"), mode="r")
wl = np.asarray(z["wavelengths"]) / 1e4

truth = Table.read(g / "imaging/catalogs/direct_catalog_truth.ecsv")
cat = Table.read(g / "imaging/catalogs/direct_catalog.ecsv")
cand = Table.read(g / "grism/line_search/line_candidates.ecsv")
from romanxyz.grism.line_search import best_per_source  # noqa: E402

cand = best_per_source(cand)          # one row per source (rank 1)
gal = truth[~truth["truth_star"]]

# --- redshifts --------------------------------------------------------------
j = join(cand, gal, keys="ID")
j["dz"] = (j["z"] - j["truth_z"]) / (1 + j["truth_z"])
j["ok"] = np.abs(j["dz"]) < 0.005
n_gal_spec = sum(1 for p in (g / "grism/extract1d").glob("spec_1d_*.dat") if int(re.search(r"_ID(\d+)_", p.name).group(1)) in set(gal["ID"]))
lines_in_band = []
res = {"n_galaxies_catalog": int(len(gal)), "n_galaxy_spectra": int(n_gal_spec), "n_candidates": int(len(j)),
       "purity": float(j["ok"].mean()) if len(j) else None, "z_true": list(map(float, j["truth_z"])),
       "z_pipe": list(map(float, j["z"])), "ok": list(map(bool, j["ok"])),
       "dz_rms_ok": float(np.std(j["dz"][j["ok"]])) if j["ok"].any() else None}
for smin in (5, 10, 20):
    s = j["snr"] >= smin
    res[f"purity_snr{smin}"] = [int(s.sum()), float(j["ok"][s].mean()) if s.any() else None]
res["completeness"] = float(j["ok"].sum() / max(n_gal_spec, 1))
clean = np.asarray(j["clean"], bool)
res["clean"] = list(map(bool, clean))
res["purity_clean"] = [int(clean.sum()), float(j["ok"][clean].mean()) if clean.any() else None]
res["purity_flagged"] = [int((~clean).sum()), float(j["ok"][~clean].mean()) if (~clean).any() else None]

# --- completeness vs true line flux (strongest of Ha, [OIII]5008, [OII], Hb in band, from the input SED) ---
from scipy.ndimage import median_filter

ok_ids = set(int(i) for i in j["ID"][j["ok"]])
spec_ids = {int(re.search(r"_ID(\d+)_", p.name).group(1)) for p in (g / "grism/extract1d").glob("spec_1d_*.dat")}
lf, found = [], []
for r in gal:
    if int(r["ID"]) not in spec_ids:
        continue
    m = meta.iloc[int(r["truth_id"])]
    sed = np.asarray(z["galaxy_seds"][f"sim_{int(m['sim']):03d}"][int(m["sed_index"])]) * float(m["flux_scale"])
    excess = sed - median_filter(sed, size=101)
    best = 0.0
    for rest in (6564.61, 5008.24, 3728.48, 4862.68):
        lam = rest * (1 + r["truth_z"]) / 1e4
        if 1.0 < lam < 1.9:
            sel = np.abs(wl - lam) < 0.002
            best = max(best, float(np.sum(excess[sel]) * 2.0))  # 2 A grid -> erg/s/cm^2
    lf.append(best)
    found.append(int(r["ID"]) in ok_ids)
lf, found = np.array(lf), np.array(found)
edges = [0, 1e-17, 3e-17, 1e-16, 3e-16, 1e-13]
res["completeness_vs_lineflux"] = {"edges": edges, "n": [int(((lf >= a) & (lf < b)).sum()) for a, b in zip(edges[:-1], edges[1:])],
                                   "frac": [float(found[(lf >= a) & (lf < b)].mean()) if ((lf >= a) & (lf < b)).any() else None
                                            for a, b in zip(edges[:-1], edges[1:])]}

# --- coadd depth: exposures per 2-D spectrum ----------------------------------
nf = {int(re.search(r"_ID(\d+)_", p.name).group(1)): int(fits.getval(p, "N_COADD")) for p in (g / "grism/extract2d").glob("spec_2d_*_comb.fits")}
res["n_frames_hist"] = {str(k): int(sum(v == k for v in nf.values())) for k in sorted(set(nf.values()))}
gal_spec = spec_ids & set(int(i) for i in gal["ID"])
for k in sorted(set(nf.values())):
    ids = {i for i, v in nf.items() if v == k}
    jj = j[[int(i) in ids for i in j["ID"]]]
    res[f"frames{k}"] = {"n_galaxy_spectra": len(ids & gal_spec), "n_candidates": int(len(jj)), "n_correct": int(jj["ok"].sum())}

# --- flux calibration: galaxies, mean f_lambda 1.2-1.8 um vs input SED ---------
ratios, ratios_opt, mags, sizes = [], [], [], []
for r in join(cat["ID", "mag_ab", "snr", "flux_radius"], gal, keys="ID"):
    f = list((g / "grism/extract1d").glob(f"spec_1d_*_ID{r['ID']}_comb.dat"))
    if not f or r["snr"] < 30:
        continue
    d = read_1d_spectrum(f[0])
    w, fl, fo, ct = (np.asarray(d[c], float) for c in ("wavelength_um", "flux", "flux_opt", "contam"))
    band = (w > 1.2) & (w < 1.8) & np.isfinite(fl)
    if band.sum() < 300 or np.nanmedian(ct[band]) > 0.05 * abs(np.nanmedian(fl[band])):
        continue
    m = meta.iloc[int(r["truth_id"])]
    sed = np.asarray(z["galaxy_seds"][f"sim_{int(m['sim']):03d}"][int(m["sed_index"])]) * float(m["flux_scale"])
    true = np.mean(np.interp(w[band], wl, sed)) / 1e-17
    ratios.append(float(np.nanmean(fl[band]) / true))
    ratios_opt.append(float(np.nanmean(fo[band]) / true))
    mags.append(float(r["mag_ab"]))
    sizes.append(float(r["flux_radius"]))
res.update({"flux_ratio": ratios, "flux_ratio_opt": ratios_opt, "flux_mag": mags, "flux_radius_pix": sizes, "aper": 2,
            "flux_ratio_median": float(np.median(ratios)) if ratios else None,
            "flux_ratio_opt_median": float(np.median(ratios_opt)) if ratios_opt else None})
sz, rb, ro = np.array(sizes), np.array(ratios), np.array(ratios_opt)
res["flux_ratio_vs_size"] = [{"r50_pix": [a, b], "n": int(((sz >= a) & (sz < b)).sum()),
                              "boxcar": float(np.median(rb[(sz >= a) & (sz < b)])) if ((sz >= a) & (sz < b)).any() else None,
                              "optimal": float(np.median(ro[(sz >= a) & (sz < b)])) if ((sz >= a) & (sz < b)).any() else None}
                             for a, b in ((0, 2), (2, 3), (3, 5), (5, 50))]
res["note"] = (f"{n_gal_spec} galaxy spectra → {res['n_candidates']} line candidates; clean flag (contam_frac < 0.3, FWHM < 100 Å): "
               f"{res['purity_clean'][0]} candidates, {100 * (res['purity_clean'][1] or 0):.0f}% correct; flagged: "
               f"{100 * (res['purity_flagged'][1] or 0):.0f}% correct.  σ(Δz/(1+z)) = {res['dz_rms_ok'] or float('nan'):.4f}.  "
               f"Continuum flux / truth: boxcar {res['flux_ratio_median'] or float('nan'):.2f}, optimal {res['flux_ratio_opt_median'] or float('nan'):.2f}.")
out.write_text(json.dumps(res))
print(res["note"])
print({k: v for k, v in res.items() if k.startswith(("purity", "frames")) or k in ("completeness", "flux_ratio_median", "flux_ratio_opt_median",
       "completeness_vs_lineflux", "dz_rms_ok", "n_frames_hist")})

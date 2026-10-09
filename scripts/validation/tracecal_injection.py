"""Trace self-calibration test: perturb the optical model by known per-SCA offsets, recover them from the data.

Runs ``tracecal`` on an already-reduced roman_disperser group (prepared frames,
source lists and direct catalog are reused) with a trace model deliberately
shifted by a random (dx, dy) per SCA.  A correct calibration returns -(dx, dy).

    pixi run python scripts/validation/tracecal_injection.py ../work_rdsim/group_001_RDSIM --out tracecal_injection
"""

import argparse
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table

from romanxyz.grism.sensitivity import Sensitivity
from romanxyz.grism.trace import OpticalModelTrace, TraceCurve
from romanxyz.grism.tracecal import calibrate_traces, select_calibrators

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("group_dir")
ap.add_argument("--out", default="tracecal_injection")
ap.add_argument("--n-workers", type=int, default=8)
args = ap.parse_args()
G = Path(args.group_dir)
FIG = Path(args.out)
FIG.mkdir(parents=True, exist_ok=True)
SURFACE, INK, INK2, BLUE, ORANGE, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#8b8a85"
rng = np.random.default_rng(7)
INJ = {s: (float(rng.uniform(-2, 2)), float(rng.uniform(-25, 25))) for s in range(1, 19)}


class InjectedOM(OpticalModelTrace):
    """Optical model deliberately wrong by a known per-SCA (dx, dy)."""

    def curve(self, sca, x0, y0):
        c = super().curve(sca, x0, y0)
        dx, dy = INJ[int(sca)]
        return TraceCurve(dx=c.dx + dx, dy=c.dy + dy, wave=c.wave)


frames = {p: Path(p) for p in sorted(glob.glob(str(G / "grism/prepared/*_prep.fits")))}
lists = {p: Path(p.replace("/prepared/", "/source_lists/").replace("_prep.fits", "_sources.ecsv")) for p in frames}
cat = Table.read(G / "imaging/catalogs/direct_catalog.ecsv")
sens = Sensitivity({"backend": "optical_model"})
model = InjectedOM()
res = calibrate_traces(frames, lists, cat, model, sens, FIG / "tracecal_demo_offsets.ecsv", {"n_workers": args.n_workers, "max_sources": 40})
rec = {int(r["sca"]): (r["dx_c0"] + 0.5 * (r["dx_cx"] + r["dx_cy"]), r["dy_c0"] + 0.5 * (r["dy_cx"] + r["dy_cy"]), int(r["n_sources"])) for r in res}
inj_dx = np.array([INJ[s][0] for s in rec])
inj_dy = np.array([INJ[s][1] for s in rec])
rec_dx = np.array([rec[s][0] for s in rec])
rec_dy = np.array([rec[s][1] for s in rec])

# example calibrator: the SCA with the largest injected along-dispersion offset
EX = max(INJ, key=lambda k: abs(INJ[k][1]))
key = [p for p in frames if f"SCA{EX:02d}" in p][0]
sl = Table.read(lists[key])
cal = select_calibrators(sl, cat, max_n=5)[0]
img = fits.getdata(key, "SCI")
dxs, dys, wav = model.trace(EX, cal["x0"], cal["y0"])
rows = np.rint(cal["y0"] + dys).astype(int)
ok = (rows >= 0) & (rows < 4088)
cut = np.array([img[r, int(round(x)) - 12:int(round(x)) + 13] for r, x in zip(rows[ok], (cal["x0"] + dxs)[ok])])
prof = np.array([np.nansum(img[r, int(round(x - INJ[EX][0])) - 3:int(round(x - INJ[EX][0])) + 4]) for r, x in zip(rows[ok], (cal["x0"] + dxs)[ok])])

fig = plt.figure(figsize=(16, 6.2), facecolor=SURFACE)
gs = fig.add_gridspec(2, 3, width_ratios=[1.6, 1, 1], height_ratios=[1, 1], wspace=0.28, hspace=0.55)
ax = fig.add_subplot(gs[0, 0])
ax.imshow(cut.T, origin="lower", aspect="auto", extent=[wav[ok][0], wav[ok][-1], -12, 12], cmap="magma",
          vmin=np.percentile(cut, 5), vmax=np.percentile(cut, 99.7))
ax.axhline(0, color="#7fe0ff", lw=0.8, label="model trace")
ax.axhline(-INJ[EX][0], color=ORANGE, lw=0.8, ls="--", label=f"measured centre (Δx = {-INJ[EX][0]:+.2f} px)")
ax.set_title(f"a) one calibrator (SCA{EX}), cut along the deliberately wrong model: centroids → dx", fontsize=10.5, loc="left")
ax.set_ylabel("Δx [px]")
ax.legend(fontsize=8, frameon=True, facecolor="white", loc="upper right")
ax = fig.add_subplot(gs[1, 0])
lam = wav[ok]
for shift, color, label in ((0.0, MUTED, "model as is"), (-INJ[EX][1], BLUE, f"model shifted by dy = {-INJ[EX][1]:+.1f} px")):
    lam_s = np.interp(dys[ok] - shift, dys, wav)
    m = sens(EX, lam_s) * np.abs(np.gradient(lam))
    A = np.vstack([m, m * (lam_s - 1.5)]).T
    c, *_ = np.linalg.lstsq(A, prof, rcond=None)
    ax.plot(dys[ok], A @ c, color=color, lw=1.4, label=label)
ax.plot(dys[ok], prof, color=INK, lw=0.6, alpha=0.6, label="observed counts (±3 px)")
ax.set_xlabel("row along dispersion relative to source [px]")
ax.set_ylabel("e⁻/s")
ax.set_title("b) along dispersion: fit S(λ)·dλ·(a+bλ) to the band edges → dy", fontsize=10.5, loc="left")
ax.legend(fontsize=8, frameon=False, loc="lower center")
for k, (inj, recv, name, lim) in enumerate(((inj_dx, rec_dx, "dx", 2.5), (inj_dy, rec_dy, "dy", 28))):
    ax = fig.add_subplot(gs[:, 1 + k])
    ax.plot([-lim, lim], [lim, -lim], color=MUTED, lw=1)
    ax.scatter(inj, recv, s=36, color=BLUE, ec=SURFACE, lw=0.8)
    resid = recv + inj
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(f"error injected into the model, {name} [px]")
    ax.set_ylabel("correction measured by tracecal [px]")
    ax.set_title(f"c{k + 1}) all 18 SCAs: correction = −error\nwithin {np.mean(resid):+.2f} ± {np.std(resid):.2f} px", fontsize=10.5, loc="left")
fig.savefig(FIG / "tracecal_demo.png", dpi=300, bbox_inches="tight")
summary = {"n_sca": len(rec), "dx_resid_mean": float(np.mean(rec_dx + inj_dx)), "dx_resid_std": float(np.std(rec_dx + inj_dx)),
           "dy_resid_mean": float(np.mean(rec_dy + inj_dy)), "dy_resid_std": float(np.std(rec_dy + inj_dy)),
           "n_sources_median": float(np.median([rec[s][2] for s in rec]))}
(FIG / "tracecal_demo.json").write_text(json.dumps(summary))
print(summary)

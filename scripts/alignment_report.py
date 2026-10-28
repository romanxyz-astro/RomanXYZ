"""How far are the real grism traces from the trace model, SCA by SCA?  (No calibration applied.)

    pixi run python scripts/alignment_report.py <output_root>/<group> [--config <the run's config.yaml>] [--search 400 800]

For every prepared grism frame: the global translation (dx, dy) of the data relative to the model's traces of
the brightest stars (``grism.tracecal.coarse_alignment``), with its significance.  Then whether one common
translation describes all SCAs (a frame or convention mismatch) or the offsets vary across the focal plane
(field dependence: RomanXYZ_cal, ``--per-sca`` if it varies from SCA to SCA).  Writes ``alignment_report.ecsv``
and ``alignment_report.png`` (offsets drawn at each SCA's place in the focal plane) in the group directory.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from romanxyz.config import load_config
from romanxyz.grism.sensitivity import Sensitivity
from romanxyz.grism.trace import build_trace_model
from romanxyz.grism.tracecal import coarse_alignment

ap = argparse.ArgumentParser()
ap.add_argument("group", type=Path)
ap.add_argument("--config", default=None)
ap.add_argument("--search", type=int, nargs=2, default=(400, 800))
ap.add_argument("--n-bright", type=int, default=40)
a = ap.parse_args()
cfg = load_config(a.config) if a.config else load_config()
g = cfg["grism"]
tcfg = {k: v for k, v in g["trace"].items() if k not in ("self_calibrate", "apply_self_calibration", "offsets_file")}
tm, sens = build_trace_model(tcfg), Sensitivity(g["sensitivity"])
cat = Table.read(a.group / "imaging" / "catalogs" / "direct_catalog.ecsv", format="ascii.ecsv")
rows = []
for f in sorted((a.group / "grism" / "prepared").glob("*_prep.fits")):
    sl_path = a.group / "grism" / "source_lists" / f.name.replace("_prep.fits", "_sources.ecsv")
    if not sl_path.exists():
        continue
    sl = Table.read(sl_path, format="ascii.ecsv")
    al = coarse_alignment(fits.getdata(f, "SCI"), sl, cat, tm, sens, n_bright=a.n_bright, search=tuple(a.search), min_sigma=0.0)
    rows.append((int(sl.meta["sca"]), f.name, al["dx"], al["dy"], al["sigma"]))
    print(f"SCA{int(sl.meta['sca']):2d}  dx {al['dx']:+6.0f}  dy {al['dy']:+6.0f}  ({al['sigma']:5.1f} sigma)  {f.name[:40]}")
t = Table(rows=rows, names=["sca", "frame", "dx", "dy", "sigma"])
t.write(a.group / "alignment_report.ecsv", format="ascii.ecsv", overwrite=True)
good = t[t["sigma"] >= 15]
print(f"\n{len(good)} of {len(t)} frames with a clear alignment (>= 15 sigma)")
print("dx (across the dispersion) is the robust number; dy (along it) is degenerate along the trace and only a rough "
      "start (tested on Wang+22: dx within ~40 px of the truth in 2/3 of frames, dy often 100-150 px short).")
for sca in sorted(set(good["sca"])):
    v = good[good["sca"] == sca]
    if len(v) > 1:
        print(f"  SCA{sca:2d}: {len(v)} frames, dx {np.min(v['dx']):+.0f} .. {np.max(v['dx']):+.0f}"
              + ("   <-- frames disagree: treat as unreliable" if np.ptp(v["dx"]) > 40 else ""))
if len(good) >= 2:
    v = np.asarray(good["dx"], float)
    print(f"all SCAs: dx median {np.median(v):+.0f} px, spread (robust rms) {1.4826 * np.median(np.abs(v - np.median(v))):.0f} px, "
          f"range {v.min():+.0f} .. {v.max():+.0f}")
    print("  small spread (< ~20 px): one common offset (frame / convention mismatch); large: field dependent (RomanXYZ_cal)")
try:
    import matplotlib
    import yaml
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from roman_disperser import paths

    centres = yaml.safe_load(open(str(tcfg.get("model_path") or paths.optical_model_path())))["roman"]["detector_model"]["xy_centers"]
    fig, ax = plt.subplots(figsize=(9, 6))
    for r in t:
        xc, yc = centres[int(r["sca"])]
        ax.text(xc, yc - 3, str(r["sca"]), ha="center", va="top", color="0.5")
        if r["sigma"] >= 15:
            ax.annotate("", (xc + r["dx"] / 20.0, yc), (xc, yc), arrowprops=dict(arrowstyle="->", color="C3"))
    ax.set_title("dx (data - model, across the dispersion) per SCA frame; 20 px = 1 mm")
    xy = list(centres.values())
    ax.set_xlim(min(v[0] for v in xy) - 30, max(v[0] for v in xy) + 30)     # text and arrows do not autoscale
    ax.set_ylim(min(v[1] for v in xy) - 30, max(v[1] for v in xy) + 30)
    ax.set_xlabel("MPA x [mm]"); ax.set_ylabel("MPA y [mm]"); ax.set_aspect("equal")
    plt.savefig(a.group / "alignment_report.png", dpi=90, bbox_inches="tight")
except Exception as exc:  # noqa: BLE001 - the table is the product; the figure is a convenience
    print(f"(no figure: {exc})")

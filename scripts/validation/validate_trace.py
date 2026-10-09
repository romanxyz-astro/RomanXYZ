"""Measure bright-star traces in the Wang et al. 2022 grism images and compare with a trace model.

For every star brighter than --mag-max, the trace centre x(y) is found by a wide
(+-100 px) row-by-row peak search, then a clipped straight-line fit; the offset
at the source row and the slope are compared with the model.  This is how the
aXe .conf -> Roman frame mapping in ``AxeConfTrace`` was fixed.

    pixi run python scripts/validate_trace.py --data ../test_data/wang2022a --backend axe_conf
"""

import argparse
import glob
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import uniform_filter1d

from romanxyz.grism.trace import build_trace_model
from romanxyz.io import read_mot


def measure(grism, x0, y0, half=100):
    pts = []
    for yy in np.arange(int(y0) - 560, int(y0) + 220, 8):
        if not 2 <= yy < grism.shape[0] - 3:
            continue
        seg = uniform_filter1d(grism[yy - 2:yy + 3, int(x0) - half:int(x0) + half + 1].sum(0), 3)
        k = int(np.argmax(seg))
        if seg[k] > 20 * np.median(np.abs(seg)) and seg[k] > 1.0:
            pts.append((yy, int(x0) - half + k))
    pts = np.array(pts)
    if len(pts) < 40:
        return None
    keep = np.ones(len(pts), bool)
    for _ in range(5):
        c, *_ = np.linalg.lstsq(np.c_[np.ones(keep.sum()), pts[keep, 0] - y0], pts[keep, 1], rcond=None)
        res = pts[:, 1] - (c[0] + c[1] * (pts[:, 0] - y0))
        keep = np.abs(res) < max(1.5, 3 * np.median(np.abs(res[keep])))
    return (c[0] - x0, c[1]) if keep.sum() >= 30 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../test_data/wang2022a")
    ap.add_argument("--subdir", default="FOV0/roll_0/dither_0x_0y")
    ap.add_argument("--backend", default="axe_conf")
    ap.add_argument("--mag-max", type=float, default=16.6)
    ap.add_argument("--output", default="trace_validation.ecsv")
    args = ap.parse_args()
    data = Path(args.data)
    cfg = {"backend": args.backend, "conf_dir": str(data / "configuration")}
    model = build_trace_model(cfg)
    rows = []
    for sca in range(1, 19):
        d = data / args.subdir / f"SCA{sca}"
        grism = fits.getdata(glob.glob(str(d / "*slitless_final.fits"))[0], "SCI").astype(np.float32) - 0.6
        mot = read_mot(glob.glob(str(d / "MOT*.txt"))[0])
        stars = mot[(mot["MODIMAGE"] == 1) & (mot["MAG_F158W"] < args.mag_max) & (mot["x"] > 150) & (mot["x"] < 3938)
                    & (mot["y"] > 750) & (mot["y"] < 3700)]
        for s in stars:
            m = measure(grism, s["x"], s["y"])
            if m is None or abs(m[1]) > 0.04:
                continue
            dxs, dys, _ = model.trace(sca, s["x"], s["y"])
            pred_off = float(np.interp(0.0, dys, dxs))
            pred_slope = float(np.polyfit(dys, dxs, 1)[0])
            rows.append((sca, int(s["NUMBER"]), float(s["x"]), float(s["y"]), float(s["MAG_F158W"]), m[0], m[1], pred_off, pred_slope))
    t = Table(rows=rows, names=["sca", "id", "x0", "y0", "mag", "meas_offset", "meas_slope", "model_offset", "model_slope"])
    t["d_offset"] = t["meas_offset"] - t["model_offset"]
    t["d_slope"] = t["meas_slope"] - t["model_slope"]
    t.write(args.output, format="ascii.ecsv", overwrite=True)
    mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))  # noqa: E731
    print(f"{args.backend}: N={len(t)} offset median {np.median(t['d_offset']):+.3f} px (robust rms {mad(t['d_offset']):.3f}); "
          f"slope median {np.median(t['d_slope']):+.5f} (robust rms {mad(t['d_slope']):.5f})")


if __name__ == "__main__":
    main()

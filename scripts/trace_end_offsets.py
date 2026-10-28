"""Where do the first-order traces start and end relative to their sources, SCA by SCA?

    pixi run python scripts/trace_end_offsets.py <output_root>/<group> [--scas ...] [--n-bright 400] [--radius 1600]

The sensitivity cuts on (blue) and off (red) steeply, so every bright source's trace has a sharp start and end
at fixed offsets from the source: compact features, unlike the trace itself.  In each prepared grism frame:

1. the step along the dispersion, ``D = s(y + h) - s(y - h)`` of the frame smoothed over 5 columns x 3 rows,
   is positive where a trace starts (blue end, flux rising with y) and negative where it ends (red end);
2. peaks of +D and -D are detected (SEP);
3. for the ``--n-bright`` brightest sources every (peak - source) offset within ``--radius`` is histogrammed,
   weighted by sqrt(flux): the ends of all traces pile up at one offset per end;
4. the model's rows of the half-sensitivity points at each end give the expected offsets.

The two ends give independent corrections; they agree when the model's error is a translation.  Writes
``trace_end_offsets.ecsv`` in the group directory.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import uniform_filter

from romanxyz.grism.sensitivity import Sensitivity
from romanxyz.grism.trace import build_trace_model


def edges(img, h=4, thresh=8.0):
    import sep

    s = uniform_filter(np.nan_to_num(np.asarray(img, float)), size=(3, 5))
    D = np.zeros_like(s)
    D[h:-h] = s[2 * h:] - s[:-2 * h]
    D = np.ascontiguousarray(D, dtype=np.float32)
    rms = 1.4826 * np.median(np.abs(D - np.median(D)))
    out = {}
    for sign, name in ((1, "blue"), (-1, "red")):
        o = sep.extract(sign * D, thresh, err=rms, minarea=6)
        out[name] = (np.asarray(o["x"]), np.asarray(o["y"]))
    return out


def half_points(tm, sens, sca, x0, y0):
    """Detector (dx, dy) of the half-maximum sensitivity points at the blue and red ends of the model trace."""

    dxs, dys, wavs = tm.trace(sca, x0, y0)
    if dxs.size < 10:
        return None
    s = sens(sca, wavs)
    if s.max() <= 0:
        return None
    above = np.where(s >= 0.5 * s.max())[0]
    i, j = above[0], above[-1]
    return (dxs[i], dys[i]), (dxs[j], dys[j])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--scas", type=int, nargs="*")
    ap.add_argument("--n-bright", type=int, default=400)
    ap.add_argument("--radius", type=float, default=1600.0)
    a = ap.parse_args()
    G = a.group
    cat = Table.read(G / "imaging" / "catalogs" / "direct_catalog.ecsv", format="ascii.ecsv")
    flux = {int(r["ID"]): float(r["kron_flux"]) for r in cat if np.isfinite(r["kron_flux"]) and r["kron_flux"] > 0}
    tm = build_trace_model({"backend": "optical_model", "wave_range_um": (0.85, 2.05)})
    sens = Sensitivity({"backend": "optical_model"})
    rows = []
    for f in sorted((G / "grism" / "prepared").glob("*_prep.fits")):
        sl = Table.read(G / "grism" / "source_lists" / f.name.replace("_prep.fits", "_sources.ecsv"), format="ascii.ecsv")
        sca = int(sl.meta["sca"])
        if a.scas and sca not in a.scas:
            continue
        ed = edges(fits.getdata(f, "SCI"))
        sl = sl[[int(i) in flux for i in sl["ID"]]]
        sl = sl[np.argsort([-flux[int(i)] for i in sl["ID"]])[: a.n_bright]]
        sx, sy = np.asarray(sl["x0"], float), np.asarray(sl["y0"], float)
        sw = np.sqrt(np.array([flux[int(i)] for i in sl["ID"]]))
        hp = [half_points(tm, sens, sca, x, y) for x, y in zip(sx, sy)]
        res = {}
        for k, name in enumerate(("blue", "red")):
            ex, ey = ed[name]
            dx, dy = ex[None, :] - sx[:, None], ey[None, :] - sy[:, None]
            m = np.hypot(dx, dy) < a.radius
            b = 4.0
            e = np.arange(-a.radius, a.radius + b, b)
            H, _, _ = np.histogram2d(dy[m], dx[m], bins=[e, e], weights=np.broadcast_to(sw[:, None], dx.shape)[m])
            i, j = np.unravel_index(int(np.argmax(H)), H.shape)
            px, py = e[j] + b / 2, e[i] + b / 2
            near = m & (np.abs(dx - px) < 6) & (np.abs(dy - py) < 6)
            mx, my = float(np.median(dx[near])), float(np.median(dy[near]))
            H2 = H.copy(); H2[max(i - 5, 0):i + 6, max(j - 5, 0):j + 6] = 0
            mod = np.nanmedian(np.array([p[k] for p in hp if p is not None]), axis=0)
            res[name] = (mx, my, int(near.sum()), float(H[i, j] / max(H2.max(), 1e-30)), mod)
        (bx, by, bn, bc, bm), (rx, ry, rn, rc, rm) = res["blue"], res["red"]
        cb, cr = (bx - bm[0], by - bm[1]), (rx - rm[0], ry - rm[1])
        rows.append((sca, f.name, bn, bc, cb[0], cb[1], rn, rc, cr[0], cr[1], ry - by, rm[1] - bm[1]))
        print(f"SCA{sca:2d} {f.name[:14]}: blue end corr ({cb[0]:+6.1f},{cb[1]:+7.1f}) [{bn:3d} pairs, peak/next {bc:4.1f}] | "
              f"red end corr ({cr[0]:+6.1f},{cr[1]:+7.1f}) [{rn:3d}, {rc:4.1f}] | length {ry - by:6.1f} px (model {rm[1] - bm[1]:6.1f})")
    t = Table(rows=rows, names=["sca", "frame", "n_blue", "contrast_blue", "dx_blue", "dy_blue", "n_red", "contrast_red", "dx_red",
                                "dy_red", "length", "length_model"])
    t.write(G / "trace_end_offsets.ecsv", format="ascii.ecsv", overwrite=True)


if __name__ == "__main__":
    main()

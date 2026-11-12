"""Where are the zeroth-order images relative to their sources, SCA by SCA?  (An empirical anchor for the traces.)

    pixi run python scripts/zeroth_order_offsets.py <output_root>/<group> [--scas 1 2 ...] [--n-bright 400]
        [--model-path <model or ..._SCA{sca} template>] [--max-frames-per-sca 3] [--quiet]

1. In every prepared grism frame the long first-order traces are removed by a running median along the
   dispersion (``--trace-box`` rows); what is left that is compact (zeroth orders, emission-line knots, a few
   artefacts) is detected with SEP, without single pixels.
2. For the ``--n-bright`` brightest direct-image sources, every (knot - source) offset within ``--radius`` px
   is histogrammed (weighted by the source flux): the zeroth orders of all sources pile up at one offset.
   The peak, refined by the median of the pairs within 3 px, is the measured zeroth-order offset.
3. The model's zeroth-order position (``order: "0"``, sensitivity-weighted) is evaluated at the same sources,
   and ``measured - model`` is the correction.

Writes ``zeroth_order_offsets.ecsv`` in the group directory: per frame the measured and model offsets, the
correction, the number of pairs in the peak and its contrast against the histogram's background.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import median_filter

from romanxyz.grism.sensitivity import Sensitivity
from romanxyz.grism.trace import build_trace_model


def compact_knots(img, trace_box=61, thresh=5.0):
    import sep

    data = np.nan_to_num(np.asarray(img, float))
    resid = data - median_filter(data, size=(trace_box, 1), mode="nearest")
    resid = np.ascontiguousarray(resid, dtype=np.float32)
    bkg = sep.Background(resid, bw=64, bh=64)
    sub = resid - bkg.back()
    obj = sep.extract(sub, thresh, err=bkg.globalrms, minarea=5)
    keep = (obj["tnpix"] >= 3) & (obj["npix"] < 400)
    return np.asarray(obj["x"][keep]), np.asarray(obj["y"][keep]), np.asarray(obj["flux"][keep])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--scas", type=int, nargs="*")
    ap.add_argument("--n-bright", type=int, default=400)
    ap.add_argument("--radius", type=float, default=1500.0)
    ap.add_argument("--trace-box", type=int, default=61)
    ap.add_argument("--model-path", default=None, help="optical model (a file or ..._SCA{sca} template); default pre-flight")
    ap.add_argument("--max-frames-per-sca", type=int, default=0, help="0: all frames")
    ap.add_argument("--quiet", action="store_true", help="no per-frame lines (no file names); counts and bins only")
    a = ap.parse_args()
    G = a.group
    cat = Table.read(G / "imaging" / "catalogs" / "direct_catalog.ecsv", format="ascii.ecsv")
    flux = {int(r["ID"]): float(r["kron_flux"]) for r in cat if np.isfinite(r["kron_flux"]) and r["kron_flux"] > 0}
    tm0 = build_trace_model({"backend": "optical_model", "order": "0", "model_path": a.model_path, "wave_range_um": (0.9, 2.0)})
    s0 = Sensitivity({"backend": "optical_model", "order": "0"})
    rows = []
    for f in sorted((G / "grism" / "prepared").glob("*_prep.fits")):
        sl = Table.read(G / "grism" / "source_lists" / f.name.replace("_prep.fits", "_sources.ecsv"), format="ascii.ecsv")
        sca = int(sl.meta["sca"])
        if a.scas and sca not in a.scas:
            continue
        if a.max_frames_per_sca and sum(r[0] == sca for r in rows) >= a.max_frames_per_sca:
            continue
        kx, ky, kf = compact_knots(fits.getdata(f, "SCI"), a.trace_box)
        sl = sl[[int(i) in flux for i in sl["ID"]]]
        sl = sl[np.argsort([-flux[int(i)] for i in sl["ID"]])[: a.n_bright]]
        sx, sy = np.asarray(sl["x0"], float), np.asarray(sl["y0"], float)
        sw = np.sqrt(np.array([flux[int(i)] for i in sl["ID"]]))
        dx = kx[None, :] - sx[:, None]
        dy = ky[None, :] - sy[:, None]
        w = np.broadcast_to(sw[:, None], dx.shape)
        m = np.hypot(dx, dy) < a.radius
        b = 4.0
        edges = np.arange(-a.radius, a.radius + b, b)
        H, _, _ = np.histogram2d(dy[m], dx[m], bins=[edges, edges], weights=w[m])
        i, j = np.unravel_index(int(np.argmax(H)), H.shape)
        px, py = edges[j] + b / 2, edges[i] + b / 2
        near = m & (np.abs(dx - px) < 6) & (np.abs(dy - py) < 6)
        mx, my = float(np.median(dx[near])), float(np.median(dy[near]))
        bg = np.median(H[H > 0]) if np.any(H > 0) else 1.0
        contrast = float(H[i, j] / max(bg, 1e-30))
        # model zeroth order at the paired sources
        src = np.where(near.any(axis=1))[0]
        mo = []
        for k in src[:50]:
            dxs, dys, wavs = tm0.trace(sca, sx[k], sy[k])
            if dxs.size:
                ww = s0(sca, wavs)
                if ww.sum() > 0:
                    mo.append((np.sum(ww * dxs) / ww.sum(), np.sum(ww * dys) / ww.sum()))
        mod = np.median(np.array(mo), axis=0) if mo else (np.nan, np.nan)
        rows.append((sca, f.name, len(kx), int(near.sum()), contrast, mx, my, float(mod[0]), float(mod[1]), mx - mod[0], my - mod[1]))
        if not a.quiet:
            print(f"SCA{sca:2d} {f.name[:14]}: {len(kx):5d} knots; zeroth order at ({mx:+7.1f},{my:+7.1f}) px from the source "
              f"[{int(near.sum())} pairs, contrast {contrast:5.1f}]; model ({mod[0]:+7.1f},{mod[1]:+7.1f}); "
                  f"correction ({mx - mod[0]:+6.1f},{my - mod[1]:+6.1f})")
    t = Table(rows=rows, names=["sca", "frame", "n_knots", "n_pairs", "contrast", "dx_meas", "dy_meas", "dx_model", "dy_model",
                                "dx_corr", "dy_corr"])
    t.write(G / "zeroth_order_offsets.ecsv", format="ascii.ecsv", overwrite=True)
    edges = (0.0, 2.0, 5.0, 20.0, np.inf)
    lab = lambda v: "n/a" if not np.isfinite(v) else next(f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">{lo:g}"   # noqa: E731
                                                          for lo, hi in zip(edges[:-1], edges[1:]) if v < hi)
    print("zeroth order, measured - model [px] (median over the SCA's frames; frames with contrast >= 3):")
    print("SCA | frames | dx bin | dy bin")
    for sca in sorted(set(t["sca"])):
        k = (t["sca"] == sca) & (t["contrast"] >= 3)
        print(f"SCA{sca:02d} | {int(k.sum())} | {lab(abs(float(np.median(t['dx_corr'][k]))) if k.any() else np.nan)} | "
              f"{lab(abs(float(np.median(t['dy_corr'][k]))) if k.any() else np.nan)}")


if __name__ == "__main__":
    main()

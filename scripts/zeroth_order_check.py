"""Do the models put the zeroth orders where the data has them?  A search at the predicted position.

    pixi run python scripts/zeroth_order_check.py <output_root>/<group> --models v2=<path or {sca} template> v2b=<...>
        [--scas 1 2 ...] [--max-frames-per-sca 3] [--n-bright 400] [--search 40] [--match 4]

Per grism frame: compact knots are detected after the long first-order traces are removed by a running median along
the dispersion (``--trace-box`` rows).  For the ``--n-bright`` brightest sources of the frame's source list, each model
predicts the zeroth-order position (sensitivity-weighted mean of the order-0 trace); where it falls on the detector,
the nearest knot within ``--search`` px is paired with it.  Per SCA and model:

* ``n_pred``: predictions on the detector; ``n_match``: knots within ``--match`` px of the prediction; ``chance``:
  the number expected by chance from the knot density (``n_pred x density x pi match^2``);
* the peak of the (knot - prediction) offsets within ``--search`` px (2-px histogram): where the zeroth orders sit
  relative to the prediction, as a bin.

A model that places the zeroth orders right has ``n_match`` well above ``chance`` and a peak offset of a few px.
(A blind search for the most common source-knot offset is unreliable: the roman_disperser zeroth order lies about
1400 px from its source, often off the detector, and chance pairs dominate.)  Prints counts and bins only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import median_filter

from romanxyz.grism.sensitivity import Sensitivity
from romanxyz.grism.trace import build_trace_model

NPIX = 4088


def compact_knots(img, trace_box=61, thresh=5.0):
    import sep

    data = np.nan_to_num(np.asarray(img, float))
    resid = data - median_filter(data, size=(trace_box, 1), mode="nearest")
    resid = np.ascontiguousarray(resid, dtype=np.float32)
    bkg = sep.Background(resid, bw=64, bh=64)
    obj = sep.extract(resid - bkg.back(), thresh, err=bkg.globalrms, minarea=5)
    keep = (obj["tnpix"] >= 3) & (obj["npix"] < 400)
    return np.asarray(obj["x"][keep]), np.asarray(obj["y"][keep])


def predicted(tm, sens, sca, xs, ys):
    out = np.full((len(xs), 2), np.nan)
    for k, (x0, y0) in enumerate(zip(xs, ys)):
        dxs, dys, wavs = tm.trace(sca, x0, y0)
        if dxs.size:
            w = sens(sca, wavs)
            if np.sum(w) > 0:
                out[k] = (x0 + np.sum(w * dxs) / np.sum(w), y0 + np.sum(w * dys) / np.sum(w))
    return out


def bin_of(v, edges=(0.0, 2.0, 5.0, 20.0)):
    if not np.isfinite(v):
        return "n/a"
    for lo, hi in zip(edges, edges[1:]):
        if v < hi:
            return f"{lo:g}-{hi:g}"
    return f">{edges[-1]:g}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--models", nargs="+", required=True, help="label=path (path: a model file or ..._SCA{sca} template; "
                                                               "'default' for roman_disperser's pinned model)")
    ap.add_argument("--scas", type=int, nargs="*")
    ap.add_argument("--max-frames-per-sca", type=int, default=3)
    ap.add_argument("--n-bright", type=int, default=400)
    ap.add_argument("--search", type=float, default=40.0)
    ap.add_argument("--match", type=float, default=4.0)
    ap.add_argument("--trace-box", type=int, default=61)
    a = ap.parse_args(argv)

    G = a.group
    models = {}
    for spec in a.models:
        label, path = spec.split("=", 1)
        models[label] = build_trace_model({"backend": "optical_model", "order": "0", "wave_range_um": (0.9, 2.0),
                                           "model_path": None if path == "default" else path})
    s0 = Sensitivity({"backend": "optical_model", "order": "0"})
    cat = Table.read(G / "imaging" / "catalogs" / "direct_catalog.ecsv", format="ascii.ecsv")
    flux = {int(r["ID"]): float(r["kron_flux"]) for r in cat if np.isfinite(r["kron_flux"]) and r["kron_flux"] > 0}
    acc = {}                                    # (sca, label) -> [n_pred, n_match, chance, offsets]
    done = {}
    for f in sorted((G / "grism" / "prepared").glob("*_prep.fits")):
        sl = Table.read(G / "grism" / "source_lists" / f.name.replace("_prep.fits", "_sources.ecsv"), format="ascii.ecsv")
        sca = int(sl.meta["sca"])
        if (a.scas and sca not in a.scas) or done.get(sca, 0) >= a.max_frames_per_sca:
            continue
        done[sca] = done.get(sca, 0) + 1
        kx, ky = compact_knots(fits.getdata(f, "SCI"), a.trace_box)
        density = len(kx) / float(NPIX * NPIX)
        sl = sl[[int(i) in flux for i in sl["ID"]]]
        sl = sl[np.argsort([-flux[int(i)] for i in sl["ID"]])[: a.n_bright]]
        xs, ys = np.asarray(sl["x0"], float), np.asarray(sl["y0"], float)
        for label, tm in models.items():
            p = predicted(tm, s0, sca, xs, ys)
            on = np.isfinite(p[:, 0]) & (p[:, 0] > 5) & (p[:, 0] < NPIX - 5) & (p[:, 1] > 5) & (p[:, 1] < NPIX - 5)
            r = acc.setdefault((sca, label), [0, 0, 0.0, []])
            r[0] += int(on.sum())
            r[2] += float(on.sum() * density * np.pi * a.match ** 2)
            for px, py in p[on]:
                d = np.hypot(kx - px, ky - py)
                if d.size and d.min() < a.search:
                    j = int(np.argmin(d))
                    r[3].append((kx[j] - px, ky[j] - py))
                    r[1] += int(d[j] < a.match)
    labels = list(models)
    print("zeroth order at the predicted position, per SCA: n_pred / n_match (within --match px) / chance; peak offset bin [px]")
    print("SCA | frames | " + " | ".join(f"{m} n_pred | {m} n_match | {m} chance | {m} peak dx/dy" for m in labels))
    good = {m: 0 for m in labels}
    for sca in sorted(done):
        cells = []
        for m in labels:
            n_pred, n_match, chance, offs = acc.get((sca, m), [0, 0, 0.0, []])
            peak = "n/a"
            if len(offs) >= 3:
                o = np.asarray(offs)
                edges = np.arange(-a.search, a.search + 2, 2.0)
                H, _, _ = np.histogram2d(o[:, 0], o[:, 1], bins=[edges, edges])
                i, j = np.unravel_index(int(np.argmax(H)), H.shape)
                peak = f"{bin_of(abs(edges[i] + 1))}/{bin_of(abs(edges[j] + 1))}"
            cells += [str(n_pred), str(n_match), f"{chance:.1f}", peak]
            good[m] += bool(n_match >= max(5, 3 * chance))
        print(f"SCA{sca:02d} | {done[sca]} | " + " | ".join(cells))
    print("SCAs where n_match >= max(5, 3 x chance): " + ", ".join(f"{m} {good[m]}" for m in labels) + f" (of {len(done)})")


if __name__ == "__main__":
    main()

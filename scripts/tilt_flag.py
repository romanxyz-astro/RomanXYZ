"""Tilted-line flag: grism streaks read as emission lines, a flag, never a cut.

A real line is an image of the galaxy at that wavelength, so it is no wider than the galaxy along the dispersion
(and any tilt follows the galaxy's shape); a scattered-light / contamination streak crossing the cutout is a broad
tilted band over most rows, much wider than a compact source.  On the continuum-filtered coadd ``LINE2D`` in a
+- 1.5 FWHM window about the line (3..15 px):

    tilt_nrow    rows where the line is detected (row S/N >= 3; the cutout has 21)
    tilt_slope   slope of the row centroid vs row (px / row; 10 A per px), tilt_snr its significance
    tilt_wratio  line rms width along the dispersion / that of the aligned F146 direct image (ALIGNROLL_F146 coadd)
    tilted_line  tilt_nrow >= 15 and tilt_snr > 5 and |tilt_slope| > 0.3 and tilt_wratio > 1.5

Calibrated by eye on a kinematic candidate list: of the lines tilted at > 5 sigma over >= 15 rows, the broad ones
are streaks and the ones as wide as the galaxy are real.  Known doubtful case: a very bright line with two compact
knots.

    python scripts/tilt_flag.py <group> [tables ...]   (default: emitters_robust.ecsv + quicklook/{kinematic,
                                                        multi_line,broad_line}.ecsv; columns added in place, backup
                                                        <table>.pre_tilt; measurements cached in post/tilt_flags.ecsv)
"""

from __future__ import annotations

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

COLS = ("tilt_nrow", "tilt_slope", "tilt_snr", "tilt_wratio")


def _rms_width(img, x):
    img = np.clip(np.nan_to_num(img), 0, None)
    tot = img.sum()
    if tot <= 0:
        return np.nan
    xm = (img * x).sum() / tot
    return float(np.sqrt((img * (x - xm) ** 2).sum() / tot))


def line_tilt(L, W, j0: int, hw: int, stamp=None) -> dict:
    """Tilt metrics of the line at column ``j0`` (+- ``hw``) of a continuum-filtered 2-D plane ``L`` (weights ``W``)."""

    out = dict(tilt_nrow=0, tilt_slope=np.nan, tilt_snr=np.nan, tilt_wratio=np.nan)
    a, b = max(j0 - hw, 0), min(j0 + hw + 1, L.shape[1])
    if b - a < 3:
        return out
    s = np.nan_to_num(np.asarray(L, float)[:, a:b])
    w = np.asarray(W, float)[:, a:b]
    var = np.where(w > 0, 1.0 / np.where(w > 0, w, 1.0), 0.0)
    F, E = s.sum(1), np.sqrt(var.sum(1))
    det = np.where(E > 0, F / np.maximum(E, 1e-30), 0.0) >= 3
    x = np.arange(a, b, dtype=float)
    pos = np.clip(s, 0, None)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (pos * x).sum(1) / pos.sum(1)
        ce = np.sqrt((var * (x - c[:, None]) ** 2).sum(1)) / np.maximum(pos.sum(1), 1e-30)
    out["tilt_nrow"] = int(det.sum())
    rows = np.flatnonzero(det & np.isfinite(c) & (ce > 0))
    if rows.size >= 4:
        wt = 1.0 / np.maximum(ce[rows], 0.1) ** 2
        A = np.vstack([rows - rows.mean(), np.ones(rows.size)]).T
        cov = np.linalg.inv(A.T @ (A * wt[:, None]))
        p = cov @ (A.T @ (wt * c[rows]))
        out["tilt_slope"], out["tilt_snr"] = float(p[0]), float(abs(p[0]) / np.sqrt(cov[0, 0]))
    if det.any() and stamp is not None:
        dw = _rms_width(np.asarray(stamp, float), np.arange(np.shape(stamp)[1], dtype=float))
        out["tilt_wratio"] = _rms_width(s[det], x) / dw if dw and np.isfinite(dw) else np.nan
    return out


def tilted(t) -> np.ndarray:
    return ((np.asarray(t["tilt_nrow"]) >= 15) & (np.nan_to_num(np.asarray(t["tilt_snr"], float)) > 5)
            & (np.abs(np.nan_to_num(np.asarray(t["tilt_slope"], float))) > 0.3)
            & (np.nan_to_num(np.asarray(t["tilt_wratio"], float)) > 1.5))


def _measure(task):
    sid, cA, path, center_A, fwhm_A = task
    res = {"ID": sid, "cA": cA}
    try:
        with fits.open(path, memmap=True, lazy_load_hdus=True) as h:
            hd = h["LINE2D"].header
            j0 = int(round((center_A / 1e4 - hd["WAVE_1"]) / hd["D_WAVE"]))
            hw = int(np.clip(np.ceil(1.5 * (fwhm_A if np.isfinite(fwhm_A) else 30.0) / (hd["D_WAVE"] * 1e4)), 3, 15))
            try:
                stamp = np.nansum(np.asarray(h["ALIGNROLL_F146"].data, float), 0)
            except KeyError:
                stamp = None
            res.update(line_tilt(h["LINE2D"].data, h["WHT2D"].data, j0, hw, stamp))
    except (OSError, KeyError, ValueError):
        pass
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("group", type=Path)
    ap.add_argument("tables", nargs="*", type=Path)
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--cache", type=Path, default=None, help="measurement cache (default <group>/post/tilt_flags.ecsv)")
    a = ap.parse_args()
    G = a.group
    tables = a.tables or [G / "emitters_robust.ecsv"] + [G / "quicklook" / f"{n}.ecsv" for n in ("kinematic", "multi_line", "broad_line")]
    tables = [p if p.is_absolute() or p.exists() else G / p for p in tables]
    tables = [p for p in tables if p.exists()]
    cache_path = a.cache or G / "post" / "tilt_flags.ecsv"
    cache = {}
    if cache_path.exists():
        for r in Table.read(cache_path, format="ascii.ecsv"):
            cache[(int(r["ID"]), int(r["cA"]))] = {k: r[k] for k in COLS}
    loaded = {p: Table.read(p, format="ascii.ecsv") for p in tables}
    todo = {}
    for t in loaded.values():
        for r in t:
            key = (int(r["ID"]), int(round(float(r["center_A"]))))
            if key not in cache and key not in todo:
                todo[key] = (key[0], key[1], str(G / "grism/extract2d" / str(r["file"]).replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")),
                             float(r["center_A"]), float(r["fwhm_A"]) if "fwhm_A" in t.colnames else np.nan)
    print(f"{len(todo)} lines to measure ({len(cache)} cached)")
    if todo:
        with ProcessPoolExecutor(a.n_workers) as ex:
            for res in ex.map(_measure, list(todo.values()), chunksize=16):
                cache[(res["ID"], res["cA"])] = {k: res.get(k, 0 if k == "tilt_nrow" else np.nan) for k in COLS}
        keys = sorted(cache)
        C = Table({"ID": [k[0] for k in keys], "cA": [k[1] for k in keys],
                   **{c: [cache[k][c] for k in keys] for c in COLS}})
        C["tilted_line"] = tilted(C)
        C.meta["tilt_flag"] = __doc__.split("\n\n")[1].replace("\n", " ")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        C.write(cache_path, format="ascii.ecsv", overwrite=True)
    for p, t in loaded.items():
        bak = p.with_name(p.name + ".pre_tilt")
        if not bak.exists():
            shutil.copy2(p, bak)
        keys = [(int(r["ID"]), int(round(float(r["center_A"])))) for r in t]
        for c in COLS:
            t[c] = [cache.get(k, {}).get(c, np.nan) for k in keys]
        t["tilted_line"] = tilted(t)
        t.meta["tilted_line"] = ("flag, not a cut: broad tilted band over >= 15 rows, > 1.5x the direct image's width "
                                 "(grism streak); scripts/tilt_flag.py")
        t.write(p, format="ascii.ecsv", overwrite=True)
        print(f"{p.name}: {int(t['tilted_line'].sum())} / {len(t)} tilted_line")


if __name__ == "__main__":
    main()

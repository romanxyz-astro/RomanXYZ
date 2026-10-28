"""[OIII] + Halpha emitters found directly in grism frames, independent of the trace zero points.

    pixi run python scripts/oiii_halpha_pairs.py <output_root>/<group> --sca 14 [--snr 5] [--out candidates.ecsv]

1. Continuum removal: each frame is sheared (sub-pixel, linear interpolation) so the tilted traces run along
   columns, a gapped running median along the dispersion (51 rows, central 9 excluded) is subtracted, and the
   frame is sheared back.  Compact emission-line knots survive; continuum traces do not.
2. Knots: SEP detections at ``--snr`` sigma, at least 3 pixels above threshold, not single-pixel
   (peak fraction < 0.7), and dominating their local continuum (continuum <= 0.5 x knot peak: residuals of
   bright traces are rejected).  Only knots seen in every exposure of the SCA (within 2 px) are kept.
3. Pairs: two knots on one trace (offset across the dispersion within 2 px of the trace slope) whose separation
   along the dispersion matches [OIII]5008 -> Halpha for a redshift z, using the model's dispersion
   (``rows(lambda)`` along the model trace at that position).  A wavelength zero-point error moves both lines
   by the same number of rows, so the separation, and z, do not depend on it.
   An [OIII] knot with more than one Halpha solution is dropped as ambiguous.
4. Confirmation: [OIII]4960 at its fixed separation below 5008 (S/N >= 2, flux ratio 0.15-0.6 of 5008).  Hbeta
   is measured when it falls on the detector (reported, not required).

Writes the candidates (positions on the grism frame, z, line S/N, fluxes in counts) and a figure of the best ones.
The host galaxy is not identified here (that needs the trace calibration).
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import median_filter

from romanxyz.grism.trace import build_trace_model

REST = {"Hbeta": 4862.68, "[OIII]4960": 4960.30, "[OIII]5008": 5008.24, "Halpha": 6564.61}


def shear(img, slope, sign=1):
    """Shift every row by sign * slope * (y - centre) px with linear interpolation (straightens tilted traces)."""

    from scipy.ndimage import map_coordinates

    ny, nx = img.shape
    yy, xx = np.mgrid[:ny, :nx].astype(np.float32)
    return map_coordinates(img, [yy, xx + sign * slope * (yy - ny / 2.0)], order=1, mode="nearest")


def line_residual(img, slope, box=51, gap=9):
    """(residual, continuum) on the original pixel grid."""

    data = np.nan_to_num(np.asarray(img, float)).astype(np.float32)
    sh = shear(data, slope, +1)
    fp = np.ones((box, 1), bool)
    fp[box // 2 - gap // 2: box // 2 + gap // 2 + 1] = False
    cont = median_filter(sh, footprint=fp, mode="nearest")
    return shear(sh - cont, slope, -1), shear(cont, slope, -1)


def knots(res, cont, snr, max_cont_ratio=0.5):
    """Compact knots that dominate their local continuum (peak continuum <= max_cont_ratio x knot peak)."""
    import sep

    r = np.ascontiguousarray(res, dtype=np.float32)
    rms = 1.4826 * float(np.median(np.abs(r - np.median(r))))
    o = sep.extract(r, snr, err=rms, minarea=4)
    out = []
    for k in range(len(o)):
        x, y = int(round(o["x"][k])), int(round(o["y"][k]))
        if o["tnpix"][k] < 3 or not (2 <= x < r.shape[1] - 2 and 2 <= y < r.shape[0] - 2):
            continue
        box = np.clip(r[y - 1:y + 2, x - 1:x + 2], 0, None)
        if box.sum() <= 0 or r[y, x] / box.sum() > 0.7:
            continue
        if np.max(cont[y - 1:y + 2, x - 2:x + 3]) > max_cont_ratio * np.max(r[y - 1:y + 2, x - 1:x + 2]):
            continue                                            # on a bright continuum trace: residual, not a line
        out.append((float(o["x"][k]), float(o["y"][k]), float(o["flux"][k]), float(o["flux"][k] / (rms * np.sqrt(max(o["npix"][k], 1))))))
    return np.array(out).reshape(-1, 4), rms


def box_flux(res, x, y, rms, hx=2, hy=2):
    xi, yi = int(round(x)), int(round(y))
    if not (hx <= xi < res.shape[1] - hx and hy <= yi < res.shape[0] - hy):
        return np.nan, np.nan
    b = res[yi - hy:yi + hy + 1, xi - hx:xi + hx + 1]
    return float(b.sum()), float(b.sum() / (rms * np.sqrt(b.size)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--sca", type=int, required=True)
    ap.add_argument("--snr", type=float, default=5.0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    G = a.group
    tm = build_trace_model({"backend": "optical_model", "wave_range_um": (0.85, 2.05)})
    frames = []
    for f in sorted((G / "grism" / "prepared").glob("*_prep.fits")):
        sl = Table.read(G / "grism" / "source_lists" / f.name.replace("_prep.fits", "_sources.ecsv"), format="ascii.ecsv")
        if int(sl.meta["sca"]) == a.sca:
            frames.append(f)
    if not frames:
        raise SystemExit(f"no frames of SCA{a.sca}")
    dxs, dys, wavs = tm.trace(a.sca, 2044.0, 2044.0)
    slope = float(np.median(np.gradient(dxs, dys)))
    res, kn, rmss = [], [], []
    for f in frames:
        r, cont = line_residual(fits.getdata(f, "SCI"), slope)
        k, rms = knots(r, cont, a.snr)
        res.append(r); kn.append(k); rmss.append(rms)
        print(f"{f.name[:14]}: {len(k)} compact knots at >= {a.snr:g} sigma")
    k0 = kn[0]
    keep = np.ones(len(k0), bool)
    for k in kn[1:]:
        if len(k) == 0:
            keep[:] = False
            continue
        d = np.hypot(k0[:, 0][:, None] - k[:, 0][None, :], k0[:, 1][:, None] - k[:, 1][None, :]).min(axis=1)
        keep &= d < 2.0
    k0 = k0[keep]
    print(f"{len(k0)} knots in all {len(frames)} exposures")
    zs = np.arange(0.85, 2.0, 0.0005)
    xs, ys = k0[:, 0], k0[:, 1]
    sheared = xs - slope * ys
    cands = []
    for i in range(len(k0)):
        dyv = ys - ys[i]
        m = (np.abs(sheared - sheared[i]) < 2.0) & (dyv > 150) & (dyv < 600)
        if not m.any():
            continue
        cdx, cdy, cw = tm.trace(a.sca, xs[i], ys[i])           # the model path through this knot (relative shape only)
        rows = lambda lam: np.interp(lam, cw, cdy)            # noqa: E731
        sep_pred = rows(zs * 0 + (1 + zs) * REST["Halpha"] / 1e4) - rows((1 + zs) * REST["[OIII]5008"] / 1e4)
        for j in np.where(m)[0]:
            kz = int(np.argmin(np.abs(sep_pred - dyv[j])))
            if abs(sep_pred[kz] - dyv[j]) > 2.0 or kz in (0, zs.size - 1):
                continue
            z = zs[kz]
            # [OIII]4960 below 5008 at its fixed separation
            d4960 = rows((1 + z) * REST["[OIII]5008"] / 1e4) - rows((1 + z) * REST["[OIII]4960"] / 1e4)
            f49, s49 = [], []
            for r_, rms in zip(res, rmss):
                fl, sn = box_flux(r_, xs[i] - slope * d4960, ys[i] - d4960, rms, hy=1)
                f49.append(fl); s49.append(sn)
            ratio = np.nanmean(f49) / k0[i, 2] if k0[i, 2] > 0 else np.nan
            ok49 = np.nanmin(s49) >= 2.0 and 0.15 <= ratio <= 0.6
            dhb = rows((1 + z) * REST["[OIII]5008"] / 1e4) - rows((1 + z) * REST["Hbeta"] / 1e4)
            fhb, shb = box_flux(res[0], xs[i] - slope * dhb, ys[i] - dhb, rmss[0])
            cands.append((a.sca, xs[i], ys[i], xs[j], ys[j], z, k0[i, 3], k0[j, 3], float(np.nanmin(s49)), ratio, ok49, shb,
                          k0[i, 2], k0[j, 2], k0[j, 2] / k0[i, 2]))
    t = Table(rows=cands or None, names=["sca", "x_oiii", "y_oiii", "x_ha", "y_ha", "z", "snr_oiii", "snr_ha", "snr_4960", "ratio_4960",
                                        "doublet_ok", "snr_hbeta", "flux_oiii", "flux_ha", "ha_over_oiii"],
              dtype=[int] + [float] * 9 + [bool] + [float] * 4)
    t.write((a.out or G / f"oiii_halpha_SCA{a.sca}.ecsv").with_name(f"oiii_halpha_SCA{a.sca}_allpairs.ecsv"), format="ascii.ecsv",
            overwrite=True)
    good = t[t["doublet_ok"]] if len(t) else t
    if len(good):                                  # one [OIII] knot with several Halpha solutions is ambiguous
        key = [(round(x, 1), round(y, 1)) for x, y in zip(good["x_oiii"], good["y_oiii"])]
        from collections import Counter
        cnt = Counter(key)
        good = good[[cnt[k] == 1 for k in key]]
    if len(good):
        good.sort("snr_oiii", reverse=True)
    print(f"{len(t)} knot pairs with the [OIII]5008-Halpha separation; {len(good)} also with the [OIII]4960 doublet partner")
    out = a.out or G / f"oiii_halpha_SCA{a.sca}.ecsv"
    good.write(out, format="ascii.ecsv", overwrite=True)
    for r in good[:15]:
        print(f"  z = {r['z']:.4f}  [OIII]5008 at ({r['x_oiii']:.0f},{r['y_oiii']:.0f}) S/N {r['snr_oiii']:.0f}, Halpha at "
              f"({r['x_ha']:.0f},{r['y_ha']:.0f}) S/N {r['snr_ha']:.0f}, 4960/5008 {r['ratio_4960']:.2f} (S/N {r['snr_4960']:.1f}), "
              f"Hbeta S/N {r['snr_hbeta']:.1f}, Halpha/[OIII] {r['ha_over_oiii']:.2f}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = min(len(good), 6)
        if n:
            fig, ax = plt.subplots(2, n, figsize=(3.2 * n, 10), squeeze=False)
            for c, r in enumerate(good[:n]):
                for e in range(min(2, len(res))):
                    y0, y1 = int(r["y_oiii"] - 80), int(r["y_ha"] + 40)
                    xc = int(round((r["x_oiii"] + r["x_ha"]) / 2))
                    cut = res[e][max(y0, 0):y1, max(xc - 25, 0):xc + 25]
                    v = np.nanpercentile(cut, [5, 99.5])
                    ax[e, c].imshow(cut, origin="lower", cmap="gray", vmin=v[0], vmax=v[1], aspect="auto",
                                    extent=(xc - 25, xc + 25, max(y0, 0), y1))
                    for nm, lam in REST.items():
                        cdx, cdy, cw = tm.trace(a.sca, r["x_oiii"], r["y_oiii"])
                        dd = np.interp((1 + r["z"]) * lam / 1e4, cw, cdy) - np.interp((1 + r["z"]) * REST["[OIII]5008"] / 1e4, cw, cdy)
                        ax[e, c].plot(r["x_oiii"] + slope * dd + 8, r["y_oiii"] + dd, "<", color="C3" if "OIII" in nm else "C0", ms=6)
                    ax[e, c].set_title(f"z={r['z']:.3f} exp{e + 1}\n[OIII] S/N {r['snr_oiii']:.0f}, Ha S/N {r['snr_ha']:.0f}", fontsize=9)
            plt.tight_layout()
            plt.savefig(out.with_suffix(".png"), dpi=70)
            print(f"figure: {out.with_suffix('.png')}")
    except Exception as exc:  # noqa: BLE001
        print(f"(no figure: {exc})")


if __name__ == "__main__":
    main()

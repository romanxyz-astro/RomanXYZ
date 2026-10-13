"""Fit sheared rotating disks to the KL stamp products (``stamps_<group>_ID<id>.fits``) and score shear recovery.

The counterpart of ``kl_fit.py`` for the native-pixel line stamps, and a worked
example of using them: the data are read with ``romanxyz/stamp_reader.py`` only, and
the forward model uses only what each stamp carries --

* ``M = T J^-1`` (sky offset -> stamp pixel) and the dispersion vector
  ``(dxdlam, dydlam)`` at the line, from the ``STAMPS`` table;
* the stamp's 5x oversampled PSF at the line (odd, centred), times a small free
  Gaussian (intrinsic dispersion);
* the stamp's sensitivity at the line (exposures are fitted with one line flux).

Data are ``SCI - CONTAM - CONT`` with variance ``VAR + CONTAMERR^2 + CONTVAR``
(``GrismStamp.combined``).  The model, priors, starting values and scoring are
``kl_fit.py``'s.

    pixi run python scripts/validation/kl_fit_stamps.py ../work_kl/noisy/group_001_KL ../test_data/kl/truth.ecsv --out ../work_kl/fit_stamps_noisy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
from scipy.signal import fftconvolve

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "romanxyz"))
from kl_fit import ETA, NAMES, STEPS, VARIANTS, XI, forecast_summary, observed_shape, score, shear_cov  # noqa: E402
from stamp_reader import read_stamps  # noqa: E402
from make_kl_sim import C_KMS, disk_fields  # noqa: E402


def load_stamps(path, rolls=None, line="Halpha", continuum="pipeline"):
    """Per-stamp arrays for the model; ``continuum='pipeline'`` subtracts CONT, ``'none'`` keeps it (fitted per row)."""

    out = []
    for st in read_stamps(path).select(line=line):
        if rolls is not None and int(st.meta["roll_index"]) not in rolls:
            continue
        d, v, mask = st.combined(decontaminate=True, subtract_continuum=(continuum == "pipeline"))
        x0, y0 = st.line_pixel
        out.append({"data": d, "w": mask / v, "M": st.sky_to_pixel, "disp": st.dispersion, "xl": x0, "yl": y0,
                    "lam_obs": float(st.meta["lam_obs_um"]), "sens": float(st.meta["sens"]), "psf": st.psf,
                    "os": int(st.psf_oversample), "T": st.trace_jacobian, "J": st.pixel_to_sky})
    return out


def render(st, p):
    """Unit-flux line model of one stamp (counts per unit line flux, before the common amplitude)."""

    q = {"g1": p[7], "g2": p[8], "phi": p[5], "inc": np.arccos(np.clip(p[4], 0.05, 0.999)), "r_d": p[3],
         "r_t": 0.4 * p[3], "v_max": p[6]}
    sb, v = disk_fields(XI - p[0], ETA - p[1], q)
    keep = sb > 1e-4 * sb.max()
    sb, v, xi, eta = sb[keep] / sb[keep].sum(), v[keep], XI[keep], ETA[keep]
    dl = (p[2] * (1.0 + v / C_KMS) - st["lam_obs"]) * 1e4                    # A from the stamp's line wavelength
    X = st["xl"] + st["M"][0, 0] * xi + st["M"][0, 1] * eta + st["disp"][0] * dl
    Y = st["yl"] + st["M"][1, 0] * xi + st["M"][1, 1] * eta + st["disp"][1] * dl
    os_ = st["os"]
    n = st["data"].shape[0]
    gx, gy = (X + 0.5) * os_ - 0.5, (Y + 0.5) * os_ - 0.5                     # oversampled sample coordinates
    N = n * os_
    ix, iy = np.floor(gx).astype(int), np.floor(gy).astype(int)
    fx, fy = gx - ix, gy - iy
    idx, val = [], []
    for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        ok = (ix + dx >= 0) & (ix + dx < N) & (iy + dy >= 0) & (iy + dy < N)
        idx.append((iy[ok] + dy) * N + ix[ok] + dx)
        val.append(sb[ok] * wgt[ok])
    img = np.bincount(np.concatenate(idx), np.concatenate(val), minlength=N * N).reshape(N, N)
    # convolve only the occupied box (padded by the PSF half-width and the extra blur)
    pad = st["psf"].shape[0] // 2 + int(np.ceil(4 * max(p[9], 0.0) * os_)) + 1
    ys, xs = np.nonzero(img)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, N)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, N)
    sub = fftconvolve(img[y0:y1, x0:x1], st["psf"], mode="full")            # odd, centred PSF: no shift
    h = st["psf"].shape[0] // 2
    out = np.zeros((N + 2 * h, N + 2 * h))
    out[y0:y0 + sub.shape[0], x0:x0 + sub.shape[1]] = sub
    img = out[h:h + N, h:h + N]
    if p[9] > 0.02:
        img = gaussian_filter(img, p[9] * os_, mode="constant")
    return st["sens"] * img.reshape(n, os_, n, os_).sum(axis=(1, 3))


def residuals(p, stamps, prior, continuum="pipeline"):
    models = [render(s, p) for s in stamps]
    if continuum == "rows":   # profile out a constant per stamp row
        cleaned = []
        for s, m in zip(stamps, models):
            w = s["w"]
            sw = np.clip(w.sum(axis=1, keepdims=True), 1e-300, None)
            cleaned.append((m - (w * m).sum(axis=1, keepdims=True) / sw, s["data"] - (w * s["data"]).sum(axis=1, keepdims=True) / sw, w))
    else:
        cleaned = [(m, s["data"], s["w"]) for s, m in zip(stamps, models)]
    num = sum(np.sum(w * m * d) for m, d, w in cleaned)
    den = sum(np.sum(w * m * m) for m, d, w in cleaned)
    flux = num / den if den > 0 else 0.0
    res = [((d - flux * m) * np.sqrt(w)).ravel() for m, d, w in cleaned]
    if prior is not None:
        res.append(np.atleast_1d((p[6] - prior[0]) / prior[1]))
    return np.concatenate(res), flux


def jacobian(p, stamps, prior, continuum):
    cols = []
    for k in range(p.size):
        a, b = p.copy(), p.copy()
        a[k] += STEPS[k]
        b[k] -= STEPS[k]
        cols.append((residuals(a, stamps, prior, continuum)[0] - residuals(b, stamps, prior, continuum)[0]) / (2 * STEPS[k]))
    return np.array(cols).T


def covariance(p, stamps, prior, continuum):
    J = jacobian(p, stamps, prior, continuum)
    F = J.T @ J
    scale = np.sqrt(np.clip(np.diag(F), 1e-300, None))
    try:
        return np.linalg.inv(F / np.outer(scale, scale)) / np.outer(scale, scale)
    except np.linalg.LinAlgError:
        return np.full(F.shape, np.inf)


def fit_galaxy(task):
    path, truth, variant, tf_scatter, seed, continuum = task
    rng = np.random.default_rng(seed)
    rolls = None if variant["rolls"] == "all" else set(variant["rolls"])
    stamps = load_stamps(path, rolls, continuum=continuum)
    if not stamps or any(s["psf"] is None for s in stamps):
        return None
    if not variant.get("trace_jacobian", True):
        for s in stamps:
            s["M"] = np.linalg.inv(s["J"])
    lam_guess = truth["line_um_guess"]
    prior = (truth["v_max"] * np.exp(rng.normal(0.0, tf_scatter)), tf_scatter * truth["v_max"]) if variant["tf"] else None
    best = None
    for phi0 in (truth["phi_guess"], truth["phi_guess"] + np.pi):
        x0 = np.array([0.0, 0.0, lam_guess, truth["r_d_guess"], truth["cos_i_guess"], phi0, prior[0] if prior else 150.0, 0.0, 0.0, 0.2])
        lo = [-0.5, -0.5, lam_guess - 0.003, 0.08, 0.1, phi0 - 2.0, 10.0, -0.4, -0.4, 0.0]
        hi = [0.5, 0.5, lam_guess + 0.003, 1.2, 0.98, phi0 + 2.0, 600.0, 0.4, 0.4, 1.0]
        try:
            r = least_squares(lambda q: residuals(q, stamps, prior, continuum)[0], x0, bounds=(lo, hi),
                              jac=lambda q: jacobian(q, stamps, prior, continuum),
                              x_scale=[0.05, 0.05, 1e-4, 0.05, 0.05, 0.1, 20.0, 0.02, 0.02, 0.1], max_nfev=100)
        except Exception:  # noqa: BLE001
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return None
    p = best.x
    cov = covariance(p, stamps, prior, continuum)
    err = np.sqrt(np.clip(np.diag(cov), 0, None))
    cpx = shear_cov(cov, p[5])
    out = {"ID": int(truth["ID"]), "variant": variant["name"], "n_exp": len(stamps), "chi2": 2 * best.cost,
           "ndof": int(best.fun.size - p.size - 1), "line_flux_fit": residuals(p, stamps, prior, continuum)[1],
           "g_plus_err": float(np.sqrt(cpx[0, 0])), "g_cross_err": float(np.sqrt(cpx[1, 1]))}
    for k, name in enumerate(NAMES):
        out[name] = float(p[k])
        out[name + "_err"] = float(err[k])
    return out


def forecast_galaxy(task):
    """Fisher errors at the true parameters (noise from the stamps' variance), as ``kl_fit.forecast_galaxy``."""

    path, truth, variant, tf_scatter, _, continuum = task
    rolls = None if variant["rolls"] == "all" else set(variant["rolls"])
    stamps = load_stamps(path, rolls, continuum=continuum)
    if not stamps or any(s["psf"] is None for s in stamps):
        return None
    if not variant.get("trace_jacobian", True):
        for s in stamps:
            s["M"] = np.linalg.inv(s["J"])
    pt = np.array([0.0, 0.0, truth["line_um"], truth["r_d"], np.cos(truth["inc"]), truth["phi"], truth["v_max"],
                   truth["g1"], truth["g2"], 0.1])
    prior = (truth["v_max"], tf_scatter * truth["v_max"]) if variant["tf"] else None
    cov = covariance(pt, stamps, prior, continuum)
    cpx = shear_cov(cov, truth["phi"])
    return {"ID": int(truth["ID"]), "variant": variant["name"], "line_flux": truth["line_flux"], "inc_deg": np.degrees(truth["inc"]),
            "sigma_g_plus": float(np.sqrt(cpx[0, 0])), "sigma_g_cross": float(np.sqrt(cpx[1, 1])),
            "sigma_v_max": float(np.sqrt(cov[6, 6])), "sigma_phi_deg": float(np.degrees(np.sqrt(cov[5, 5])))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("group_dir")
    ap.add_argument("truth")
    ap.add_argument("--out", default="kl_fit_stamps")
    ap.add_argument("--tf-scatter", type=float, default=0.10)
    ap.add_argument("--continuum", choices=["pipeline", "rows"], default="pipeline",
                    help="subtract the pipeline CONT plane, or fit a constant per stamp row instead")
    ap.add_argument("--mode", choices=["fit", "forecast"], default="fit")
    ap.add_argument("--forecast", help="kl_forecast.ecsv: score pulls with Fisher errors at the truth")
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--ids", type=int, nargs="*")
    ap.add_argument("--variants", nargs="*")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    truth = Table.read(args.truth, format="ascii.ecsv")
    variants = [v for v in VARIANTS if not args.variants or v["name"] in args.variants]
    tasks = []
    for t in truth:
        if args.ids and int(t["ID"]) not in args.ids:
            continue
        hits = list((Path(args.group_dir) / "grism/stamps").glob(f"stamps_*_ID{int(t['ID'])}.fits"))
        if not hits:
            continue
        info = {name: float(t[name]) for name in ("ID", "v_max", "line_flux", "line_um", "r_d", "inc", "phi", "g1", "g2")}
        info.update(observed_shape(t))
        info["line_um_guess"] = _line_guess(hits[0])
        for k, v in enumerate(variants):
            tasks.append((str(hits[0]), info, v, args.tf_scatter, 1000 * int(t["ID"]) + k, args.continuum))
    from concurrent.futures import ProcessPoolExecutor

    func = fit_galaxy if args.mode == "fit" else forecast_galaxy
    with ProcessPoolExecutor(args.n_workers) as pool:
        rows = [r for r in pool.map(func, tasks, chunksize=1) if r is not None]
    res = Table(rows=rows)
    res.write(out / f"kl_{args.mode}.ecsv", format="ascii.ecsv", overwrite=True)
    fc_path = Path(args.forecast) if args.forecast else None
    forecast = Table.read(fc_path, format="ascii.ecsv") if fc_path and fc_path.exists() else None
    summary = score(res, truth, forecast) if args.mode == "fit" else forecast_summary(res)
    (out / f"summary_{args.mode}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def _line_guess(path):
    """Line wavelength from the emission centroid along the dispersion, averaged over the stamps (rolls cancel the morphology)."""

    lams = []
    for st in read_stamps(path).select(line="Halpha"):
        d, _, m = st.combined()
        x0, y0 = st.line_pixel
        yy, xx = np.mgrid[:d.shape[0], :d.shape[1]]
        w = np.clip(np.where(m & (np.hypot(xx - x0, yy - y0) < 8), d, 0.0), 0.0, None)
        if w.sum() > 0:
            lams.append(st.meta["lam_obs_um"] + ((w * yy).sum() / w.sum() - y0) / st.meta["dydlam"] * 1e-4)
    return float(np.mean(lams))


if __name__ == "__main__":
    main()

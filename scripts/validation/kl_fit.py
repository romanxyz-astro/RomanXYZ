"""Fit sheared rotating-disk models to RomanXYZ per-exposure 2-D spectra and score shear / kinematic recovery.

For every galaxy of a reduced ``make_kl_sim.py`` scene, all exposures' ``SPEC2D-i``
cutouts are fitted jointly with a forward model built only from what the product
provides:

* the sky-plane model: thin exponential disk (r_d, inclination, angle phi), arctan
  rotation curve (v_max, r_t = 0.4 r_d), Halpha at systemic wavelength lambda_c,
  lensed by a constant shear (g1, g2);
* per exposure: the sky -> detector Jacobian ``JAC11..22``, the trace position and
  wavelength of every row (``WAVE-i``: wavelength, xs, ys, dlam) and the trace
  Jacobian (``t_xx..t_yy``), which maps a sky offset and a velocity into a cutout
  pixel; the roman_disperser PSF at the line's trace position and wavelength,
  times a small free Gaussian (cutout interpolation, intrinsic dispersion);
* a straight-line continuum in every cutout row, solved linearly with the line flux.

The likelihood uses ``WHT2D-i``.  Variants: both roll angles or one roll only, with
or without a Tully-Fisher-like prior on v_max (fractional scatter ``--tf-scatter``).

    pixi run python scripts/validation/kl_fit.py ../work_kl/noisy/group_001_KL ../test_data/kl/truth.ecsv --out ../work_kl/fit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
from make_kl_sim import C_KMS, disk_fields  # noqa: E402

GRID = np.arange(-2.2, 2.2001, 0.0275)        # sky grid [arcsec], 1/4 native pixel
XI, ETA = (a.ravel() for a in np.meshgrid(GRID, GRID, indexing="xy"))
OS = 4                                          # model oversampling (= the PSF payload's)
HALF_ROWS = 22                                  # fitted rows either side of the line
NAMES = ["xi0", "eta0", "lam_c", "r_d", "cos_i", "phi", "v_max", "g1", "g2", "sigma_extra"]
_PSF_PAYLOADS: dict = {}


def attach_psf(exps, lam_um):
    """Store the oversampled roman_disperser PSF (axes: detector x, y) at the line's trace position."""

    from roman_disperser import paths, psf_model
    from roman_disperser.elements import GRISM

    for e in exps:
        sca = e["sca"]
        if sca not in _PSF_PAYLOADS:
            _PSF_PAYLOADS[sca] = psf_model.get_or_make_psf_payload(detector=f"WFI{sca:02d}", order="1", element=GRISM,
                                                                   cache_dir=str(paths.psf_cache_dir()), verbose=False)
        x = float(np.interp(lam_um, e["wave"], e["xs"])) + 1.0
        y = float(np.interp(lam_um, e["wave"], e["ys"])) + 1.0
        psf = np.asarray(psf_model.interpolate_psf(_PSF_PAYLOADS[sca], x, y, lam_um), float).T
        e["psf"] = psf / psf.sum()


def load_exposures(path, rolls=None):
    """Per-exposure arrays needed by the model, from one ``spec_2d_*_comb.fits``."""

    from romanxyz.grism.spec2d import open_2d

    out = []
    with open_2d(path) as h:
        for i in range(int(h[0].header["N_COADD"])):
            hdr = h[f"SPEC2D-{i}"].header
            if rolls is not None and round(float(hdr["ROLL"])) not in rolls:
                continue
            w = h[f"WAVE-{i}"].data
            out.append({"spec": np.asarray(h[f"SPEC2D-{i}"].data, float), "wht": np.asarray(h[f"WHT2D-{i}"].data, float),
                        "wave": np.asarray(w["wavelength"], float), "xs": np.asarray(w["xs"], float), "ys": np.asarray(w["ys"], float),
                        "dlam": np.asarray(w["dlam"], float), "frac": np.asarray(w["frac"], float),
                        "T": np.stack([[w["t_xx"], w["t_xy"]], [w["t_yx"], w["t_yy"]]]).transpose(2, 0, 1).astype(float),
                        "J": np.array([[hdr["JAC11"], hdr["JAC12"]], [hdr["JAC21"], hdr["JAC22"]]], float), "roll": float(hdr["ROLL"]),
                        "sca": int(hdr["SCA"])})
    return out


def render(exp, p, rows):
    """Unit-flux line model of one exposure on cutout rows ``rows`` (aperture x len(rows))."""

    q = {"g1": p[7], "g2": p[8], "phi": p[5], "inc": np.arccos(np.clip(p[4], 0.05, 0.999)), "r_d": p[3],
         "r_t": 0.4 * p[3], "v_max": p[6]}
    sb, v = disk_fields(XI - p[0], ETA - p[1], q)
    keep = sb > 1e-4 * sb.max()
    sb, v, xi, eta = sb[keep], v[keep], XI[keep] - p[0], ETA[keep] - p[1]
    sb = sb / sb.sum()
    dpx = np.linalg.solve(exp["J"], np.vstack([xi + p[0], eta + p[1]]))       # detector offsets from the catalog position
    lam = p[2] * (1.0 + v / C_KMS)
    wave = exp["wave"]
    T = np.stack([np.interp(lam, wave, exp["T"][:, a, b]) for a in range(2) for b in range(2)]).reshape(2, 2, -1)
    X = np.interp(lam, wave, exp["xs"]) + T[0, 0] * dpx[0] + T[0, 1] * dpx[1]
    Y = np.interp(lam, wave, exp["ys"]) + T[1, 0] * dpx[0] + T[1, 1] * dpx[1]
    row = Y - exp["ys"][0]
    val = sb / np.interp(row, np.arange(wave.size), exp["dlam"])
    # render on absolute detector columns, then cut every row exactly as extract_2d_spec does:
    # value_k = (1 - w) I[floor(xs) - 10 + k] + w I[floor(xs) - 9 + k], w = frac
    base = np.floor(exp["xs"][rows]).astype(int) - 10
    c0 = int(base.min())
    n_col, n_row = int(base.max()) - c0 + 22, rows.size
    gx = (X - c0 + 0.5) * OS - 1.0       # -0.5 more compensates the 'same'-convolution shift of the even PSF
    gy = (row - rows[0] + 0.5) * OS - 1.0
    img = np.zeros((n_col * OS, n_row * OS))
    ix, iy = np.floor(gx).astype(int), np.floor(gy).astype(int)
    fx, fy = gx - ix, gy - iy
    for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        ok = (ix + dx >= 0) & (ix + dx < img.shape[0]) & (iy + dy >= 0) & (iy + dy < img.shape[1])
        np.add.at(img, (ix[ok] + dx, iy[ok] + dy), val[ok] * wgt[ok])
    img = fftconvolve(img, exp["psf"], mode="same")
    if p[9] > 0.02:
        img = gaussian_filter(img, p[9] * OS, mode="constant")
    det = img.reshape(n_col, OS, n_row, OS).sum(axis=(1, 3))
    k = np.arange(21)[:, None]
    jj = np.arange(n_row)[None, :]
    lo = det[base[None, :] - c0 + k, jj]
    hi = det[base[None, :] - c0 + k + 1, jj]
    f = exp["frac"][rows][None, :]
    return (1.0 - f) * lo + f * hi


_LAST: dict = {}


def decompose(p, exps, windows):
    """Per exposure: (continuum-subtracted data, best-scaled line model, weights) at parameters ``p``."""

    residuals(p, exps, windows, None)
    return [(dd, _LAST["flux"] * md, w) for md, dd, w in _LAST["cleaned"]]


def residuals(p, exps, windows, prior):
    """Weighted residuals with the line flux and per-row continua solved linearly."""

    models = [render(e, p, rows) for e, rows in zip(exps, windows)]
    # linear part: one line flux + (offset, slope) per cutout row and exposure
    blocks, rhs, wts = [], [], []
    for e, rows, m in zip(exps, windows, models):
        d, w = e["spec"][:, rows], e["wht"][:, rows]
        w = np.where(np.isfinite(d), w, 0.0)
        blocks.append(m)
        rhs.append(np.nan_to_num(d))
        wts.append(w)
    # profile out the continua: for each row, project data and model onto the complement of [1, t]
    num, den, cleaned = 0.0, 0.0, []
    for m, d, w in zip(blocks, rhs, wts):
        t = np.linspace(-1, 1, m.shape[1])
        B = np.stack([np.ones_like(t), t])
        md, dd = np.empty_like(m), np.empty_like(d)
        for k in range(m.shape[0]):
            W = w[k]
            G = (B * W) @ B.T + 1e-12 * np.eye(2)
            md[k] = m[k] - B.T @ np.linalg.solve(G, (B * W) @ m[k])
            dd[k] = d[k] - B.T @ np.linalg.solve(G, (B * W) @ d[k])
        num += np.sum(w * md * dd)
        den += np.sum(w * md * md)
        cleaned.append((md, dd, w))
    flux = num / den if den > 0 else 0.0
    _LAST["flux"], _LAST["cleaned"] = flux, cleaned
    res = [((dd - flux * md) * np.sqrt(w)).ravel() for md, dd, w in cleaned]
    if prior is not None:
        res.append(np.atleast_1d((p[6] - prior[0]) / prior[1]))
    return np.concatenate(res), flux


STEPS = np.array([0.005, 0.005, 2e-5, 0.005, 0.005, 0.005, 2.0, 0.003, 0.003, 0.02])   # central-difference steps


def jacobian(p, exps, windows, prior):
    cols = []
    for k in range(p.size):
        a, b = p.copy(), p.copy()
        a[k] += STEPS[k]
        b[k] -= STEPS[k]
        cols.append((residuals(a, exps, windows, prior)[0] - residuals(b, exps, windows, prior)[0]) / (2 * STEPS[k]))
    return np.array(cols).T


def covariance(p, exps, windows, prior):
    """Parameter covariance from the Fisher matrix (residuals are already noise-weighted)."""

    J = jacobian(p, exps, windows, prior)
    F = J.T @ J
    # a true inverse: an (almost) exact degeneracy -- e.g. g+ with inclination and size when
    # v_max is free -- must show up as a huge variance, not be projected out as by a pseudo-inverse
    scale = np.sqrt(np.clip(np.diag(F), 1e-300, None))
    try:
        return np.linalg.inv(F / np.outer(scale, scale)) / np.outer(scale, scale)
    except np.linalg.LinAlgError:
        return np.full(F.shape, np.inf)


def shear_cov(cov, phi):
    """Covariance of (g+, gx) relative to the major axis at ``phi``."""

    c, s = np.cos(2 * phi), np.sin(2 * phi)
    R = np.array([[c, s], [-s, c]])
    return R @ cov[7:9, 7:9] @ R.T


def prepare(path, truth, variant):
    rolls = None if variant["rolls"] == "all" else set(variant["rolls"])
    exps = load_exposures(path, rolls)
    if not exps:
        return None, None
    lam = truth["line_um_guess"]
    attach_psf(exps, lam)
    if not variant.get("trace_jacobian", True):
        for e in exps:
            e["T"] = np.broadcast_to(np.eye(2), e["T"].shape).copy()
    windows = []
    for e in exps:
        jc = int(np.argmin(np.abs(e["wave"] - lam)))
        windows.append(np.arange(max(jc - HALF_ROWS, 0), min(jc + HALF_ROWS + 1, e["wave"].size)))
    return exps, windows


def fit_galaxy(task):
    path, truth, variant, tf_scatter, seed = task
    rng = np.random.default_rng(seed)
    exps, windows = prepare(path, truth, variant)
    if exps is None:
        return None
    lam_guess = truth["line_um_guess"]
    prior = None
    if variant["tf"]:
        prior = (truth["v_max"] * np.exp(rng.normal(0.0, tf_scatter)), tf_scatter * truth["v_max"])
    best = None
    phi_obs = truth["phi_guess"]
    for phi0 in (phi_obs, phi_obs + np.pi):
        x0 = np.array([0.0, 0.0, lam_guess, truth["r_d_guess"], truth["cos_i_guess"], phi0,
                       prior[0] if prior else 150.0, 0.0, 0.0, 0.2])
        lo = [-0.5, -0.5, lam_guess - 0.003, 0.08, 0.1, phi0 - 2.0, 10.0, -0.4, -0.4, 0.0]
        hi = [0.5, 0.5, lam_guess + 0.003, 1.2, 0.98, phi0 + 2.0, 600.0, 0.4, 0.4, 1.0]
        try:
            r = least_squares(lambda q: residuals(q, exps, windows, prior)[0], x0, bounds=(lo, hi),
                              jac=lambda q: jacobian(q, exps, windows, prior),
                              x_scale=[0.05, 0.05, 1e-4, 0.05, 0.05, 0.1, 20.0, 0.02, 0.02, 0.1], max_nfev=100)
        except Exception:  # noqa: BLE001
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return None
    p = best.x
    cov = covariance(p, exps, windows, prior)
    err = np.sqrt(np.clip(np.diag(cov), 0, None))
    cpx = shear_cov(cov, p[5])
    out = {"ID": int(truth["ID"]), "variant": variant["name"], "n_exp": len(exps), "chi2": 2 * best.cost,
           "ndof": int(best.fun.size - p.size - 1), "line_flux_fit": residuals(p, exps, windows, prior)[1],
           "g_plus_err": float(np.sqrt(cpx[0, 0])), "g_cross_err": float(np.sqrt(cpx[1, 1]))}
    for k, name in enumerate(NAMES):
        out[name] = float(p[k])
        out[name + "_err"] = float(err[k])
    return out


def forecast_galaxy(task):
    """Fisher errors at the true parameters (noise from WHT2D-i), for every variant."""

    path, truth, variant, tf_scatter, _ = task
    exps, windows = prepare(path, truth, variant)
    if exps is None:
        return None
    pt = np.array([0.0, 0.0, truth["line_um"], truth["r_d"], np.cos(truth["inc"]), truth["phi"], truth["v_max"],
                   truth["g1"], truth["g2"], 0.1])
    prior = (truth["v_max"], tf_scatter * truth["v_max"]) if variant["tf"] else None
    cov = covariance(pt, exps, windows, prior)
    cpx = shear_cov(cov, truth["phi"])
    return {"ID": int(truth["ID"]), "variant": variant["name"], "line_flux": truth["line_flux"], "inc_deg": np.degrees(truth["inc"]),
            "sigma_g_plus": float(np.sqrt(cpx[0, 0])), "sigma_g_cross": float(np.sqrt(cpx[1, 1])),
            "sigma_v_max": float(np.sqrt(cov[6, 6])), "sigma_phi_deg": float(np.degrees(np.sqrt(cov[5, 5])))}


def shear_components(g1, g2, phi):
    """(g+, gx) relative to the major axis at angle phi (counter-clockwise from +xi)."""

    return g1 * np.cos(2 * phi) + g2 * np.sin(2 * phi), -g1 * np.sin(2 * phi) + g2 * np.cos(2 * phi)


VARIANTS = [{"name": "2 rolls + TF prior", "rolls": "all", "tf": True},
            {"name": "2 rolls, no prior", "rolls": "all", "tf": False},
            {"name": "1 roll + TF prior", "rolls": [0], "tf": True},
            {"name": "2 rolls + TF, no trace Jacobian", "rolls": "all", "tf": True, "trace_jacobian": False}]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("group_dir")
    ap.add_argument("truth")
    ap.add_argument("--out", default="kl_fit")
    ap.add_argument("--mode", choices=["fit", "forecast"], default="fit")
    ap.add_argument("--tf-scatter", type=float, default=0.10, help="fractional v_max prior width (Tully-Fisher scatter)")
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--ids", type=int, nargs="*")
    ap.add_argument("--variants", nargs="*", help="subset of variant names")
    ap.add_argument("--forecast", help="kl_forecast.ecsv: score pulls with Fisher errors at the truth")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    truth = Table.read(args.truth, format="ascii.ecsv")
    variants = [v for v in VARIANTS if not args.variants or v["name"] in args.variants]
    tasks = []
    for t in truth:
        if args.ids and int(t["ID"]) not in args.ids:
            continue
        hits = list((Path(args.group_dir) / "grism/extract2d").glob(f"spec_2d_*_ID{int(t['ID'])}_comb.fits"))
        if not hits:
            continue
        info = {name: float(t[name]) for name in ("ID", "v_max", "line_flux", "line_um", "r_d", "inc", "phi", "g1", "g2")}
        # starting values from what a direct image measures -- the moments of the sheared, PSF-blurred
        # image -- and from the coadded line; never the intrinsic (unsheared) shape
        info.update(observed_shape(t))
        info["line_um_guess"] = _line_guess(hits[0])
        for k, v in enumerate(variants):
            tasks.append((str(hits[0]), info, v, args.tf_scatter, 1000 * int(t["ID"]) + k))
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


def forecast_summary(res):
    out = {}
    for v in sorted(set(res["variant"])):
        sel = res[res["variant"] == v]
        out[v] = {f"{f:.1e}": {k: float(np.median(sel[k][sel["line_flux"] == f])) for k in
                               ("sigma_g_plus", "sigma_g_cross", "sigma_v_max", "sigma_phi_deg")} for f in np.unique(sel["line_flux"])}
    return out


def observed_shape(t, psf_sigma_arcsec: float = 0.066):
    """Axis ratio, angle and size from second moments of the lensed image (+ Gaussian PSF), as a direct image gives."""

    q = {"g1": t["g1"], "g2": t["g2"], "phi": t["phi"], "inc": t["inc"], "r_d": t["r_d"], "r_t": t["r_t"], "v_max": t["v_max"]}
    sb, _ = disk_fields(XI, ETA, q)
    w = sb / sb.sum()
    ixx = np.sum(w * XI ** 2) + psf_sigma_arcsec ** 2
    iyy = np.sum(w * ETA ** 2) + psf_sigma_arcsec ** 2
    ixy = np.sum(w * XI * ETA)
    lam = np.linalg.eigvalsh([[ixx, ixy], [ixy, iyy]])
    return {"phi_guess": float(0.5 * np.arctan2(2 * ixy, ixx - iyy)), "cos_i_guess": float(np.clip(np.sqrt(lam[0] / lam[1]), 0.2, 0.95)),
            "r_d_guess": float(np.sqrt(lam[1] / 3.0))}


def _line_guess(path):
    """Halpha wavelength from the peak of the coadded LINE2D (what the line search would give)."""

    with fits.open(path) as h:
        line = np.asarray(h["LINE2D"].data, float)
        wave = h["LINE2D"].header["WAVE_1"] + np.arange(line.shape[1]) * h["LINE2D"].header["D_WAVE"]
    prof = np.nansum(line[7:14], axis=0)
    prof[(wave < 1.2) | (wave > 1.8)] = -np.inf
    return float(wave[int(np.argmax(prof))])


def score(res, truth, forecast=None):
    t = {int(r["ID"]): r for r in truth}
    fc = {}
    if forecast is not None:
        fc = {(int(r["ID"]), str(r["variant"])): (float(r["sigma_g_plus"]), float(r["sigma_g_cross"])) for r in forecast}
    summary = {}
    for name in [v["name"] for v in VARIANTS]:
        sel = res[res["variant"] == name]
        if len(sel) == 0:
            continue
        a = []
        for r in sel:
            tr = t[int(r["ID"])]
            gp_t, gx_t = shear_components(tr["g1"], tr["g2"], tr["phi"])
            gp, gx = shear_components(r["g1"], r["g2"], tr["phi"])
            sp, sx = fc.get((int(r["ID"]), name), (r["g_plus_err"], r["g_cross_err"]))
            a.append((tr["line_flux"], gp_t, gx_t, gp, gx, sp, sx, r["v_max"], tr["v_max"]))
        a = np.array(a)
        d = {"n": len(a)}
        for key, it, im, ie in (("g_plus", 1, 3, 5), ("g_cross", 2, 4, 6)):
            dev = a[:, im] - a[:, it]
            d[key] = {"median_bias": float(np.median(dev)), "rms": float(np.std(dev)), "median_sigma": float(np.median(a[:, ie])),
                      "pull_std": float(np.std(dev / a[:, ie])), "pull_mad": float(1.4826 * np.median(np.abs(dev / a[:, ie])))}
            d[key]["by_flux"] = {f"{f:.1e}": {"rms": float(np.std(dev[a[:, 0] == f])), "median_sigma": float(np.median(a[a[:, 0] == f, ie])),
                                              "bias": float(np.median(dev[a[:, 0] == f]))} for f in np.unique(a[:, 0])}
        d["v_max_ratio_median"] = float(np.median(a[:, 7] / a[:, 8]))
        d["v_max_ratio_rms"] = float(np.std(a[:, 7] / a[:, 8]))
        summary[name] = d
    return summary


if __name__ == "__main__":
    main()

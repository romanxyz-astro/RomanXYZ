"""Score a reduced injection simulation: wavelength accuracy, noise model and flux recovery.

Expects two reductions of the same scene (see ``make_injection_sim.py``): one
of the noisy exposures and one of the noiseless exposures, run with the same
configuration.  Writes ``summary.json`` and figures into ``--out``.

    pixi run python scripts/validation/validate_injection.py NOISY_GROUP_DIR NOISELESS_GROUP_DIR TRUTH.ecsv --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.optimize import curve_fit

from romanxyz.grism.extract1d import read_1d_spectrum
from romanxyz.grism.spec2d import open_2d


def gauss(x, a, c, s, b):
    return a * np.exp(-0.5 * ((x - c) / s) ** 2) + b


def fit_line(wave_um, flux, err, guess_um, half_window_um=0.012):
    """Gaussian centroid (um) of the line nearest ``guess_um``, its 1-sigma error, amplitude and width."""

    sel = np.abs(wave_um - guess_um) < half_window_um
    sel &= np.isfinite(flux) & np.isfinite(err) & (err > 0)
    if sel.sum() < 6:
        return np.nan, np.nan, np.nan, np.nan
    x, y, e = wave_um[sel], flux[sel], err[sel]
    p0 = [np.nanmax(y), x[np.nanargmax(y)], 0.0012, 0.0]
    try:
        p, cov = curve_fit(gauss, x, y, p0=p0, sigma=e, absolute_sigma=True, maxfev=4000)
    except Exception:  # noqa: BLE001
        return np.nan, np.nan, np.nan, np.nan
    if not (np.all(np.isfinite(cov)) and abs(p[1] - guess_um) < half_window_um and 0.0003 < abs(p[2]) < 0.006):
        return np.nan, np.nan, np.nan, np.nan
    return float(p[1]), float(np.sqrt(cov[1, 1])), float(p[0]), float(abs(p[2]))


def robust_std(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (np.abs(x) < 10)]
    return float(np.std(x)) if x.size > 2 else None


def frame_1d(hdul, idx, half=2):
    """Boxcar of LINE2D-i over the central rows on the frame's native wavelength grid, with exact errors."""

    line = np.asarray(hdul[f"LINE2D-{idx}"].data, float)
    wht = np.asarray(hdul[f"WHT2D-{idx}"].data, float)
    covx = np.asarray(hdul[f"COVX2D-{idx}"].data, float)
    wave = np.asarray(hdul[f"WAVE-{idx}"].data["wavelength"], float)
    c = (line.shape[0] - 1) // 2
    rows = slice(c - half, c + half + 1)
    with np.errstate(divide="ignore"):
        var = np.where(wht > 0, 1.0 / np.where(wht > 0, wht, 1), np.inf)
    flux = np.nansum(line[rows], axis=0)
    v = np.sum(var[rows], axis=0) + 2 * np.sum(covx[c - half:c + half], axis=0)
    return wave, flux, np.sqrt(v)


def spec2d_file(group, sid):
    hits = list((group / "grism/extract2d").glob(f"spec_2d_*_ID{sid}_comb.fits"))
    return hits[0] if hits else None


def spec1d_file(group, sid):
    hits = list((group / "grism/extract1d").glob(f"spec_1d_*_ID{sid}_comb.dat"))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("noisy")
    ap.add_argument("noiseless")
    ap.add_argument("truth")
    ap.add_argument("--out", default="injection_validation")
    ap.add_argument("--shifted", help="noiseless reduction whose catalog was shifted by --shift-pix along y")
    ap.add_argument("--shift-pix", type=float, default=0.5)
    args = ap.parse_args()
    noisy, clean, out = Path(args.noisy), Path(args.noiseless), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    truth = Table.read(args.truth, format="ascii.ecsv")
    summary: dict = {}

    # ---------------------------------------------------------------- wavelengths
    rows = []
    for t in truth[truth["kind"] != "blank"]:
        fn, fc = spec2d_file(noisy, t["ID"]), spec2d_file(clean, t["ID"])
        if fn is None or fc is None:
            continue
        with open_2d(fn) as hn, open_2d(fc) as hc:
            n_frames = int(hn[0].header["N_COADD"])
            for i in range(n_frames):
                w, f, e = frame_1d(hn, i)
                wc, fcl, ec = frame_1d(hc, i)
                lam_n, sig_n, amp, _ = fit_line(w, f, e, t["line_um"])
                lam_c, _, _, _ = fit_line(wc, fcl, np.full_like(fcl, np.nanmedian(e)), t["line_um"])
                wv = hn[f"WAVE-{i}"].data
                k = int(np.argmin(np.abs(wv["wavelength"] - t["line_um"])))
                rows.append((int(t["ID"]), t["kind"], i, t["line_um"], lam_n, sig_n, lam_c, float(hn[f"SPEC2D-{i}"].header["Y0"] % 1.0),
                             float(wv["frac"][k]), float(wv["dlam"][k]), float(wv["wave_err_pos"][k]), amp / np.nanmedian(e)))
    W = Table(rows=rows, names=["ID", "kind", "frame", "true_um", "meas_um", "sigma_um", "noiseless_um", "y_phase", "x_frac",
                                "dlam_A", "wave_err_pos_um", "peak_snr"])
    W.write(out / "wavelength_frames.ecsv", format="ascii.ecsv", overwrite=True)
    good = np.isfinite(W["meas_um"]) & np.isfinite(W["noiseless_um"])
    dl_noiseless = (W["noiseless_um"] - W["true_um"])[good] * 1e4  # A
    pulls = ((W["meas_um"] - W["noiseless_um"]) / W["sigma_um"])[good]
    summary["wavelength_per_frame"] = {
        "n": int(good.sum()),
        "noiseless_bias_A": float(np.median(dl_noiseless)),
        "noiseless_scatter_A": float(1.4826 * np.median(np.abs(dl_noiseless - np.median(dl_noiseless)))),
        "noiseless_bias_pix": float(np.median(dl_noiseless / W["dlam_A"][good])),
        "noisy_minus_noiseless_pull_std": float(np.std(pulls[np.abs(pulls) < 10])),
        # the Gaussian-fit covariance is only reliable for well-detected lines
        "pull_std_peak_snr_gt8": robust_std(pulls[W["peak_snr"][good] > 8]),
        "pull_std_peak_snr_le8": robust_std(pulls[W["peak_snr"][good] <= 8]),
        "median_line_centroid_error_A": float(np.median(W["sigma_um"][good]) * 1e4),
    }
    for kind in ("point", "disk"):
        m = good & (W["kind"] == kind)
        d = (W["noiseless_um"] - W["true_um"])[m] * 1e4
        summary["wavelength_per_frame"][f"noiseless_bias_A_{kind}"] = float(np.median(d)) if m.any() else None
        summary["wavelength_per_frame"][f"noiseless_scatter_A_{kind}"] = float(np.std(d)) if m.any() else None

    # coadded 1-D (optimal and boxcar) line centroids
    crow = []
    for t in truth[truth["kind"] != "blank"]:
        f1 = spec1d_file(noisy, t["ID"])
        f1c = spec1d_file(clean, t["ID"])
        if f1 is None or f1c is None:
            continue
        s, sc = read_1d_spectrum(f1), read_1d_spectrum(f1c)
        w = np.asarray(s["wavelength_um"], float)
        for est, lf, le in (("optimal", "line_flux_opt", "fluxerr_opt"), ("boxcar", "line_flux", "fluxerr")):
            lam, sig, amp, _ = fit_line(w, np.asarray(s[lf], float), np.asarray(s[le], float), t["line_um"])
            lam_c, _, _, _ = fit_line(w, np.asarray(sc[lf], float), np.full(len(w), np.nanmedian(s[le])), t["line_um"])
            crow.append((int(t["ID"]), t["kind"], est, t["line_um"], lam, sig, lam_c, amp / np.nanmedian(s[le])))
    C = Table(rows=crow, names=["ID", "kind", "estimator", "true_um", "meas_um", "sigma_um", "noiseless_um", "peak_snr"])
    C.write(out / "wavelength_coadd.ecsv", format="ascii.ecsv", overwrite=True)
    for est in ("optimal", "boxcar"):
        m = (C["estimator"] == est) & np.isfinite(C["meas_um"]) & np.isfinite(C["noiseless_um"])
        d = (C["noiseless_um"] - C["true_um"])[m] * 1e4
        p = ((C["meas_um"] - C["noiseless_um"]) / C["sigma_um"])[m]
        summary[f"wavelength_coadd_{est}"] = {"n": int(m.sum()), "noiseless_bias_A": float(np.median(d)),
                                             "noiseless_scatter_A": float(np.std(d)), "pull_std": float(np.std(p[np.abs(p) < 10])),
                                             "pull_std_peak_snr_gt8": robust_std(p[C["peak_snr"][m] > 8]),
                                             "median_centroid_error_A": float(np.median(C["sigma_um"][m]) * 1e4)}

    # ---------------------------------------------------------------- noise model
    pix_pulls, pix_pulls_coadd, cov_ratio_num, cov_ratio_den = [], [], 0.0, 0.0
    oned = {"boxcar": [], "optimal": [], "boxcar_nocov": []}
    for t in truth:
        fn, fc = spec2d_file(noisy, t["ID"]), spec2d_file(clean, t["ID"])
        if fn is None or fc is None:
            continue
        with open_2d(fn) as hn, open_2d(fc) as hc:
            for i in range(int(hn[0].header["N_COADD"])):
                d = hn[f"SPEC2D-{i}"].data.astype(float) - hc[f"SPEC2D-{i}"].data.astype(float)
                wht = hn[f"WHT2D-{i}"].data.astype(float)
                ok = (wht > 0) & np.isfinite(d)
                if t["kind"] == "blank":
                    pix_pulls.append((d * np.sqrt(wht))[ok])
                    cov_pred = hn[f"COVX2D-{i}"].data[:-1].astype(float)
                    prod = d[:-1] * d[1:]
                    okc = ok[:-1] & ok[1:]
                    cov_ratio_num += prod[okc].sum()
                    cov_ratio_den += cov_pred[okc].sum()
            d = hn["SPEC2D"].data.astype(float) - hc["SPEC2D"].data.astype(float)
            wht = hn["WHT2D"].data.astype(float)
            ok = (wht > 0) & np.isfinite(d)
            if t["kind"] == "blank":
                pix_pulls_coadd.append((d * np.sqrt(wht))[ok])
        f1, f1c = spec1d_file(noisy, t["ID"]), spec1d_file(clean, t["ID"])
        if f1 is None or f1c is None:
            continue
        s, sc = read_1d_spectrum(f1), read_1d_spectrum(f1c)
        for est, fl, fe in (("boxcar", "flux", "fluxerr"), ("optimal", "flux_opt", "fluxerr_opt")):
            p = (np.asarray(s[fl], float) - np.asarray(sc[fl], float)) / np.asarray(s[fe], float)
            oned[est].append(p[np.isfinite(p)])
    pp = np.concatenate(pix_pulls) if pix_pulls else np.array([])
    pc = np.concatenate(pix_pulls_coadd) if pix_pulls_coadd else np.array([])
    summary["noise"] = {
        "frame_pixel_pull_std": float(np.std(pp)) if pp.size else None,
        "coadd_pixel_pull_std": float(np.std(pc)) if pc.size else None,
        "frame_covx_empirical_over_predicted": float(cov_ratio_num / cov_ratio_den) if cov_ratio_den else None,
        "boxcar_1d_pull_std": float(np.std(np.concatenate(oned["boxcar"]))) if oned["boxcar"] else None,
        "optimal_1d_pull_std": float(np.std(np.concatenate(oned["optimal"]))) if oned["optimal"] else None,
    }

    # ---------------------------------------------------------------- flux recovery (noiseless)
    frows = []
    for t in truth[truth["kind"] != "blank"]:
        f1c = spec1d_file(clean, t["ID"])
        if f1c is None:
            continue
        sc = read_1d_spectrum(f1c)
        w = np.asarray(sc["wavelength_um"], float)
        band = (w > 1.15) & (w < 1.85) & (np.abs(w - t["line_um"]) > 0.01)
        box = np.nanmedian(np.asarray(sc["flux"], float)[band]) / t["cont_flam_1e17"]
        opt = np.nanmedian(np.asarray(sc["flux_opt"], float)[band]) / t["cont_flam_1e17"]
        line = np.asarray(sc["line_flux_opt"], float)
        near = np.abs(w - t["line_um"]) < 0.006
        lflux = np.nansum(line[near]) * np.nanmedian(np.diff(w)) * 1e4 * 1e-17 / t["line_flux"]
        frows.append((int(t["ID"]), t["kind"], float(t["r_e_arcsec"]), box, opt, lflux))
    F = Table(rows=frows, names=["ID", "kind", "r_e_arcsec", "cont_ratio_boxcar", "cont_ratio_optimal", "line_ratio_optimal"])
    F.write(out / "flux_recovery.ecsv", format="ascii.ecsv", overwrite=True)
    for kind in ("point", "disk"):
        m = F["kind"] == kind
        summary[f"flux_{kind}"] = {k: float(np.median(F[k][m])) for k in ("cont_ratio_boxcar", "cont_ratio_optimal", "line_ratio_optimal")}

    # ---------------------------------------------------------------- position error -> wavelength
    if args.shifted:
        ratio = []
        for t in truth[truth["kind"] != "blank"]:
            fa, fb = spec2d_file(clean, t["ID"]), spec2d_file(Path(args.shifted), t["ID"])
            if fa is None or fb is None:
                continue
            with open_2d(fa) as ha, open_2d(fb) as hb:
                for i in range(int(ha[0].header["N_COADD"])):
                    wa, sa, _ = frame_1d(ha, i)
                    wb, sb, _ = frame_1d(hb, i)
                    la = fit_line(wa, sa, np.ones_like(sa), t["line_um"])[0]
                    lb = fit_line(wb, sb, np.ones_like(sb), t["line_um"])[0]
                    k = int(np.argmin(np.abs(wa - t["line_um"])))
                    ratio.append(-(lb - la) * 1e4 / (args.shift_pix * ha[f"WAVE-{i}"].data["dlam"][k]))
        ratio = np.array(ratio)
        ratio = ratio[np.isfinite(ratio)]
        # 1.0 means a y error of d pixels moves every wavelength by d * dlambda/dy, the law behind wave_err_pos
        summary["position_shift"] = {"shift_pix": args.shift_pix, "n": int(ratio.size),
                                     "shift_over_dlam_dy_median": float(np.median(ratio)), "std": float(np.std(ratio))}

    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    make_figures(W, C, F, pp, pc, oned, out)


def make_figures(W, C, F, pp, pc, oned, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    good = np.isfinite(W["meas_um"]) & np.isfinite(W["noiseless_um"])
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    d = (W["noiseless_um"] - W["true_um"]) * 1e4
    for kind, color in (("point", "#2a78d6"), ("disk", "#eb6834")):
        m = good & (W["kind"] == kind)
        axs[0].scatter(W["y_phase"][m], d[m], s=14, color=color, label=kind)
    axs[0].axhline(0, color="0.5", lw=0.8)
    axs[0].set_xlabel("sub-pixel phase of the source position (y0 mod 1)")
    axs[0].set_ylabel("noiseless measured − true λ [Å]")
    axs[0].legend(frameon=False)
    axs[0].set_title("per-frame wavelength zero point")
    x = np.linspace(-5, 5, 200)
    for data, label, color in ((pp, "frame pixels (blank)", "#2a78d6"), (pc, "coadd pixels (blank)", "#eb6834")):
        if data.size:
            axs[1].hist(np.clip(data, -5, 5), bins=60, density=True, histtype="step", color=color, label=f"{label}: σ={np.std(data):.3f}")
    axs[1].plot(x, np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi), color="0.3", lw=0.8, ls="--", label="N(0,1)")
    axs[1].set_xlabel("(noisy − noiseless) × √WHT")
    axs[1].legend(frameon=False, fontsize=8)
    axs[1].set_title("2-D noise pulls")
    for est, color in (("boxcar", "#2a78d6"), ("optimal", "#eb6834")):
        if oned[est]:
            v = np.concatenate(oned[est])
            axs[2].hist(np.clip(v, -5, 5), bins=60, density=True, histtype="step", color=color, label=f"{est}: σ={np.std(v):.3f}")
    axs[2].plot(x, np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi), color="0.3", lw=0.8, ls="--")
    axs[2].set_xlabel("(noisy − noiseless) / err  (1-D)")
    axs[2].legend(frameon=False, fontsize=8)
    axs[2].set_title("1-D noise pulls")
    fig.tight_layout()
    fig.savefig(out / "injection_validation.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()

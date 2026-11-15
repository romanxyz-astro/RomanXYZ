"""Data-quality reference of a reduced group: how well the traces and wavelengths are known.

* :func:`centring_test`: bright compact stars must peak at the centre of their 2-D cutouts (pass: > 80 % of
  stars brighter than ``mag_pass`` within +-1 px);
* :func:`trace_performance_figure`: the scatter of the per-star trace measurements about the fitted field model,
  across and along the dispersion, per SCA; the centring test against magnitude; same stars in two exposures;
* :func:`distortion_figure`: the measured trace offsets over the focal plane (each SCA's field model on the sky),
  their variation within each SCA (the distortion) as arrows;
* :func:`quality_summary`: the numbers behind them, per SCA, as JSON and text.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from ..grism.trace import APPLIED_STATUSES, field_value


def _profile_offset(path):
    from scipy.optimize import curve_fit

    with fits.open(path, memmap=True, lazy_load_hdus=True) as h:
        s, w = np.nan_to_num(h["SPEC2D"].data.astype(float)), np.nan_to_num(h["WHT2D"].data.astype(float))
        c = np.nan_to_num(h["CONTAM2D"].data.astype(float)) if "CONTAM2D" in h else 0.0
        from ..grism.extract2d import frame_header, frame_indices

        scas = [int(fh["SCA"]) for fh in (frame_header(h, k) for k in frame_indices(h)) if fh is not None and "SCA" in fh]
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = np.nansum((s - c) * w, axis=1) / np.nansum(w, axis=1)
    rows = np.arange(prof.size)
    ok = np.isfinite(prof)
    if ok.sum() < 5 or not np.nanmax(prof) > 0:
        return np.nan, np.nan, scas
    p0 = [np.nanmax(prof), rows[np.nanargmax(prof)], 1.2, np.nanmedian(prof)]
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p, _ = curve_fit(lambda x, a, m, sg, b: a * np.exp(-0.5 * ((x - m) / sg) ** 2) + b, rows[ok], prof[ok], p0=p0, maxfev=2000)
    except Exception:  # noqa: BLE001
        return np.nan, np.nan, scas
    if not (p[0] > 0 and 0.3 < abs(p[2]) < 5):
        return np.nan, np.nan, scas
    return float(p[1] - (prof.size - 1) / 2.0), float(abs(p[2])), scas


def centring_test(group: Path, catalog: Table | None = None, min_snr: float = 50.0, max_radius: float = 2.5) -> Table:
    """Cross-dispersion offset of the profile peak from the cutout centre for compact, unsaturated catalog
    sources with direct S/N >= ``min_snr`` (Gaussian over the whole contamination-subtracted, weighted profile)."""

    group = Path(group)
    cat = catalog if catalog is not None else Table.read(group / "imaging/catalogs/direct_catalog.ecsv", format="ascii.ecsv")
    sel = (cat["snr"] >= min_snr) & (cat["flux_radius"] <= max_radius)
    if "saturated" in cat.colnames:
        sel &= ~np.asarray(cat["saturated"], bool)
    mag = {int(r["ID"]): float(r["mag_ab"]) for r in cat[sel]}
    rows = []
    for f in sorted((group / "grism/extract2d").glob("spec_2d_*_comb.fits")):
        m = re.search(r"_ID(\d+)_comb", f.name)
        if not m or int(m.group(1)) not in mag:
            continue
        off, sig, scas = _profile_offset(f)
        rows.append((int(m.group(1)), scas[0] if scas else -1, mag[int(m.group(1))], off, sig))
    return Table(rows=rows or None, names=["ID", "sca", "mag_ab", "offset_pix", "sigma_pix"], dtype=[int, int, float, float, float])


def centring_stats(t: Table, mag_pass: float = 20.0) -> dict:
    good = np.isfinite(np.asarray(t["offset_pix"], float))
    o, m = np.asarray(t["offset_pix"], float), np.asarray(t["mag_ab"], float)
    out = {"n": int(good.sum()), "mag_pass": mag_pass, "by_mag": [], "by_sca": {}}
    for lo in np.arange(np.floor(np.nanmin(m)) if good.any() else 17, 24, 1.0):
        k = good & (m >= lo) & (m < lo + 1)
        if k.sum() >= 5:
            out["by_mag"].append({"mag": [float(lo), float(lo + 1)], "n": int(k.sum()), "median": float(np.median(o[k])),
                                  "within_1px": float(np.mean(np.abs(o[k]) <= 1))})
    bright = good & (m < mag_pass)
    for sca in sorted(set(int(s) for s in t["sca"])):
        k = bright & (np.asarray(t["sca"]) == sca)
        if k.any():
            out["by_sca"][sca] = {"n": int(k.sum()), "within_1px": float(np.mean(np.abs(o[k]) <= 1)), "median": float(np.median(o[k]))}
    out["bright_within_1px"] = float(np.mean(np.abs(o[bright]) <= 1)) if bright.any() else np.nan
    out["pass"] = bool(out["by_sca"]) and all(v["within_1px"] > 0.8 for v in out["by_sca"].values())
    return out


def _residuals(group: Path):
    """Per-star tracecal measurements of well-measured calibrators minus the SCA's field model."""

    from ..grism.tracecal import well_measured

    tc = Path(group) / "grism/tracecal"
    sol = Table.read(tc / "trace_offsets.ecsv", format="ascii.ecsv")
    src = Table.read(tc / "trace_offsets_per_source.ecsv", format="ascii.ecsv")
    out = {}
    for r in sol:
        if str(r["status"]) not in APPLIED_STATUSES:
            continue
        sca = int(r["sca"])
        u = src[src["sca"] == sca]
        u = u[well_measured(u["n_rows"])]
        cx = [float(r[f"dx_{t}"]) if f"dx_{t}" in sol.colnames else 0.0 for t in ("c0", "cx", "cy", "cxx", "cxy", "cyy")]
        cy = [float(r[f"dy_{t}"]) if f"dy_{t}" in sol.colnames else 0.0 for t in ("c0", "cx", "cy", "cxx", "cxy", "cyy")]
        rx = np.asarray(u["dx"], float) - field_value(cx, u["x0"], u["y0"])
        ry = np.asarray(u["dy"], float) - field_value(cy, u["x0"], u["y0"])
        out[sca] = {"dx": rx[np.isfinite(rx) & (np.abs(rx) < 3 * max(float(r["dx_rms"]), 0.3))],
                    "dy": ry[np.isfinite(ry) & (np.abs(ry) < 3 * max(float(r["dy_rms"]), 0.5))],
                    "coef_dx": cx, "coef_dy": cy, "status": str(r["status"])}
    return sol, src, out


def _pair_differences(src: Table) -> np.ndarray:
    d = []
    by = {}
    for r in src:
        if np.isfinite(r["dy"]):
            by.setdefault((int(r["sca"]), int(r["ID"])), []).append(float(r["dy"]))
    for v in by.values():
        d.extend(np.asarray(v[1:]) - v[0])
    return np.asarray(d)


def dispersion_A_per_pix(trace_model, sca: int) -> float:
    dxs, dys, wav = trace_model.trace(sca, 2044.0, 2044.0)
    return float(np.median(np.abs(np.gradient(wav * 1e4, dys)))) if dys.size > 2 else np.nan


def trace_performance_figure(group: Path, out: Path, centring: Table | None = None, dpi: int = 300) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sol, src, res = _residuals(group)
    scas = sorted(res)
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    allx = np.concatenate([res[s]["dx"] for s in scas]) if scas else np.array([])
    ally = np.concatenate([res[s]["dy"] for s in scas]) if scas else np.array([])
    for a, v, lab, rng in ((ax[0, 0], allx, "across the dispersion (dx)", 2.0), (ax[0, 1], ally, "along the dispersion (dy)", 5.0)):
        a.hist(v, bins=np.linspace(-rng, rng, 61), color="0.3")
        sig = 1.4826 * np.median(np.abs(v - np.median(v))) if v.size else np.nan
        a.set_title(f"star - field model, {lab}: N {v.size}, robust sigma {sig:.2f} px", fontsize=10)
        a.set_xlabel("residual [px]")
    w = 0.38
    xs = np.arange(len(scas))
    ax[0, 2].bar(xs - w / 2, [np.std(res[s]["dx"]) for s in scas], w, label="dx rms", color="C0")
    ax[0, 2].bar(xs + w / 2, [np.std(res[s]["dy"]) for s in scas], w, label="dy rms", color="C1")
    for x, s in zip(xs, scas):
        ax[0, 2].text(x, 0.02, f"{res[s]['dy'].size}", ha="center", va="bottom", fontsize=6, rotation=90, color="w")
    ax[0, 2].set_xticks(xs, [str(s) for s in scas], fontsize=7)
    ax[0, 2].set_xlabel("SCA (number in bar: stars used)")
    ax[0, 2].set_ylabel("residual rms [px]")
    ax[0, 2].legend(fontsize=8)
    ax[0, 2].set_title("per SCA", fontsize=10)
    if centring is not None and len(centring):
        o, m = np.asarray(centring["offset_pix"], float), np.asarray(centring["mag_ab"], float)
        g = np.isfinite(o)
        ax[1, 0].scatter(m[g], o[g], s=2, color="0.4", alpha=0.4, rasterized=True)
        bins = np.arange(np.floor(np.nanmin(m[g])), 24.01, 0.5)
        mids, frac = [], []
        for lo in bins[:-1]:
            k = g & (m >= lo) & (m < lo + 0.5)
            if k.sum() >= 5:
                mids.append(lo + 0.25); frac.append(np.mean(np.abs(o[k]) <= 1))
        ax[1, 0].set_ylim(-4, 4); ax[1, 0].axhspan(-1, 1, color="C2", alpha=0.12)
        ax[1, 0].set_xlabel("direct-image AB mag"); ax[1, 0].set_ylabel("profile peak - cutout centre [px]")
        t2 = ax[1, 0].twinx()
        t2.plot(mids, frac, "C3-o", ms=3); t2.set_ylim(0, 1.02); t2.set_ylabel("fraction within +-1 px", color="C3")
        t2.axhline(0.8, color="C3", ls=":", lw=0.8)
        ax[1, 0].set_title("centring test: compact unsaturated stars in their 2-D cutouts", fontsize=10)
        st = centring_stats(centring)
        ss = sorted(st["by_sca"])
        ax[1, 1].bar(range(len(ss)), [st["by_sca"][s]["within_1px"] for s in ss], color="C2")
        ax[1, 1].axhline(0.8, color="k", ls=":", lw=0.8)
        ax[1, 1].set_xticks(range(len(ss)), [str(s) for s in ss], fontsize=7)
        ax[1, 1].set_ylim(0, 1.02); ax[1, 1].set_xlabel("SCA"); ax[1, 1].set_ylabel(f"stars m < {st['mag_pass']:g} within +-1 px")
        ax[1, 1].set_title(f"centring per SCA (pass > 80 %): {'PASS' if st['pass'] else 'CHECK'}", fontsize=10)
    d = _pair_differences(src)
    if d.size:
        ax[1, 2].hist(d, bins=np.linspace(-6, 6, 61), color="0.3")
        sig = 1.4826 * np.median(np.abs(d - np.median(d)))
        ax[1, 2].set_title(f"same star, two exposures: dy difference, robust sigma {sig:.2f} px (N {d.size})", fontsize=10)
        ax[1, 2].set_xlabel("dy(exposure i) - dy(exposure 0) [px]")
    fig.suptitle("Trace performance after self-calibration", fontsize=13)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def _sca_wcs(group: Path) -> dict:
    out = {}
    for f in sorted((Path(group) / "grism/prepared").glob("*_prep.fits")):
        sca = fits.getheader(f, 0).get("RG_SCA")
        if sca is not None and int(sca) not in out:
            out[int(sca)] = WCS(fits.getheader(f, "SCI"))
    return out


def distortion_figure(group: Path, out: Path, n_grid: int = 12, dpi: int = 300) -> Path:
    """Focal-plane maps of the fitted trace offsets: dx and dy (colour, px) per SCA on the sky, and arrows of the
    variation within each SCA (offset minus its value at the SCA centre), i.e. the distortion."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sol, _, res = _residuals(group)
    wcs = _sca_wcs(group)
    scas = [s for s in sorted(res) if s in wcs]
    if not scas:
        return None
    g = np.linspace(0, 4087, n_grid)
    gx, gy = np.meshgrid(g, g)
    cen = np.array([wcs[s].pixel_to_world_values(2044.0, 2044.0) for s in scas], float)
    ra0, dec0 = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(cen[:, 0]))))), float(np.mean(cen[:, 1]))

    def tangent(ra, dec):                               # arcmin, east left
        return ((np.asarray(ra) - ra0 + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec0)) * 60, (np.asarray(dec) - dec0) * 60

    fig, ax = plt.subplots(1, 3, figsize=(20, 7))
    fields = {}
    for s in scas:
        ra, dec = wcs[s].pixel_to_world_values(gx, gy)
        X, Y = tangent(ra, dec)
        fields[s] = (X, Y, field_value(res[s]["coef_dx"], gx, gy), field_value(res[s]["coef_dy"], gx, gy))
    vx = np.nanmax([np.nanmax(np.abs(f[2])) for f in fields.values()])
    vy = np.nanmax([np.nanmax(np.abs(f[3])) for f in fields.values()])
    for k, (a, vmax, lab) in enumerate(((ax[0], vx, "dx: across the dispersion [px]"), (ax[1], vy, "dy: along the dispersion [px]"))):
        for s, (X, Y, DX, DY) in fields.items():
            m = a.pcolormesh(X, Y, DX if k == 0 else DY, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="gouraud", rasterized=True)
            a.text(X.mean(), Y.mean(), str(s), ha="center", va="center", fontsize=9)
        fig.colorbar(m, ax=a, shrink=0.8, label=lab)
        a.set_title(f"fitted offset, {lab.split(':')[0]} (data - pre-flight model)", fontsize=11)
    a = ax[2]
    scale = 40.0                                         # arrows: px of offset variation -> arcmin
    for s, (X, Y, DX, DY) in fields.items():
        c = (len(g) // 2, len(g) // 2)
        ex, ey = DX - field_value(res[s]["coef_dx"], 2044.0, 2044.0), DY - field_value(res[s]["coef_dy"], 2044.0, 2044.0)
        # detector (x, y) directions on the sky from the WCS at the SCA centre
        r0 = np.array(tangent(*wcs[s].pixel_to_world_values(2044.0, 2044.0)))
        ux = np.array(tangent(*wcs[s].pixel_to_world_values(2144.0, 2044.0))) - r0
        uy = np.array(tangent(*wcs[s].pixel_to_world_values(2044.0, 2144.0))) - r0
        ux, uy = ux / np.hypot(*ux), uy / np.hypot(*uy)
        sub = slice(1, None, 3)
        U = (ex * ux[0] + ey * uy[0])[sub, sub] / scale
        V = (ex * ux[1] + ey * uy[1])[sub, sub] / scale
        a.quiver(X[sub, sub], Y[sub, sub], U, V, angles="xy", scale_units="xy", scale=1, width=0.0018, color="C0")
        a.plot(*np.array([tangent(*wcs[s].pixel_to_world_values(px, py)) for px, py in
                          ((0, 0), (4087, 0), (4087, 4087), (0, 4087), (0, 0))]).T, color="0.6", lw=0.6)
        a.text(X.mean(), Y.mean(), f"{s}\n({field_value(res[s]['coef_dx'], 2044.0, 2044.0):+.0f}, "
               f"{field_value(res[s]['coef_dy'], 2044.0, 2044.0):+.0f})", ha="center", va="center", fontsize=7, color="0.3")
    a.quiver([0.92], [0.04], [50 / scale], [0], transform=a.transAxes, angles="xy", scale_units="xy", scale=1, width=0.003, color="C0")
    a.set_title(f"distortion: offset variation within each SCA (arrow = 50 px at the corner key);\n"
                f"text: SCA (dx, dy) at its centre [px]", fontsize=10)
    for a in ax:
        a.set_aspect("equal"); a.invert_xaxis()
        a.set_xlabel("RA offset [arcmin] (east left)"); a.set_ylabel("Dec offset [arcmin]")
    fig.suptitle("Trace offsets of the pre-flight model over the focal plane (tracecal field models)", fontsize=13)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def quality_summary(group: Path, out_dir: Path, centring: Table | None, trace_model=None) -> dict:
    """``quality.json`` + ``quality.txt``: per SCA tracecal status, residual rms (px), stars used, wavelength
    error per source (px and A); the centring test; the two-exposure check; scattered-light coverage."""

    sol, src, res = _residuals(group)
    out = {"per_sca": {}, "gate": sol.meta.get("gate", {}), "pair_rms_raw_px": sol.meta.get("pair_rms_raw"),
           "pair_rms_corrected_px": sol.meta.get("pair_rms_corrected"), "pair_n": sol.meta.get("pair_n")}
    for r in sol:
        sca = int(r["sca"])
        disp = dispersion_A_per_pix(trace_model, sca) if trace_model is not None else np.nan
        out["per_sca"][sca] = {"status": str(r["status"]), "dx_rms_px": float(r["dx_rms"]), "dy_rms_px": float(r["dy_rms"]),
                               "n_used": int(r["n_used_dy"]), "dy_sigma_px": float(r["dy_sigma"]),
                               "dispersion_A_per_px": disp, "wavelength_sigma_A": float(r["dy_sigma"]) * disp,
                               "offset_at_centre_px": [float(field_value(res[sca]["coef_dx"], 2044, 2044)),
                                                       float(field_value(res[sca]["coef_dy"], 2044, 2044))] if sca in res else None}
    if centring is not None and len(centring):
        out["centring"] = centring_stats(centring)
    scat = []
    for f in sorted((Path(group) / "grism/status").glob("grism_status_prepare.ecsv")):
        for r in Table.read(f, format="ascii.ecsv"):
            m = re.search(r"scattered light \(model > [\d.]+ x noise[^)]*\) on ([\d.]+)%", str(r["notes"]))
            if m:
                scat.append(float(m.group(1)))
    out["scattered_light_frame_percent"] = {"median": float(np.median(scat)), "max": float(np.max(scat))} if scat else None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "quality.json").write_text(json.dumps(out, indent=1, default=lambda v: None if v is None else float(v)))
    lines = ["Trace and wavelength quality (tracecal field models; residuals of well-measured stars)", "",
             f"{'SCA':>3} {'status':>9} {'dx rms':>7} {'dy rms':>7} {'N':>4} {'sigma_dy':>8} {'A/px':>5} {'sigma_lam':>9}  offset at centre (dx, dy) px"]
    for sca, v in out["per_sca"].items():
        oc = v["offset_at_centre_px"]
        lines.append(f"{sca:3d} {v['status']:>9} {v['dx_rms_px']:7.2f} {v['dy_rms_px']:7.2f} {v['n_used']:4d} {v['dy_sigma_px']:8.2f} "
                     f"{v['dispersion_A_per_px']:5.1f} {v['wavelength_sigma_A']:8.1f}A  " + (f"({oc[0]:+.0f}, {oc[1]:+.0f})" if oc else ""))
    lines += ["", f"same stars in two exposures: dy rms {out['pair_rms_raw_px']} px raw, {out['pair_rms_corrected_px']} px corrected (N={out['pair_n']})"]
    if "centring" in out:
        c = out["centring"]
        lines += ["", f"centring test (compact unsaturated stars): {'PASS' if c['pass'] else 'CHECK'}; m < {c['mag_pass']:g}: "
                  f"{c['bright_within_1px']:.1%} within +-1 px"]
        lines += [f"  m {b['mag'][0]:.0f}-{b['mag'][1]:.0f}: N {b['n']:5d}  within 1 px {b['within_1px']:.1%}  median {b['median']:+.2f} px" for b in c["by_mag"]]
    if out["scattered_light_frame_percent"]:
        s = out["scattered_light_frame_percent"]
        lines += ["", f"scattered light (halos / ghosts, flagged): median {s['median']:.2f} %, max {s['max']:.2f} % of a frame"]
    lines += ["", "sigma_lam: 1-sigma wavelength error of a source from the calibration (sigma_dy x dispersion); the absolute",
              "zero point rests on the sensitivity cut-on/cut-off and is untested without a known-wavelength source."]
    (out_dir / "quality.txt").write_text("\n".join(lines) + "\n")
    return out

"""Quick-look science from one reduced group (the RomanXYZ paper's figures, on whatever the run found).

* :func:`line_stack_figure`: the continuum-filtered 1-D spectra (S/N per bin) of the confident emitters sorted
  by redshift, lines dark, tracks of the main lines, inset redshift histogram;
* :func:`broad_line_candidates`: intrinsic FWHM 1000-5000 km/s (line-spread function and source size removed),
  compact, on its own continuum, seen in every exposure, not on halos, not shaped like a bright star's zeroth
  order -- AGN candidates for VI;
* :func:`oiii_halpha_pairs` / :func:`oiii_halpha_figure`: resolved galaxies with [OIII]5008 and Halpha both
  detected on their own, at the rest-frame wavelength ratio; the quick-look page (``examples.png``);
* :func:`rotation_curves`: for extended emitters with a bright line, the line centre in each cross-dispersion
  row of the coadd (a velocity gradient across the dispersion tilts the line), as velocity vs offset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from ..post.lines import REST_LINES
from .emitters import exposure_line_flux, spec2d_of

C_KMS = 299792.458
TRACKS = {"OII3727": "[OII]", "Hb": "H$\\beta$", "OIII5007": "[OIII]", "Ha": "H$\\alpha$", "SIII9531": "[SIII]", "Pab": "Pa$\\beta$"}


def line_stack_figure(group: Path, emitters: Table, out: Path, lam=(0.95, 1.95), dlam: float = 0.001, snr_clip: float = 30.0,
                      max_rows: int = 2000, dpi: int = 300) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..grism.extract1d import read_1d_spectrum as read_table

    if not len(emitters):
        return None
    t = emitters[np.isfinite(np.asarray(emitters["z"], float))]
    t.sort("z")
    ncol = int(round((lam[1] - lam[0]) / dlam)) + 1
    rows = np.full((len(t), ncol), np.nan, np.float32)
    for k, r in enumerate(t):
        try:
            s = read_table(Path(group) / "grism/extract1d" / str(r["file"]))
        except Exception:  # noqa: BLE001
            continue
        suf = "_opt" if "line_flux_opt" in s.colnames else ""
        w, f, e = (np.asarray(s[c], float) for c in ("wavelength_um", "line_flux" + suf, "fluxerr" + suf))
        good = np.isfinite(f) & np.isfinite(e) & (e > 0)
        j = np.round((w[good] - lam[0]) / dlam).astype(int)
        ok = (j >= 0) & (j < ncol)
        rows[k, j[ok]] = np.clip(f[good][ok] / e[good][ok], -snr_clip, snr_clip)
    z = np.asarray(t["z"], float)
    n = len(t)
    nrows = min(n, max_rows)
    edges = np.linspace(0, n, nrows + 1).astype(int)
    img = np.full((nrows, ncol), np.nan, np.float32)
    zrow = np.zeros(nrows)
    for i in range(nrows):
        a, b = edges[i], edges[i + 1]
        if b > a:
            with np.errstate(all="ignore"):
                img[i] = np.nanmean(rows[a:b], axis=0)
            zrow[i] = z[a:b].mean()
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    cmap = plt.get_cmap("Greys").copy()
    cmap.set_bad("#f4f4f4")
    ax.imshow(np.ma.masked_invalid(img), origin="lower", aspect="auto", cmap=cmap, vmin=-0.3, vmax=3.5,
              extent=[lam[0] - dlam / 2, lam[1] + dlam / 2, -0.5, nrows - 0.5], interpolation="nearest", rasterized=True)
    ri = np.arange(nrows)
    for key, tex in TRACKS.items():
        lt = REST_LINES[key] * 1e-4 * (1 + zrow)
        m = (lt > lam[0]) & (lt < lam[1])
        if m.any():
            ax.plot(lt[m], ri[m], ls=(0, (1, 4)), lw=0.7, color="C0", alpha=0.6)
            j = np.where(m)[0][-1]
            ax.text(min(lt[j] + 0.012, lam[1] - 0.04), ri[j], tex, fontsize=7, color="C0", ha="left", va="top")
    zt = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
    keep = [(int(np.searchsorted(zrow, v)), v) for v in zt if 0 < np.searchsorted(zrow, v) < nrows]
    ax.set_yticks([p for p, _ in keep], [f"{v:g}" for _, v in keep])
    ax.set_ylabel("redshift (sources sorted by z)")
    ax.set_xlabel(r"observed wavelength ($\mu$m)")
    ax.set_title(f"{n} confident line emitters, continuum-filtered S/N per bin"
                 + (f" ({n / nrows:.1f} per row)" if n > nrows else ""), fontsize=8, loc="left")
    ins = ax.inset_axes([0.60, 0.08, 0.36, 0.24])
    ins.hist(z, bins=np.arange(0, max(3.5, z.max() + 0.1), 0.05), color="0.35", lw=0)
    ins.set_xlabel("redshift", fontsize=7); ins.set_ylabel(r"$N$ per $\Delta z$ = 0.05", fontsize=7); ins.tick_params(labelsize=6)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def intrinsic_fwhm_kms(fwhm_A, center_A, r50_pix, d_wave_A: float = 10.0):
    """Line FWHM (km/s) with the G150 line-spread function and the source's extent along the dispersion
    (FWHM ~ 2 r50 beyond the PSF, ``d_wave_A`` per pixel) removed in quadrature; NaN when not resolved."""

    from ..post.lines import instrumental_sigma_A

    fwhm_A, center_A, r50 = (np.asarray(v, float) for v in (fwhm_A, center_A, r50_pix))
    inst = np.array([2.3548 * float(instrumental_sigma_A(c, d_wave_A, 2.0 * r)) for c, r in zip(center_A, r50)])
    with np.errstate(invalid="ignore"):
        return np.where(fwhm_A > inst, np.sqrt(np.clip(fwhm_A**2 - inst**2, 0, None)) / center_A * C_KMS, np.nan)


def broad_line_candidates(group: Path, candidates: Table, min_snr: float = 15.0, fwhm_kms=(1000.0, 5000.0), max_contam: float = 0.2,
                          exp_snr: float = 3.0, ew_A=(30.0, 1500.0), max_radius: float = 3.0, max_offset_pix: float = 1.0,
                          min_snr_2d: float = 10.0, max_outer: float = 0.3) -> Table:
    """Broad lines (intrinsic FWHM in ``fwhm_kms``, :func:`intrinsic_fwhm_kms`) on a compact source's own
    continuum (observed EW in ``ew_A``: features with no continuum under them are contaminants -- order 0,
    ghost arcs), line-shaped, in every exposure, off scattered light."""
    from ..grism.line_search import best_per_source

    t = best_per_source(candidates)                   # the rank-1 candidate of each source
    r50 = np.asarray(t["flux_radius"], float) if "flux_radius" in t.colnames else np.zeros(len(t))
    t["fwhm_kms"] = intrinsic_fwhm_kms(t["fwhm_A"], t["center_A"], np.nan_to_num(r50))
    sel = (t["snr"] >= min_snr) & (np.nan_to_num(t["fwhm_kms"]) >= fwhm_kms[0]) & (np.nan_to_num(t["fwhm_kms"]) <= fwhm_kms[1]) & \
          (np.nan_to_num(np.asarray(t["contam_frac"], float), nan=1.0) <= max_contam)
    if "scattered_light" in t.colnames:
        sel &= ~np.asarray(t["scattered_light"], bool)
    if "order0" in t.colnames:
        sel &= ~np.asarray(t["order0"], bool)
    if "roll_check" in t.colnames:
        sel &= ~np.isin(np.asarray(t["roll_check"]), ["shift", "offtrace", "missing"])
    if "flux_radius" in t.colnames:
        sel &= np.asarray(t["flux_radius"], float) <= max_radius
    t = t[sel]
    from .emitters import equivalent_width

    t["ew_obs_A"] = [equivalent_width(group, r) for r in t]
    t = t[(np.asarray(t["ew_obs_A"], float) >= ew_A[0]) & (np.asarray(t["ew_obs_A"], float) <= ew_A[1])]
    from .emitters import asymmetry_and_band_ratio

    t["line_band_ratio"] = [asymmetry_and_band_ratio(group, r)[1] for r in t]
    t = t[~(np.asarray(t["line_band_ratio"], float) > 0.8)]                  # more than the source's flux: not its line
    from .emitters import line_on_trace, line_shape

    keep = []
    for r in t:
        try:
            with fits.open(spec2d_of(group, r["file"]), memmap=True, lazy_load_hdus=True) as h:
                ex = exposure_line_flux(h, float(r["center_A"]))
                shape = line_shape(h, float(r["center_A"]), r50_pix=float(r["flux_radius"]) if "flux_radius" in t.colnames else None,
                                   fwhm_A=float(r["fwhm_A"]), max_outer=max_outer)
                off, snr2d = line_on_trace(h, float(r["center_A"]))
        except Exception:  # noqa: BLE001
            ex, shape, off, snr2d = [], False, np.nan, np.nan
        keep.append(shape and np.isfinite(off) and abs(off) <= max_offset_pix and snr2d >= min_snr_2d
                    and bool(ex) and all(e > 0 and f / e >= exp_snr for f, e in ex))
    t = t[np.array(keep, bool)] if len(t) else t
    from .emitters import order0_dchi2, order0_template

    template = order0_template(group, candidates)
    t["order0_dchi2"] = [order0_dchi2(group, r, template) for r in t]
    t = t[~(np.nan_to_num(np.asarray(t["order0_dchi2"], float), nan=-1.0) > 25.0)] if len(t) else t   # order 0, not AGN
    t.sort("snr", reverse=True)
    return t


def _row_centres(line, wave_A, j, half_rows=6, half_bins=12):
    from scipy.optimize import curve_fit

    mid = line.shape[0] // 2
    out = []
    xs = wave_A[max(j - half_bins, 0):j + half_bins + 1]
    for r in range(-half_rows, half_rows + 1):
        y = np.nan_to_num(line[mid + r, max(j - half_bins, 0):j + half_bins + 1])
        if y.size < 8 or y.max() <= 0:
            out.append((r, np.nan, np.nan)); continue
        try:
            p, cov = curve_fit(lambda x, a, m, s: a * np.exp(-0.5 * ((x - m) / s) ** 2), xs, y,
                               p0=[y.max(), xs[np.argmax(y)], 12.0], maxfev=2000)
            err = float(np.sqrt(cov[1, 1])) if np.isfinite(cov[1, 1]) else np.nan
            good = p[0] > 0 and 4 < abs(p[2]) < 60 and abs(p[1] - wave_A[j]) < 40 and np.isfinite(err) and err < 15
            out.append((r, float(p[1]) if good else np.nan, err if good else np.nan))
        except Exception:  # noqa: BLE001
            out.append((r, np.nan, np.nan))
    return out


def rotation_curves(group: Path, emitters: Table, catalog: Table, out: Path, n: int = 4, min_snr: float = 15.0,
                    min_radius: float = 3.0, dpi: int = 300):
    """Quick rotation curves of the best extended emitters (``flux_radius >= min_radius`` px, anchor S/N >=
    ``min_snr``), ranked by S/N times how close the major axis is to the cross-dispersion direction (the
    direction the coadd resolves).  Returns ``(figure, table)``."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cat = {int(r["ID"]): r for r in catalog}
    cands = []
    for r in emitters:
        c = cat.get(int(r["ID"]))
        if c is None or not (np.isfinite(c["flux_radius"]) and c["flux_radius"] >= min_radius and r["snr"] >= min_snr):
            continue
        align = abs(np.cos(float(c["theta"]))) if "theta" in c.colnames else 1.0
        elong = float(c["a"] / c["b"]) if "a" in c.colnames and c["b"] > 0 else 1.0
        cands.append((float(r["snr"]) * align * min(elong, 3.0), r, c, align, elong))
    cands.sort(key=lambda v: -v[0])
    rows, picked = [], []
    for _, r, c, align, elong in cands:
        try:
            with fits.open(spec2d_of(group, r["file"]), memmap=True, lazy_load_hdus=True) as h:
                line = np.asarray(h["LINE2D"].data, float)
                wave = (h["LINE2D"].header["wave_1"] + np.arange(line.shape[1]) * h["LINE2D"].header["d_wave"]) * 1e4
        except Exception:  # noqa: BLE001
            continue
        j = int(np.argmin(np.abs(wave - float(r["center_A"]))))
        mid = line.shape[0] // 2
        if np.mean(np.isfinite(line[mid - 8:mid + 9, max(j - 15, 0):j + 16])) < 0.9:      # masked / off-detector
            continue
        cen = _row_centres(line, wave, j)
        ok = [v for v in cen if np.isfinite(v[1])]
        if len(ok) < 7:
            continue
        lam0 = np.nanmedian([v[1] for v in ok if abs(v[0]) <= 1]) if any(abs(v[0]) <= 1 for v in ok) else np.nanmedian([v[1] for v in ok])
        for rr, lc, le in cen:
            rows.append((int(r["ID"]), float(r["z"]), str(r["anchor"]), rr * 0.11, (lc - lam0) / lam0 * C_KMS if np.isfinite(lc) else np.nan,
                         le / lam0 * C_KMS if np.isfinite(le) else np.nan))
        picked.append((r, c, line, wave, j, cen, lam0, align, elong))
        if len(picked) == n:
            break
    tab = Table(rows=rows or None, names=["ID", "z", "line", "offset_arcsec", "v_kms", "v_err_kms"], dtype=[int, float, str, float, float, float])
    if not picked:
        return None, tab
    fig, ax = plt.subplots(2, len(picked), figsize=(3.6 * len(picked), 6.4), squeeze=False)
    for k, (r, c, line, wave, j, cen, lam0, align, elong) in enumerate(picked):
        sl = slice(max(j - 15, 0), j + 16)
        mid = line.shape[0] // 2
        cut = line[mid - 8:mid + 9, sl]
        v = np.nanpercentile(cut, [5, 99.5])
        ax[0, k].imshow(cut, origin="lower", cmap="inferno", vmin=v[0], vmax=v[1], aspect="auto",
                        extent=(wave[sl][0] / 1e4, wave[sl][-1] / 1e4, -8.5, 8.5))
        rr = np.array([q[0] for q in cen]); lc = np.array([q[1] for q in cen])
        ax[0, k].plot(lc / 1e4, rr, "c.", ms=4)
        ax[0, k].set_title(f"ID{r['ID']} {r['anchor']} z={r['z']:.3f}\nr50 {c['flux_radius']:.1f} px, a/b {elong:.1f}, "
                           f"|cos PA| {align:.2f}", fontsize=8)
        ax[0, k].set_xlabel("wavelength [um]", fontsize=8); ax[0, k].set_ylabel("cross-dispersion [px]", fontsize=8)
        u = tab[tab["ID"] == int(r["ID"])]
        ax[1, k].errorbar(u["offset_arcsec"], u["v_kms"], yerr=u["v_err_kms"], fmt="o", ms=3, color="C3", lw=0.8)
        ax[1, k].axhline(0, color="0.6", lw=0.6); ax[1, k].axvline(0, color="0.6", lw=0.6)
        ax[1, k].set_xlabel("offset across the dispersion [arcsec]", fontsize=8); ax[1, k].set_ylabel("v [km/s]", fontsize=8)
        ax[1, k].set_ylim(-600, 600)
        for a in ax[:, k]:
            a.tick_params(labelsize=7)
    fig.suptitle("Quick rotation curves: line centre per cross-dispersion row of the coadd (projected; uncorrected for "
                 "inclination, PSF and the slitless spatial-spectral mixing)", fontsize=9)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out, tab


#: [OIII]5008 / Halpha observed-wavelength ratio: fixed for any redshift, independent of the zero point
RATIO_OIII_HA = REST_LINES["OIII5007"] / REST_LINES["Ha"]


def _line_centroid(w, f, lam, half_A: float = 35.0):
    sel = np.abs(w - lam) <= half_A
    y = np.clip(np.nan_to_num(f[sel]), 0, None)
    return float(np.sum(w[sel] * y) / y.sum()) if sel.any() and y.sum() > 0 else np.nan


def oiii_halpha_pairs(group: Path, candidates: Table, catalog: Table, min_snr: float = 7.0, exp_snr: float = 3.0,
                      max_ratio_err: float = 0.0015, max_offset_pix: float = 1.5, max_contam: float = 0.3,
                      z_range=(1.0, 1.88), min_ew_A: float = 20.0, min_mag: float = 17.0, min_radius_pix: float = 1.8) -> Table:
    """Galaxies with both Halpha and [OIII]5008 detected on their own: each line S/N >= ``min_snr`` in the
    continuum-filtered optimal 1-D spectrum and >= ``exp_snr`` in every exposure, on the trace and line-shaped
    in 2-D, off scattered light, contamination <= ``max_contam``, observed EW >= ``min_ew_A`` each (a bright
    star's continuum wiggles fail it; saturated sources, ones brighter than ``min_mag`` and unresolved ones --
    ``flux_radius`` < ``min_radius_pix``, the PSF gives ~1.2 px: stars, QSOs -- are skipped); and the
    two observed centroids at the rest-frame
    ratio 5008.24 / 6564.61 within ``max_ratio_err`` (fractional; a wavelength zero-point error cannot fake it).
    ``z`` is re-derived from the two centroids; [OIII]4960 and Hbeta S/N are reported."""

    from ..grism.extract1d import read_1d_spectrum as read_table
    from ..grism.line_search import _snr_at, scattered_light_at
    from .emitters import line_on_trace, line_shape

    cat = {int(r["ID"]): r for r in catalog}
    from ..grism.line_search import best_per_source

    t = best_per_source(candidates)                   # the rank-1 candidate of each source
    t = t[(np.asarray(t["z"], float) > z_range[0] - 0.05) & (np.asarray(t["z"], float) < z_range[1] + 0.05)]
    if "order0" in t.colnames:
        t = t[~np.asarray(t["order0"], bool)]
    rows = []
    for r in t:
        c = cat.get(int(r["ID"]))
        if c is None or ("saturated" in c.colnames and bool(c["saturated"])) or not float(c["mag_ab"]) >= min_mag \
                or not float(c["flux_radius"]) >= min_radius_pix:
            continue
        try:
            s = read_table(Path(group) / "grism/extract1d" / str(r["file"]))
        except Exception:  # noqa: BLE001
            continue
        w = np.asarray(s["wavelength_um"], float) * 1e4
        f, e = np.asarray(s["line_flux_opt"], float), np.asarray(s["fluxerr_opt"], float)
        tot, con = np.asarray(s["flux_opt"], float), np.asarray(s["contam_opt"], float)
        cov = np.asarray(s["flux_cov_opt"], float) if "flux_cov_opt" in s.colnames else None
        z0 = float(r["z"])
        lo, lh = _line_centroid(w, f, REST_LINES["OIII5007"] * (1 + z0)), _line_centroid(w, f, REST_LINES["Ha"] * (1 + z0))
        if not (np.isfinite(lo) and np.isfinite(lh)):
            continue
        ratio_err = lo / lh / RATIO_OIII_HA - 1.0
        z = 0.5 * (lo / REST_LINES["OIII5007"] + lh / REST_LINES["Ha"]) - 1.0
        if abs(ratio_err) > max_ratio_err or not (z_range[0] <= z <= z_range[1]):
            continue
        snr = {k: _snr_at(w, f, e, REST_LINES[k] * (1 + z), cov=cov) for k in ("OIII5007", "Ha", "OIII4959", "Hb")}
        if not (snr["OIII5007"] >= min_snr and snr["Ha"] >= min_snr):
            continue
        cfrac, ew = [], []
        dw = float(np.median(np.diff(w)))
        for lam in (lo, lh):
            k = np.abs(w - lam) <= 50
            cfrac.append(float(np.nansum(con[k]) / max(np.nansum(np.abs(tot[k])), 1e-30)))
            i = int(np.argmin(np.abs(w - lam)))
            side = (np.abs(w - lam) > 50) & (np.abs(w - lam) < 150)
            cont = float(np.nanmedian((tot - f)[side]))
            line = float(np.nansum(f[max(i - 2, 0):i + 3]) * dw)
            ew.append(line / cont if cont > 0 else np.inf)
        if max(cfrac) > max_contam or min(ew) < min_ew_A:
            continue
        path = spec2d_of(group, r["file"])
        r50 = float(c["flux_radius"])
        ok = True
        try:
            with fits.open(path, memmap=True, lazy_load_hdus=True) as h:
                for lam in (lo, lh):
                    ex = exposure_line_flux(h, lam)
                    off, _ = line_on_trace(h, lam)
                    ok &= bool(ex) and all(ee > 0 and ff / ee >= exp_snr for ff, ee in ex)
                    ok &= np.isfinite(off) and abs(off) <= max_offset_pix and line_shape(h, lam, r50_pix=r50, fwhm_A=float(r["fwhm_A"]))
            ok &= not any(scattered_light_at(path, lam)[0] for lam in (lo, lh))
        except Exception:  # noqa: BLE001
            ok = False
        if ok:
            rows.append((int(r["ID"]), z, lo, lh, ratio_err, snr["OIII5007"], snr["Ha"], snr["OIII4959"], snr["Hb"],
                         max(cfrac), min(ew), r50, float(c["mag_ab"]), str(r["file"])))
    out = Table(rows=rows or None, names=["ID", "z", "oiii_A", "halpha_A", "ratio_err", "snr_oiii5008", "snr_halpha", "snr_oiii4960",
                                          "snr_hbeta", "contam_frac", "min_ew_obs_A", "flux_radius", "mag_ab", "file"],
                dtype=[int, float, float, float, float, float, float, float, float, float, float, float, float, str])
    if len(out):
        out["score"] = np.minimum(out["snr_oiii5008"], out["snr_halpha"])
        out.sort("score", reverse=True)
    return out


def _draw_direct(ax, st, half: int, disp_sign: float, scale_bar: bool = True):
    """Direct-image stamp in the spectrum's frame: the dispersion (detector y) horizontal, wavelength increasing to
    the right, and the cross-dispersion (detector x) vertical, as the rows of the 2-D spectra.  Asinh stretch and
    isophotes at 2, 5, 20, 100 sigma above the sky to show the extended light."""

    from scipy.ndimage import gaussian_filter

    a = 0.11 * half
    ext_ = (-a, a, -a, a)
    if st is None:
        return
    st = np.where(np.isfinite(st), st, np.nanmedian(st)).T          # [x, y]: rows = cross-dispersion, columns = dispersion
    if disp_sign < 0:
        st = st[:, ::-1]                                             # wavelength to the right
    bg = np.nanmedian(st)
    sig = 1.4826 * np.nanmedian(np.abs(st - bg))
    ax.imshow(np.arcsinh((st - bg) / (2 * sig)), origin="lower", cmap="gray_r", vmin=-0.5,
              vmax=np.arcsinh((np.nanpercentile(st, 99.7) - bg) / (2 * sig)), extent=ext_)
    ax.contour(gaussian_filter(st - bg, 0.8) / sig, levels=[2, 5, 20, 100], extent=ext_, origin="lower",
               colors=["C0", "C0", "C1", "C3"], linewidths=[0.5, 0.6, 0.6, 0.6])
    if scale_bar:
        ax.plot([-0.85 * a, -0.85 * a + 1.0], [-0.85 * a] * 2, color="C3", lw=2)
        ax.text(-0.85 * a + 0.5, -0.78 * a, '1"', color="C3", ha="center", fontsize=8)
    ax.set_xlabel("along the dispersion [arcsec]", fontsize=8)
    ax.set_ylabel("cross-dispersion [arcsec]", fontsize=8)
    ax.tick_params(labelsize=7)


def _direct_strip_frame(group, h, ra: float, dec: float, half: int, wave_um: float, mosaics=None):
    """``(stamp, disp_sign, label)`` for :func:`_draw_direct`: from the band mosaic nearest ``wave_um`` resampled
    on the first exposure's strip geometry (as the cut-outs in the 2-D products), returned in the detector-like
    layout ``_draw_direct`` expects (sign +1); without mosaics, the exposure's own detector stamp."""

    from ..imaging.cutouts import Mosaics, strip_orientation
    from .vi import direct_stamp

    mos = mosaics if mosaics is not None else Mosaics(group)
    from ..grism.extract2d import frame_header

    if mos and frame_header(h, 0) is not None:
        o = strip_orientation(frame_header(h, 0), h["WAVE-0"].data)
        band = mos.nearest_band(wave_um)
        img = mos.aligned(band, ra, dec, o[0], o[1], n_rows=2 * half + 1, pixel_arcsec=o[2]) if o else None
        if img is not None:
            return img.T, 1.0, band
    st, _, sca = direct_stamp(Path(group), ra, dec, half=half)
    return st, _disp_sign(h), f"SCA{sca}"


def _disp_sign(h) -> float:
    wt = h["WAVE-0"].data
    return float(np.sign(np.median(np.gradient(np.asarray(wt["wavelength"], float), np.asarray(wt["ys"], float)))))


def pick_examples(pairs: Table, n: int = 3, min_extended: int = 2, extended_pix: float = 2.5) -> list:
    """The ``n`` best pairs (min of the two S/N), with at least ``min_extended`` of ``flux_radius >= extended_pix``."""

    ext = [r for r in pairs if r["flux_radius"] >= extended_pix]
    pick = ext[:min_extended]
    pick += [r for r in pairs if int(r["ID"]) not in {int(p["ID"]) for p in pick}][: n - len(pick)]
    return sorted(pick, key=lambda r: -float(r["score"]))[:n]


def oiii_halpha_figure(group: Path, pairs: Table, catalog: Table, out: Path, n: int = 3, min_extended: int = 2,
                       extended_pix: float = 2.5, stamp_half: int = 25, dpi: int = 300) -> Path | None:
    """Quick-look page of ``n`` [OIII] + Halpha galaxies (at least ``min_extended`` with ``flux_radius`` >=
    ``extended_pix`` when available): direct image (asinh stretch for the extended light), the coadded
    continuum-filtered 2-D spectrum and the 1-D spectrum on one wavelength axis, and zooms of [OIII]4960,5008
    and Halpha in 2-D and 1-D.  The direct stamp has isophotes at 2, 5, 20 and 100 sigma above the sky."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    from ..grism.extract1d import read_1d_spectrum as read_table
    from .vi import direct_stamp

    if not len(pairs):
        return None
    pick = pick_examples(pairs, n, min_extended, extended_pix)
    from ..imaging.cutouts import Mosaics

    mosaics = Mosaics(group)
    cat = {int(r["ID"]): r for r in catalog}
    fig = plt.figure(figsize=(17, 4.4 * len(pick)))
    outer = GridSpec(len(pick), 1, figure=fig, hspace=0.42)
    marks = [("Hb", r"H$\beta$"), ("OIII4959", ""), ("OIII5007", "[OIII]"), ("Ha", r"H$\alpha$"), ("SII6716", "[SII]")]
    for k, r in enumerate(pick):
        c = cat[int(r["ID"])]
        z = float(r["z"])
        g = outer[k].subgridspec(2, 4, width_ratios=[1.25, 4.2, 1.5, 1.5], height_ratios=[1, 1.5], wspace=0.25, hspace=0.08)
        with fits.open(spec2d_of(group, r["file"]), memmap=True, lazy_load_hdus=True) as h:
            L = np.nan_to_num(np.asarray(h["LINE2D"].data, float))
            wl = h["LINE2D"].header["wave_1"] + np.arange(L.shape[1]) * h["LINE2D"].header["d_wave"]
            st, sign, sca = _direct_strip_frame(group, h, float(c["RA"]), float(c["DEC"]), stamp_half,
                                                float(r["halpha_A"]) / 1e4, mosaics)
        # direct image, in the spectrum's frame
        ax = fig.add_subplot(g[:, 0])
        _draw_direct(ax, st, stamp_half, sign)
        ax.set_title(f"ID{int(r['ID'])} ({sca})  z = {z:.4f}\nmag {c['mag_ab']:.2f}, r50 {c['flux_radius'] * 0.11:.2f}\"", fontsize=9)
        # full 2-D + 1-D
        s = read_table(Path(group) / "grism/extract1d" / str(r["file"]))
        w1 = np.asarray(s["wavelength_um"], float)
        f1, e1, lf = (np.asarray(s[q], float) for q in ("flux_opt", "fluxerr_opt", "line_flux_opt"))
        good = np.isfinite(e1) & (e1 > 0) & (e1 < 3 * np.nanmedian(e1[np.isfinite(e1) & (e1 > 0)]))
        xr = (w1[good].min(), w1[good].max())
        a2 = fig.add_subplot(g[0, 1])
        sel = (wl >= xr[0]) & (wl <= xr[1])
        rms = 1.4826 * np.median(np.abs(L[:, sel] - np.median(L[:, sel]))) or 1.0
        mid = L.shape[0] // 2
        a2.imshow(L[mid - 8:mid + 9], origin="lower", aspect="auto", cmap="inferno", vmin=-2 * rms, vmax=8 * rms,
                  extent=(wl[0], wl[-1], -8.5, 8.5), interpolation="nearest")
        a2.set_xlim(*xr); a2.tick_params(labelbottom=False, labelsize=7); a2.set_ylabel("px", fontsize=8)
        a1 = fig.add_subplot(g[1, 1], sharex=a2)
        a1.fill_between(w1, -e1, e1, color="0.85", step="mid", lw=0)
        a1.step(w1, f1, where="mid", color="0.55", lw=0.6, label="total")
        a1.step(w1, lf, where="mid", color="C0", lw=0.7, label="continuum-filtered")
        lim = np.nanpercentile(np.r_[f1[good], lf[good]], [0.5, 99.95])
        a1.set_ylim(lim[0] - 0.15 * np.ptp(lim), lim[1] + 0.3 * np.ptp(lim))
        for key, name in marks:
            lam = REST_LINES[key] * (1 + z) / 1e4
            if xr[0] < lam < xr[1]:
                for a in (a1, a2):
                    a.axvline(lam, color="C3" if key in ("OIII5007", "Ha") else "0.5", lw=0.6, ls="-" if key in ("OIII5007", "Ha") else ":")
                if name:
                    a1.text(lam, 0.97, name, transform=a1.get_xaxis_transform(), ha="center", va="top", fontsize=8)
        a1.set_xlabel(r"wavelength ($\mu$m)", fontsize=8); a1.set_ylabel(r"$f_\lambda$ [10$^{-17}$ cgs]", fontsize=8)
        a1.tick_params(labelsize=7); a1.legend(fontsize=7, loc="upper left", frameon=False)
        # zooms
        for col, (lam0, halfw, title, snr) in enumerate(((float(r["oiii_A"]) / 1e4, 0.030, "[OIII] 4960, 5008", r["snr_oiii5008"]),
                                                         (float(r["halpha_A"]) / 1e4, 0.025, r"H$\alpha$ (+[NII])", r["snr_halpha"]))):
            zr = (lam0 - halfw - (0.012 if col == 0 else 0), lam0 + halfw)
            b2 = fig.add_subplot(g[0, 2 + col])
            zs = (wl >= zr[0]) & (wl <= zr[1])
            b2.imshow(L[mid - 8:mid + 9][:, zs], origin="lower", aspect="auto", cmap="inferno", vmin=-2 * rms, vmax=10 * rms,
                      extent=(wl[zs][0], wl[zs][-1], -8.5 * 0.11, 8.5 * 0.11), interpolation="nearest")
            b2.set_title(f"{title}: S/N {snr:.1f}" + (f"; 4960 S/N {r['snr_oiii4960']:.1f}" if col == 0 and np.isfinite(r["snr_oiii4960"]) else ""),
                         fontsize=8)
            b2.tick_params(labelbottom=False, labelsize=7); b2.set_ylabel('arcsec', fontsize=7)
            b1 = fig.add_subplot(g[1, 2 + col], sharex=b2)
            zz = (w1 >= zr[0]) & (w1 <= zr[1])
            b1.fill_between(w1[zz], -e1[zz], e1[zz], color="0.85", step="mid", lw=0)
            b1.step(w1[zz], lf[zz], where="mid", color="C0", lw=0.9)
            for key in (("OIII4959", "OIII5007") if col == 0 else ("Ha",)):
                b1.axvline(REST_LINES[key] * (1 + z) / 1e4, color="C3", lw=0.6, ls=":")
            b1.set_xlim(*zr); b1.tick_params(labelsize=7); b1.set_xlabel(r"$\mu$m", fontsize=8)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def _morphology_velocity(stamp, rows, disp_A_per_pix, lam0_A, half_y: int = 8):
    """Line shift (km/s) per cross-dispersion row that the morphology alone makes in slitless data: each detector
    column's light-weighted position along the dispersion (y) in the direct image times the dispersion."""

    ny, nx = stamp.shape
    cy, cx = ny // 2, nx // 2
    bg = np.nanmedian(stamp)
    sig = 1.4826 * np.nanmedian(np.abs(stamp - bg))
    yy = np.arange(-half_y, half_y + 1)
    out = []
    for r in rows:
        col = stamp[cy - half_y:cy + half_y + 1, cx + int(r)] - bg if 0 <= cx + int(r) < nx else np.zeros(yy.size)
        wgt = np.where(np.nan_to_num(col) > 2 * sig, np.nan_to_num(col), 0.0)        # the galaxy's light only
        out.append(np.sum(yy * wgt) / wgt.sum() if wgt.sum() > 5 * sig else np.nan)
    out = np.asarray(out, float)
    ref = np.nanmean(out[np.abs(np.asarray(rows)) <= 1])
    return (out - ref) * disp_A_per_pix / lam0_A * C_KMS


def rotation_companion_figure(group: Path, pairs: Table, catalog: Table, out: Path, n: int = 3, min_extended: int = 2,
                              extended_pix: float = 2.5, stamp_half: int = 20, half_rows: int = 6, min_row_snr: float = 3.0,
                              max_err_kms: float = 250.0, dpi: int = 300) -> Path | None:
    """Companion of :func:`oiii_halpha_figure` (same galaxies): direct image with the cross-dispersion axis (the
    one a slitless coadd resolves), Halpha and [OIII]5008 in the coadded continuum-filtered 2-D spectrum with the
    line centre fitted in each row where the line is >= ``min_row_snr`` (velocity error <= ``max_err_kms``), and
    velocity vs offset for both lines.  Dashed: the shift the galaxy's
    morphology alone produces (light centroid along the dispersion per column x dispersion): rotation is the
    difference, and two lines agreeing is the check."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    from .vi import direct_stamp

    if not len(pairs):
        return None
    pick = pick_examples(pairs, n, min_extended, extended_pix)
    from ..imaging.cutouts import Mosaics

    mosaics = Mosaics(group)
    cat = {int(r["ID"]): r for r in catalog}
    fig = plt.figure(figsize=(16, 3.9 * len(pick)))
    outer = GridSpec(len(pick), 1, figure=fig, hspace=0.45)
    for k, r in enumerate(pick):
        c = cat[int(r["ID"])]
        z = float(r["z"])
        g = outer[k].subgridspec(1, 4, width_ratios=[1.0, 1.25, 1.25, 1.6], wspace=0.32)
        with fits.open(spec2d_of(group, r["file"]), memmap=True, lazy_load_hdus=True) as h:
            L = np.asarray(h["LINE2D"].data, float)
            Wt = np.asarray(h["WHT2D"].data, float)
            wl = (h["LINE2D"].header["wave_1"] + np.arange(L.shape[1]) * h["LINE2D"].header["d_wave"]) * 1e4
            wt = h["WAVE-0"].data
            disp = float(np.median(np.gradient(np.asarray(wt["wavelength"], float) * 1e4, np.asarray(wt["ys"], float))))
            st, sign, sca = _direct_strip_frame(group, h, float(c["RA"]), float(c["DEC"]), stamp_half,
                                                float(r["halpha_A"]) / 1e4, mosaics)
        disp = abs(disp) * sign
        mid = L.shape[0] // 2
        # direct image, in the spectrum's frame
        ax = fig.add_subplot(g[0])
        if st is not None:
            st = np.where(np.isfinite(st), st, np.nanmedian(st))
        _draw_direct(ax, st, stamp_half, np.sign(disp))
        ax.set_title(f"ID{int(r['ID'])} ({sca})  z = {z:.4f}\nr50 {c['flux_radius'] * 0.11:.2f}\", a/b {c['a'] / c['b']:.1f}", fontsize=9)
        # the two lines in 2-D with row centres
        curves = {}
        for col, (key, lam_obs, name, colour) in enumerate((("Ha", float(r["halpha_A"]), r"H$\alpha$", "C3"),
                                                           ("OIII5007", float(r["oiii_A"]), "[OIII]5008", "C0"))):
            j = int(np.argmin(np.abs(wl - lam_obs)))
            cen = _row_centres(L, wl, j, half_rows=half_rows)
            rr = np.array([q[0] for q in cen]); lc = np.array([q[1] for q in cen]); le = np.array([q[2] for q in cen])
            cs = slice(max(j - 3, 0), j + 4)                      # keep rows where the line itself is >= min_row_snr
            for i, q in enumerate(rr):
                f_row = np.nansum(L[mid + q, cs])
                var = np.nansum(np.where(Wt[mid + q, cs] > 0, 1.0 / Wt[mid + q, cs], np.nan))
                if not (var > 0 and f_row / np.sqrt(var) >= min_row_snr):
                    lc[i] = le[i] = np.nan
            lam0 = np.nanmedian(lc[np.abs(rr) <= 1]) if np.isfinite(lc[np.abs(rr) <= 1]).any() else lam_obs
            vel, verr = (lc - lam0) / lam0 * C_KMS, le / lam0 * C_KMS
            bad = ~(verr <= max_err_kms)
            vel[bad] = verr[bad] = np.nan
            lc[bad] = np.nan
            curves[key] = (rr * 0.11, vel, verr, name, colour, lam0)
            b = fig.add_subplot(g[1 + col])
            sl = slice(max(j - 14, 0), j + 15)
            cut = L[mid - 8:mid + 9, sl]
            rms = 1.4826 * np.nanmedian(np.abs(cut - np.nanmedian(cut))) or 1.0
            b.imshow(np.nan_to_num(cut), origin="lower", aspect="auto", cmap="inferno", vmin=-2 * rms, vmax=10 * rms,
                     extent=(wl[sl][0] / 1e4, wl[sl][-1] / 1e4, -8.5 * 0.11, 8.5 * 0.11), interpolation="nearest")
            okc = np.isfinite(lc)
            b.errorbar(lc[okc] / 1e4, rr[okc] * 0.11, xerr=le[okc] / 1e4, fmt="o", ms=3, color="c", lw=0.8)
            b.axvline(lam0 / 1e4, color="w", lw=0.5, ls=":")
            b.set_title(f"{name}: row centres", fontsize=9)
            b.set_xlabel(r"$\mu$m", fontsize=8); b.set_ylabel("cross-dispersion offset [arcsec]", fontsize=8); b.tick_params(labelsize=7)
        # velocity vs offset
        v = fig.add_subplot(g[3])
        for key, (off, vel, err, name, colour, lam0) in curves.items():
            okc = np.isfinite(vel)
            v.errorbar(off[okc], vel[okc], yerr=err[okc], fmt="o-", ms=3.5, lw=0.8, color=colour, label=name, capsize=1.5)
        if st is not None:
            rows = np.arange(-half_rows, half_rows + 1)
            vm = _morphology_velocity(st, rows, abs(disp), curves["Ha"][5]) * np.sign(disp)
            seen = np.any([np.isfinite(q[1]) for q in curves.values()], axis=0)     # where a line was measured
            vm[~seen] = np.nan
            v.plot(rows * 0.11, vm, "k--", lw=1.0, label="morphology only")
        v.axhline(0, color="0.6", lw=0.6); v.axvline(0, color="0.6", lw=0.6)
        vals = np.concatenate([q[1][np.isfinite(q[1])] for q in curves.values()] + [np.array([0.0])])
        lim = max(150.0, min(800.0, 1.3 * np.nanmax(np.abs(vals))))
        v.set_ylim(-lim, lim)
        v.set_xlabel("offset across the dispersion [arcsec]", fontsize=8); v.set_ylabel("line-of-sight velocity [km/s]", fontsize=8)
        v.legend(fontsize=7, frameon=False); v.tick_params(labelsize=7)
        v.set_title("projected rotation curve", fontsize=9)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out

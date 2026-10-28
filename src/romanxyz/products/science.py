"""Quick-look science from one reduced group (the RomanXYZ paper's figures, on whatever the run found).

* :func:`line_stack_figure`: the continuum-filtered 1-D spectra (S/N per bin) of the confident emitters sorted
  by redshift, lines dark, tracks of the main lines, inset redshift histogram;
* :func:`broad_line_candidates`: intrinsic FWHM 1000-5000 km/s (line-spread function and source size removed),
  compact, on its own continuum, seen in every exposure, not on halos, not shaped like a bright star's zeroth
  order -- AGN candidates for VI;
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
    t = candidates.copy()
    t.sort("score", reverse=True)
    _, first = np.unique(np.asarray(t["ID"]), return_index=True)
    t = t[np.sort(first)]
    r50 = np.asarray(t["flux_radius"], float) if "flux_radius" in t.colnames else np.zeros(len(t))
    t["fwhm_kms"] = intrinsic_fwhm_kms(t["fwhm_A"], t["center_A"], np.nan_to_num(r50))
    sel = (t["snr"] >= min_snr) & (np.nan_to_num(t["fwhm_kms"]) >= fwhm_kms[0]) & (np.nan_to_num(t["fwhm_kms"]) <= fwhm_kms[1]) & \
          (np.nan_to_num(np.asarray(t["contam_frac"], float), nan=1.0) <= max_contam)
    if "scattered_light" in t.colnames:
        sel &= ~np.asarray(t["scattered_light"], bool)
    if "roll_check" in t.colnames:
        sel &= ~np.isin(np.asarray(t["roll_check"]), ["shift", "offtrace", "missing"])
    if "flux_radius" in t.colnames:
        sel &= np.asarray(t["flux_radius"], float) <= max_radius
    t = t[sel]
    from .emitters import equivalent_width

    t["ew_obs_A"] = [equivalent_width(group, r) for r in t]
    t = t[(np.asarray(t["ew_obs_A"], float) >= ew_A[0]) & (np.asarray(t["ew_obs_A"], float) <= ew_A[1])]
    from .emitters import line_on_trace, line_shape

    keep = []
    for r in t:
        try:
            with fits.open(spec2d_of(group, r["file"]), memmap=False) as h:
                ex = exposure_line_flux(h, float(r["center_A"]))
                shape = line_shape(h, float(r["center_A"]), r50_pix=float(r["flux_radius"]) if "flux_radius" in t.colnames else None,
                                   fwhm_A=float(r["fwhm_A"]), max_outer=max_outer)
                off, snr2d = line_on_trace(h, float(r["center_A"]))
        except Exception:  # noqa: BLE001
            ex, shape, off, snr2d = [], False, np.nan, np.nan
        keep.append(shape and np.isfinite(off) and abs(off) <= max_offset_pix and snr2d >= min_snr_2d
                    and bool(ex) and all(e > 0 and f / e >= exp_snr for f, e in ex))
    t = t[np.array(keep, bool)] if len(t) else t
    from .emitters import zeroth_order_like

    t["zeroth_order_like"] = [zeroth_order_like(group, r) for r in t]
    t = t[~np.asarray(t["zeroth_order_like"], bool)] if len(t) else t      # bright stars' order 0, not AGN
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
            with fits.open(spec2d_of(group, r["file"]), memmap=False) as h:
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

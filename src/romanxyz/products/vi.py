"""Visual-inspection pages: direct-image stamp, 2-D spectra (each exposure and the coadd) and the 1-D spectrum.

* the direct stamp is centred on the source's RA/Dec through the direct image's WCS;
* every spectral panel shares one wavelength axis (per-exposure cutouts on their own ``WAVE-i`` wavelengths,
  coadd and 1-D on the common grid), so features line up vertically;
* the measured line is marked in red and, at its redshift, the common lines that fall in the band are labelled
  (Lyman, Balmer, Paschen, Brackett, [OII], [OIII], [NII], [SII], [SIII], HeI, ...);
* a per-source note (e.g. ``scattered light``) is printed in the title.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from ..grism.extract2d import frame_header, frame_indices
from ..grism.spec2d import front_names, open_2d
from ..skyproj import project_to_frame

#: lines labelled on VI pages (vacuum rest wavelength, A): display name
LABEL_LINES = {
    1215.67: "Ly$\\alpha$", 1549.06: "CIV", 1908.73: "CIII]", 2799.12: "MgII", 3728.48: "[OII]", 3869.86: "[NeIII]",
    4102.89: "H$\\delta$", 4341.69: "H$\\gamma$", 4862.69: "H$\\beta$", 4960.30: "", 5008.24: "[OIII]", 5877.25: "HeI",
    6302.05: "[OI]", 6564.61: "H$\\alpha$", 6725.0: "[SII]", 9071.10: "[SIII]", 9533.20: "[SIII]", 10052.12: "Pa$\\delta$",
    10833.2: "HeI", 10941.1: "Pa$\\gamma$", 12570.24: "[FeII]", 12821.6: "Pa$\\beta$", 16439.99: "[FeII]", 18179.09: "Br$\\epsilon$",
    18756.1: "Pa$\\alpha$", 19450.87: "Br$\\delta$", 21661.19: "Br$\\gamma$",
}


def direct_stamp(direct_dir: Path, ra, dec, half=25):
    for f in sorted((direct_dir / "imaging" / "prepared").glob("*.fits")):
        with fits.open(f) as h:
            w = WCS(h["SCI"].header)
            ny, nx = h["SCI"].data.shape
            x, y = (float(v) for v in project_to_frame(w, ra, dec, shape=(ny, nx), margin_pix=100.0))   # NaN: elsewhere
            if half <= x < nx - half and half <= y < ny - half:
                xi, yi = int(round(float(x))), int(round(float(y)))
                return h["SCI"].data[yi - half:yi + half + 1, xi - half:xi + half + 1].astype(float), f.name, h[0].header.get("RG_SCA")
    return None, None, None


def embedded_bands(h) -> list[str]:
    """Bands with direct cut-outs in an opened 2-D product (``DIRECT_<band>``), blue to red."""

    from ..imaging.workflow import BAND_PIVOT_UM

    names = set(front_names(h))
    bands = [n[len("DIRECT_"):] for n in names if n.startswith("DIRECT_") and f"ALIGN_{n[7:]}" in names]
    return sorted(bands, key=lambda b: BAND_PIVOT_UM.get(b.upper(), 99.0))


def _stretch(img):
    fin = img[np.isfinite(img)]
    if not fin.size:
        return np.zeros_like(img)
    med = np.median(fin)
    sig = 1.4826 * np.median(np.abs(fin - med)) or (np.std(fin) or 1.0)
    lo, hi = med - 2 * sig, max(med + 12 * sig, float(np.percentile(fin, 99.7)))   # bright galaxies: no flat black core
    return np.arcsinh(np.clip((np.nan_to_num(img, nan=med) - lo) / (hi - lo), 0, 1) * 8) / np.arcsinh(8)


def draw_northup(ax, h, bands):
    """North-up cut-out: colour (blue, middle, red band) with three or more bands, else the one band; arcsec."""

    imgs = [np.asarray(h[f"DIRECT_{b}"].data, float) for b in bands]
    half = (imgs[0].shape[0] - 1) / 2 * 0.11
    if len(imgs) >= 3:
        rgb = np.dstack([_stretch(imgs[-1]), _stretch(imgs[len(imgs) // 2]), _stretch(imgs[0])])
        ax.imshow(rgb, origin="lower", extent=(half, -half, -half, half), interpolation="nearest")
    else:
        ax.imshow(_stretch(imgs[0]), origin="lower", cmap="gray_r", extent=(half, -half, -half, half), interpolation="nearest")
    for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):            # ticks beside the source, not on it
        ax.plot([dx * 0.45, dx * 0.9], [dy * 0.45, dy * 0.9], color="c", lw=1.2)
    ax.set_xlim(half, -half)
    ax.set_xlabel('arcsec (N up, E left)', fontsize=8)
    ax.tick_params(labelsize=7)


def draw_aligned(ax, img, title=""):
    """A strip-aligned cut-out beside its 2-D panel (same rows)."""

    if img is None or not np.isfinite(img).any():
        ax.text(0.5, 0.5, "no\nimage", ha="center", va="center", transform=ax.transAxes, fontsize=6)
    else:
        n = img.shape[0]
        ax.imshow(_stretch(img), origin="lower", cmap="gray_r", interpolation="nearest", aspect="auto",
                  extent=(-n / 2, n / 2, -n / 2, n / 2))
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=7)


def vi_page(group, entries, out, direct_group=None, zoom: float = 0.0, dpi: int = 300, catalog=None) -> Path | None:
    """One page for ``entries``: dicts with ``ID`` and optionally ``center_A`` (marked line), ``z`` (labels the
    common lines) and ``note``.  Returns the figure path (None when no source has a 2-D product)."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    G = Path(group)
    D = Path(direct_group) if direct_group else G
    cat = catalog if catalog is not None else Table.read(G / "imaging" / "catalogs" / "direct_catalog.ecsv", format="ascii.ecsv")
    row_of = {int(r["ID"]): r for r in cat}
    from ..grism.store import list_2d

    by_id = {int(p.name.split("_ID")[1].split("_")[0]): p for p in list_2d(G / "grism" / "extract2d")}
    entries = [e for e in entries if int(e["ID"]) in by_id]
    if not entries:
        return None
    n = len(entries)
    fig = plt.figure(figsize=(15, 4.6 * n))
    outer = GridSpec(n, 1, figure=fig, hspace=0.35)
    for k, ent in enumerate(entries):
        sid = int(ent["ID"])
        f2 = str(by_id[sid])
        lam_line = float(ent["center_A"]) / 1e4 if ent.get("center_A") is not None and np.isfinite(ent.get("center_A")) else None
        z = float(ent["z"]) if ent.get("z") is not None and np.isfinite(ent.get("z")) else None
        h = open_2d(f2)
        nexp = len(frame_indices(h))
        bands = embedded_bands(h)
        aligned = bool(bands)
        inner = outer[k].subgridspec(nexp + 2, 3 if aligned else 2, width_ratios=[1, 0.34, 5.5] if aligned else [1, 5.5],
                                     height_ratios=[1] * (nexp + 1) + [1.6], wspace=0.08, hspace=0.06)
        src = row_of.get(sid)
        ax_d = fig.add_subplot(inner[:, 0])
        stamp, dname, dsca = (None, None, None)
        if aligned:                                   # north-up cut-outs in the 2-D product (several bands: colour)
            draw_northup(ax_d, h, bands)
            dsca = frame_header(h, 0).get("SCA") if frame_header(h, 0) is not None else "?"
            if src is not None:
                title = f"ID{sid} (SCA{dsca}, {'+'.join(bands)})\nmag {src['mag_ab']:.2f}, r50 {src['flux_radius']:.1f} px"
                title += f"\nz = {z:.4f}" if z is not None else ""
                title += f"\n{ent['note']}" if ent.get("note") else ""
                ax_d.set_title(title, fontsize=9)
        elif src is not None:
            stamp, dname, dsca = direct_stamp(D, float(src["RA"]), float(src["DEC"]))
        if stamp is not None:
            stamp = np.where(np.isfinite(stamp), stamp, np.nanmedian(stamp))          # masked pixels: no white spots
            v = np.nanpercentile(stamp, [5, 99.5])
            ax_d.imshow(stamp, origin="lower", cmap="inferno", vmin=v[0], vmax=v[1], extent=(-25.5, 25.5, -25.5, 25.5))
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):                         # ticks beside the source, not on it
                ax_d.plot([dx * 4, dx * 8], [dy * 4, dy * 8], color="c", lw=1.2)
            title = f"ID{sid} (SCA{dsca})\nmag {src['mag_ab']:.2f}, r50 {src['flux_radius']:.1f} px"
            if z is not None:
                title += f"\nz = {z:.4f}"
            if ent.get("note"):
                title += f"\n{ent['note']}"
            ax_d.set_title(title, fontsize=9)
        elif not aligned:
            ax_d.set_title(f"ID{sid}: no direct image", fontsize=9)
        if not aligned:
            ax_d.set_xlabel("px")
        ax_d.set_aspect("equal")
        aband = None
        if aligned:   # the band nearest the line (or the grism centre) for the strip-aligned cut-outs
            from ..imaging.workflow import BAND_PIVOT_UM

            aband = min(bands, key=lambda b: abs(BAND_PIVOT_UM.get(b.upper(), 99.0) - (lam_line or 1.45)))
        # spectra on one wavelength axis
        sw = h["LINE2D"].header["wave_1"] + np.arange(h["LINE2D"].data.shape[1]) * h["LINE2D"].header["d_wave"]
        t = Table.read(f2.replace("spec_2d_", "spec_1d_").replace("extract2d", "extract1d").replace(".fits", ".dat"), format="ascii")
        wl1 = np.asarray(t["wavelength_um"], float)
        col = "flux_opt" if "flux_opt" in t.colnames else "flux"
        ecol = "fluxerr_opt" if "fluxerr_opt" in t.colnames else "fluxerr"
        e1 = np.asarray(t[ecol], float)
        usable = np.isfinite(e1) & (e1 > 0) & (e1 < 3 * np.nanmedian(e1[np.isfinite(e1) & (e1 > 0)]))   # cut the noisy band edges
        full = (wl1[usable].min(), wl1[usable].max()) if usable.any() else (sw[0], sw[-1])
        xr = (lam_line - zoom, lam_line + zoom) if (zoom and lam_line) else full
        axes = []
        panels = [(f"LINE2D-{e}", np.asarray(h[f"WAVE-{e}"].data["wavelength"]), f"exposure {e + 1}") for e in range(nexp)]
        panels.append(("LINE2D", sw, "coadd"))
        for p, (ext, wl, label) in enumerate(panels):
            if aligned:   # the direct image on this strip's geometry: rows = its rows, columns along wavelength
                cube, idx = (h[f"ALIGN_{aband}"].data, p) if ext != "LINE2D" else (h[f"ALIGNROLL_{aband}"].data, 0)
                draw_aligned(fig.add_subplot(inner[p, 1]), cube[idx] if cube is not None and idx < len(cube) else None,
                             aband if p == 0 else "")
            ax = fig.add_subplot(inner[p, 2 if aligned else 1], sharex=axes[0] if axes else None)
            img = np.nan_to_num(np.asarray(h[ext].data, float))          # masked pixels as 0, not blank
            sel = (wl >= xr[0]) & (wl <= xr[1])
            part = img[:, sel] if sel.any() else img
            med = np.median(part)
            rms = 1.4826 * np.median(np.abs(part - med)) or 1.0
            v = (med - 2 * rms, med + 6 * rms)
            edges = np.r_[wl[0] - (wl[1] - wl[0]) / 2, (wl[1:] + wl[:-1]) / 2, wl[-1] + (wl[-1] - wl[-2]) / 2]
            ax.pcolormesh(edges, np.arange(img.shape[0] + 1) - img.shape[0] / 2, img, cmap="inferno", vmin=v[0], vmax=v[1],
                          shading="flat", rasterized=True)
            ax.text(0.005, 0.80, label, transform=ax.transAxes, color="k", fontsize=8, bbox=dict(fc="w", ec="none", alpha=0.8, pad=1))
            ax.set_ylabel("px", fontsize=8)
            if lam_line:
                ax.axvline(lam_line, color="C3", lw=0.6, alpha=0.7)
            ax.tick_params(labelbottom=False, labelsize=7)
            axes.append(ax)
        ax1 = fig.add_subplot(inner[nexp + 1, 2 if aligned else 1], sharex=axes[0])
        ax1.fill_between(wl1, -np.asarray(t[ecol], float), np.asarray(t[ecol], float), color="0.85", step="mid", lw=0)
        ax1.step(wl1, t[col], where="mid", lw=0.6, color="C0", label="optimal" if col.endswith("_opt") else "boxcar")
        if lam_line:
            ax1.axvline(lam_line, color="C3", lw=0.6, alpha=0.7)
            ax1.text(0.005, 0.88, f"line at {lam_line:.4f} um", transform=ax1.transAxes, fontsize=8)
        sel = (wl1 >= xr[0]) & (wl1 <= xr[1])
        if sel.any():
            lo, hi = np.nanpercentile(np.asarray(t[col], float)[sel], [0.5, 99.9])
            ax1.set_ylim(lo - 0.2 * (hi - lo), hi + 0.25 * (hi - lo))
        ax1.set_xlim(*xr)
        if z is not None:                                        # the common lines at this redshift
            seen = []
            for rest, name in sorted(LABEL_LINES.items()):
                lam = rest * (1 + z) / 1e4
                if not (xr[0] < lam < xr[1]):
                    continue
                for ax in axes + [ax1]:
                    ax.axvline(lam, color="0.5", lw=0.5, ls=":", alpha=0.8)
                if name:
                    lift = 0.04 * sum(abs(lam - s) < 0.025 for s in seen)
                    ax1.text(lam, 0.97 - lift, name, transform=ax1.get_xaxis_transform(), fontsize=7, color="0.3", ha="center", va="top")
                    seen.append(lam)
        ax1.set_xlabel("wavelength [um]"); ax1.set_ylabel("f_lambda [1e-17 cgs]", fontsize=8); ax1.tick_params(labelsize=7)
        h.close()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out

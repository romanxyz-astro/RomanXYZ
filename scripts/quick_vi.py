"""Quick visual inspection of extracted sources from the 2-D products alone (before extract1d), to judge whether
the extraction list is worth its CPU.

    pixi run python scripts/quick_vi.py <output_root>/<group> --out <dir under the restricted root> [--per-bin 6]

A stratified random sample of the sources whose combined 2-D product exists:

* direct-image S/N bins 10-20, 20-50, 50-200, >200, each split compact / extended (``flux_radius`` vs
  ``--extended-radius``, the 2-D product policy);
* one extra stratum: sources within ``--bright-arcsec`` of a brighter neighbour with mag < ``--bright-mag``
  (diffraction-spike and halo fragments sit there).

Per source, one row: the direct cut-out (north up, from the product) and, on one wavelength axis, the coadded
SPEC2D, CONTAM2D and LINE2D, LINE2D of each roll, and a 1-D boxcar (+-3 rows of SPEC2D - CONTAM2D, with its
error and the contamination's boxcar).  The title gives direct S/N, size, mag, repeat detections (n_det / n_cover),
the brighter neighbour, and the grism continuum S/N (boxcar summed over 1.2-1.8 um, against the empirical
pixel-to-pixel noise).

Writes ``quick_vi_pNN.png`` pages and ``quick_vi_index.ecsv`` (page, ID, stratum, properties, and an empty ``vi``
column for grades), and prints counts only: products and samples per stratum, and (``--stats``) the grism continuum
S/N of many products per stratum in bins.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

SNR_BINS = (10.0, 20.0, 50.0, 200.0, np.inf)


def _wave_axis(h, ext="LINE2D"):
    hd = h[ext].header
    return hd["WAVE_1"] + np.arange(h[ext].data.shape[1]) * hd["D_WAVE"]


def _panel(ax, img, wl, label, xr):
    img = np.nan_to_num(np.asarray(img, float))
    sel = (wl >= xr[0]) & (wl <= xr[1])
    part = img[:, sel] if sel.any() else img
    med = np.median(part)
    rms = 1.4826 * np.median(np.abs(part - med)) or 1.0
    edges = np.r_[wl[0] - (wl[1] - wl[0]) / 2, (wl[1:] + wl[:-1]) / 2, wl[-1] + (wl[-1] - wl[-2]) / 2]
    ax.pcolormesh(edges, np.arange(img.shape[0] + 1) - img.shape[0] / 2, img, cmap="inferno", vmin=med - 2 * rms,
                  vmax=med + 6 * rms, shading="flat", rasterized=True)
    ax.text(0.005, 0.72, label, transform=ax.transAxes, fontsize=7, bbox=dict(fc="w", ec="none", alpha=0.8, pad=1))
    ax.set_yticks([])
    ax.tick_params(labelbottom=False, labelsize=6)


def boxcar(h, half=3):
    """1-D boxcar of the coadd: (wave, flux - contam, err, contam, continuum S/N over 1.2-1.8 um)."""

    wl = _wave_axis(h, "SPEC2D")
    spec, cont = np.asarray(h["SPEC2D"].data, float), np.nan_to_num(np.asarray(h["CONTAM2D"].data, float))
    wht = np.asarray(h["WHT2D"].data, float)
    c = spec.shape[0] // 2
    rows = slice(c - half, c + half + 1)
    var = np.where(wht[rows] > 0, 1.0 / np.where(wht[rows] > 0, wht[rows], 1.0), np.nan)
    f = np.nansum(spec[rows] - cont[rows], axis=0)
    e = np.sqrt(np.nansum(var, axis=0))
    e[~np.isfinite(e) | (e == 0)] = np.nan
    cc = np.nansum(cont[rows], axis=0)
    band = (wl > 1.2) & (wl < 1.8) & np.isfinite(e)
    snr = np.nan
    if band.sum() > 10:      # empirical per-pixel noise from neighbour differences (WHT2D omits sky/contamination residuals)
        sig = 1.4826 * np.nanmedian(np.abs(np.diff(f[band]) - np.nanmedian(np.diff(f[band])))) / np.sqrt(2)
        snr = float(np.nansum(f[band]) / (sig * np.sqrt(band.sum()))) if sig > 0 else np.nan
    return wl, f, e, cc, snr


def strata(cat, have, ext_r, bright_mag, bright_arcsec):
    """Stratum label per catalog row (None: no product); the brighter-neighbour distance [arcsec]."""

    import astropy.units as u
    from astropy.coordinates import SkyCoord

    ids = np.asarray(cat["ID"], int)
    snr = np.asarray(cat["snr"], float)
    r = np.asarray(cat["flux_radius"], float)
    mag = np.asarray(cat["mag_ab"], float)
    pos = SkyCoord(np.asarray(cat["RA"], float), np.asarray(cat["DEC"], float), unit="deg")
    bright = np.flatnonzero(np.isfinite(mag) & (mag < bright_mag))
    near = np.full(len(cat), np.inf)
    if bright.size:
        idx, sep, _ = pos.match_to_catalog_sky(pos[bright], nthneighbor=1)
        near = sep.to(u.arcsec).value
        selfm = bright[idx] == np.arange(len(cat))                # a bright source matches itself: take the next one
        if selfm.any() and bright.size > 1:
            idx2, sep2, _ = pos[selfm].match_to_catalog_sky(pos[bright], nthneighbor=2)
            near[selfm] = sep2.to(u.arcsec).value
        elif selfm.any():
            near[selfm] = np.inf
    lab = np.full(len(cat), None, object)
    for k in range(len(cat)):
        if ids[k] not in have or not np.isfinite(snr[k]) or snr[k] < SNR_BINS[0]:
            continue
        if near[k] < bright_arcsec:
            lab[k] = "near_bright"
            continue
        b = int(np.searchsorted(SNR_BINS, snr[k], side="right")) - 1
        hi = SNR_BINS[b + 1]
        lab[k] = f"snr{SNR_BINS[b]:g}-{hi:g}_{'ext' if np.isfinite(r[k]) and r[k] >= ext_r else 'cmp'}"
    return lab, near


def page(rows, cat_of, prod, out, dpi):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    from romanxyz.products.vi import draw_northup, embedded_bands

    fig = plt.figure(figsize=(15, 3.9 * len(rows)))
    outer = GridSpec(len(rows), 1, figure=fig, hspace=0.45)
    snrs = {}
    for k, (sid, stratum, near) in enumerate(rows):
        src = cat_of[sid]
        with fits.open(prod[sid]) as h:
            rolls = sorted(x.name for x in h if x.name.startswith("LINE2D-ROLL"))
            names = [("SPEC2D", "coadd"), ("CONTAM2D", "contamination"), ("LINE2D", "continuum-filtered")]
            names += [(n, "roll " + n.split("ROLL")[1]) for n in rolls]
            inner = outer[k].subgridspec(len(names) + 1, 2, width_ratios=[1, 6], height_ratios=[1] * len(names) + [1.8],
                                         wspace=0.06, hspace=0.05)
            ax_d = fig.add_subplot(inner[:, 0])
            bands = embedded_bands(h)
            if bands:
                draw_northup(ax_d, h, bands)
            else:
                ax_d.text(0.5, 0.5, "no direct\ncut-out", ha="center", va="center", transform=ax_d.transAxes)
            wl1, f, e, cc, gsnr = boxcar(h)
            snrs[sid] = gsnr
            ok = np.isfinite(e)
            xr = (wl1[ok].min(), wl1[ok].max()) if ok.any() else (wl1[0], wl1[-1])
            nb = f"{near:.1f}\"" if np.isfinite(near) else "none"
            ax_d.set_title(f"ID{sid} [{stratum}]\nS/N {float(src['snr']):.0f}, r50 {float(src['flux_radius']):.1f} px, "
                           f"mag {float(src['mag_ab']):.2f}\nn_det/n_cover {_get(src, 'n_det')}/{_get(src, 'n_cover')}, "
                           f"bright nbr {nb}\ngrism cont. S/N {gsnr:.1f}, N_EXP {h[0].header.get('N_COADD', '?')}",
                           fontsize=8)
            axes = []
            for p, (ext, label) in enumerate(names):
                ax = fig.add_subplot(inner[p, 1], sharex=axes[0] if axes else None)
                _panel(ax, h[ext].data, _wave_axis(h, ext), label, xr)
                axes.append(ax)
            ax1 = fig.add_subplot(inner[len(names), 1], sharex=axes[0])
            ax1.fill_between(wl1, -np.nan_to_num(e), np.nan_to_num(e), color="0.85", step="mid", lw=0)
            ax1.step(wl1, f, where="mid", lw=0.6, color="C0", label="boxcar - contam")
            ax1.step(wl1, cc, where="mid", lw=0.6, color="C3", alpha=0.7, label="contam")
            if ok.any():
                lo, hi = np.nanpercentile(f[ok], [1, 99.5])
                ax1.set_ylim(lo - 0.3 * (hi - lo), hi + 0.3 * (hi - lo))
            ax1.set_xlim(*xr)
            ax1.legend(fontsize=6, loc="upper right")
            ax1.set_xlabel("wavelength [um]", fontsize=7)
            ax1.tick_params(labelsize=6)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return snrs


def _get(row, name):
    return int(row[name]) if name in row.colnames else "?"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--catalog", type=Path, default=None, help="default <group>/imaging/catalogs/direct_catalog.ecsv")
    ap.add_argument("--per-bin", type=int, default=6)
    ap.add_argument("--per-page", type=int, default=6)
    ap.add_argument("--extended-radius", type=float, default=1.8)
    ap.add_argument("--bright-mag", type=float, default=18.0)
    ap.add_argument("--bright-arcsec", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--stats", type=int, default=2000,
                    help="also bin the grism continuum S/N of up to this many random products per stratum (counts only)")
    a = ap.parse_args(argv)

    from romanxyz.restricted import is_under, restricted_root

    root = restricted_root({})
    if root is not None and not is_under(a.out, root):
        raise SystemExit(f"--out must be under the restricted root ({root})")
    cat = Table.read(a.catalog or a.group / "imaging" / "catalogs" / "direct_catalog.ecsv", format="ascii.ecsv")
    prod = {}
    for f in (a.group / "grism" / "extract2d").glob("spec_2d_*_comb.fits"):
        try:
            prod[int(f.name.rsplit("_ID", 1)[1].split("_")[0])] = f
        except (IndexError, ValueError):
            continue
    lab, near = strata(cat, set(prod), a.extended_radius, a.bright_mag, a.bright_arcsec)
    ids = np.asarray(cat["ID"], int)
    cat_of = {int(r["ID"]): r for r in cat}
    rng = np.random.default_rng(a.seed)
    picked = []
    names = sorted({x for x in lab if x is not None})
    print(f"products found: {len(prod)}")
    for s in names:
        k = np.flatnonzero(lab == s)
        take = rng.choice(k, size=min(a.per_bin, k.size), replace=False)
        picked += [(int(ids[j]), s, float(near[j])) for j in take]
        print(f"stratum {s}: products {k.size}, sampled {take.size}")
    index = []
    for p in range(0, len(picked), a.per_page):
        rows = picked[p:p + a.per_page]
        out = a.out / f"quick_vi_p{p // a.per_page + 1:02d}.png"
        snrs = page(rows, cat_of, prod, out, a.dpi)
        index += [(p // a.per_page + 1, sid, s, float(cat_of[sid]["snr"]), float(cat_of[sid]["flux_radius"]),
                   float(cat_of[sid]["mag_ab"]), nb, snrs.get(sid, np.nan), "") for sid, s, nb in rows]
    Table(rows=index or None, names=["page", "ID", "stratum", "snr", "flux_radius", "mag_ab", "bright_nbr_arcsec",
                                     "grism_cont_snr", "vi"],
          dtype=[int, int, str, float, float, float, float, float, str]).write(a.out / "quick_vi_index.ecsv",
                                                                                format="ascii.ecsv", overwrite=True)
    if a.stats > 0:
        print("grism continuum S/N (boxcar, 1.2-1.8 um) per stratum: n | <0 | 0-3 | 3-10 | >10")
        for s in names:
            k = np.flatnonzero(lab == s)
            k = rng.choice(k, size=min(a.stats, k.size), replace=False)
            v = []
            for j in k:
                try:
                    with fits.open(prod[int(ids[j])]) as h:
                        v.append(boxcar(h)[4])
                except Exception:  # noqa: BLE001 - a product being written
                    continue
            v = np.asarray(v, float)
            v = v[np.isfinite(v)]
            print(f"{s} | {v.size} | {(v < 0).sum()} | {((v >= 0) & (v < 3)).sum()} | {((v >= 3) & (v < 10)).sum()} | {(v >= 10).sum()}")
    gs = np.array([r[7] for r in index], float)
    print(f"pages written: {(len(picked) + a.per_page - 1) // a.per_page}; sources: {len(picked)}")
    if gs.size:
        print("grism continuum S/N of the sample: <3: %d, 3-10: %d, >10: %d" % ((gs < 3).sum(), ((gs >= 3) & (gs < 10)).sum(),
                                                                                  (gs >= 10).sum()))


if __name__ == "__main__":
    main()

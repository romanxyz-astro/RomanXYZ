"""Quick-look mosaics of the whole WFI field (all SCAs of a group), direct and/or grism.

One exposure per SCA (``imaging/prepared/*_bkgsub.fits``, ``grism/prepared/*_prep.fits``) is block-averaged
``bin`` x ``bin`` and resampled onto one north-up tangent-plane grid (pixel = bin x 0.11"): every mosaic pixel
looks up its SCA pixel through that SCA's WCS (no gaps).  :func:`write_mosaic` saves it as ASDF (data + FITS-WCS
keywords + provenance) and/or FITS, and a PNG with the SCA outlines and optional markers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS


def frames(group: Path, kind: str):
    """{sca: path} of the first exposure of each SCA."""

    sub, pat = ("imaging/prepared", "*_bkgsub.fits") if kind == "direct" else ("grism/prepared", "*_prep.fits")
    out = {}
    for f in sorted((group / sub).glob(pat)):
        sca = fits.getheader(f, 0).get("RG_SCA")
        if sca is not None and int(sca) not in out:
            out[int(sca)] = f
    return out


def binned(path, b):
    with fits.open(path, memmap=True, lazy_load_hdus=True) as h:
        d = np.asarray(h["SCI"].data, float)
        w = WCS(h["SCI"].header)
    ny, nx = (d.shape[0] // b) * b, (d.shape[1] // b) * b
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            blk = np.nanmean(d[:ny, :nx].reshape(ny // b, b, nx // b, b), axis=(1, 3))
    return blk, w, d.shape


def mosaic(group: Path, kind: str, b: int):
    fr = frames(group, kind)
    if not fr:
        return None
    data = {s: binned(p, b) for s, p in fr.items()}
    # centre and extent from the SCA corners
    corners = []
    for s, (blk, w, shape) in data.items():
        ny, nx = shape
        corners.append(np.array(w.pixel_to_world_values([0, nx - 1, nx - 1, 0], [0, 0, ny - 1, ny - 1])).T)
    allc = np.vstack(corners)
    ra0 = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(allc[:, 0])))))
    dec0 = float(np.mean(allc[:, 1]))
    scale = 0.11 * b / 3600.0
    t = WCS(naxis=2)
    t.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    t.wcs.crval = [ra0 % 360, dec0]
    t.wcs.cdelt = [-scale, scale]
    t.wcs.crpix = [1, 1]
    px, py = t.world_to_pixel_values(allc[:, 0], allc[:, 1])
    x0, y0 = np.floor(px.min()) - 5, np.floor(py.min()) - 5
    nx_m, ny_m = int(np.ceil(px.max() - x0)) + 6, int(np.ceil(py.max() - y0)) + 6
    t.wcs.crpix = [1 - x0, 1 - y0]
    out = np.full((ny_m, nx_m), np.nan)
    outlines = {}
    for (s, (blk, w, shape)), c in zip(data.items(), corners):
        cx, cy = t.world_to_pixel_values(c[:, 0], c[:, 1])
        outlines[s] = (cx, cy)
        xa, xb = int(max(np.floor(cx.min()), 0)), int(min(np.ceil(cx.max()) + 1, nx_m))
        ya, yb = int(max(np.floor(cy.min()), 0)), int(min(np.ceil(cy.max()) + 1, ny_m))
        gy, gx = np.mgrid[ya:yb, xa:xb]
        ra, dec = t.pixel_to_world_values(gx.ravel(), gy.ravel())
        sx, sy = w.world_to_pixel_values(ra, dec)
        bx, by = np.floor((sx + 0.5) / b).astype(int), np.floor((sy + 0.5) / b).astype(int)
        ok = (bx >= 0) & (bx < blk.shape[1]) & (by >= 0) & (by < blk.shape[0])
        vals = np.full(bx.shape, np.nan)
        vals[ok] = blk[by[ok], bx[ok]]
        tile = out[ya:yb, xa:xb].ravel()
        put = ok & np.isfinite(vals)
        tile[put] = vals[put]
        out[ya:yb, xa:xb] = tile.reshape(yb - ya, xb - xa)
    return out, t, outlines



def write_mosaic(group: Path, prefix: Path, kinds=("direct", "grism"), b: int = 8, marks=None, dpi: int = 300,
                 formats=("asdf",), meta: dict | None = None) -> dict:
    """Mosaics of ``kinds`` written as ``<prefix>_<kind>.asdf|.fits`` and one ``<prefix>.png``; returns the paths.

    ``marks``: a Table (or ECSV path) with ``RA, DEC`` [and ``label``] drawn as circles."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.visualization import AsinhStretch, ImageNormalize, PercentileInterval

    group, prefix = Path(group), Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    out, res = {}, {}
    for kind in kinds:
        m = mosaic(group, kind, b)
        if m is None:
            continue
        img, w, outlines = m
        res[kind] = m
        hdr = w.to_header()
        if "fits" in formats:
            p = Path(f"{prefix}_{kind}.fits")
            fits.PrimaryHDU(img.astype(np.float32), header=hdr).writeto(p, overwrite=True)
            out[f"{kind}_fits"] = p
        if "asdf" in formats:
            import asdf

            p = Path(f"{prefix}_{kind}.asdf")
            tree = {"data": img.astype(np.float32), "wcs_fits": {k: hdr[k] for k in hdr},
                    "meta": {"kind": kind, "pixel_scale_arcsec": 0.11 * b, "n_sca": len(outlines), "group": group.name,
                             "units": "e-/s per native pixel (block mean)", **(meta or {})}}
            asdf.AsdfFile(tree).write_to(p)
            out[f"{kind}_asdf"] = p
    if not res:
        return out
    if marks is not None and not isinstance(marks, Table):
        marks = Table.read(marks, format="ascii.ecsv")
    fig, axes = plt.subplots(len(res), 1, figsize=(14, 6.5 * len(res)), squeeze=False)
    for ax, (kind, (img, w, outlines)) in zip(axes[:, 0], res.items()):
        norm = ImageNormalize(img[np.isfinite(img)], interval=PercentileInterval(99.5), stretch=AsinhStretch(0.05))
        ax.imshow(np.where(np.isfinite(img), img, np.nan), origin="lower", cmap="inferno", norm=norm, interpolation="nearest")
        for s, (cx, cy) in outlines.items():
            ax.plot(np.r_[cx, cx[0]], np.r_[cy, cy[0]], color="c", lw=0.6)
            ax.text(np.mean(cx), np.mean(cy), str(s), color="c", fontsize=11, ha="center", va="center", alpha=0.8)
        if marks is not None and len(marks):
            mx, my = w.world_to_pixel_values(np.asarray(marks["RA"], float), np.asarray(marks["DEC"], float))
            ax.scatter(mx, my, s=120, facecolors="none", edgecolors="lime", lw=1.2)
            if "label" in marks.colnames:
                for x, y, lab in zip(mx, my, marks["label"]):
                    ax.text(x + 25, y + 25, str(lab), color="lime", fontsize=8)
        ax.set_title(f"{kind}: all SCAs, north up, east left ({0.11 * b:.2f}\"/px)", fontsize=12)
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    out["png"] = Path(f"{prefix}.png")
    plt.savefig(out["png"], dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out

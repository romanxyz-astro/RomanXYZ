"""North-up mosaics at the native pixel scale, one per band, from every prepared direct exposure of the group.

All exposures of a band (any visit, roll or dither) are resampled onto one tangent-plane grid per group, north up
and east left, with the native pixel scale (the median of the inputs' WCS), and combined with inverse-variance
weights.  Each output pixel looks up its position in the exposure through the exposure's WCS (exact on a 16-px
control grid, interpolated between); the exposure is sampled bilinearly, its masked pixels (NaN, DO_NOT_USE, zero
error) carrying no weight.  The grid is shared by all bands, so the bands' mosaics align pixel for pixel.

Written to ``imaging/mosaics/<band>_mosaic.asdf`` -- arrays ``data`` (e-/s per native pixel), ``weight``
(inverse variance) and ``nexp``, with ``wcs`` (FITS keywords of the grid) and ``meta`` -- plus ``<band>_mosaic.png``
(binned preview) and, with three or more bands, ``rgb_mosaic.png``.  The arrays are memory-mapped when read
(:class:`romanxyz.imaging.cutouts.Mosaics`), so cut-outs never load a whole mosaic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

CONTROL_STEP = 16


def _footprint(path):
    with fits.open(path, memmap=False) as h:
        w = WCS(h["SCI"].header)
        ny, nx = h["SCI"].data.shape
        band = str(h[0].header.get("RG_ELEM", "") or "")
        scale = float(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))) * 3600.0
    corners = np.array(w.pixel_to_world_values([0, nx - 1, nx - 1, 0], [0, 0, ny - 1, ny - 1])).T
    return band, scale, corners


def group_grid(corners: list, scale_arcsec: float, margin: int = 20) -> WCS:
    """North-up TAN grid (pixel ``scale_arcsec``) covering every exposure footprint."""

    allc = np.vstack(corners)
    ra0 = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(allc[:, 0]))))) % 360.0)
    dec0 = float(np.mean(allc[:, 1]))
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra0, dec0]
    w.wcs.cdelt = [-scale_arcsec / 3600.0, scale_arcsec / 3600.0]
    w.wcs.crpix = [1.0, 1.0]
    x, y = w.world_to_pixel_values(allc[:, 0], allc[:, 1])
    x0, y0 = np.floor(x.min()) - margin, np.floor(y.min()) - margin
    w.wcs.crpix = [1.0 - x0, 1.0 - y0]
    w.pixel_shape = (int(np.ceil(x.max() - x0)) + margin + 1, int(np.ceil(y.max() - y0)) + margin + 1)
    return w


def resample_exposure(task):
    """``(ya, xa, num, den)``: inverse-variance weighted samples of one exposure on its box of the grid
    (``num`` = sum w s, ``den`` = sum w over the bilinear neighbours)."""

    from scipy.ndimage import map_coordinates

    path, grid_header, shape = task
    grid = WCS(fits.Header(grid_header))
    with fits.open(path, memmap=False) as h:
        sci = np.asarray(h["SCI"].data, np.float64)
        err = np.asarray(h["ERR"].data, np.float64)
        dq = np.asarray(h["DQ"].data).astype(np.uint32) if "DQ" in h else np.zeros(sci.shape, np.uint32)
        w = WCS(h["SCI"].header)
    good = np.isfinite(sci) & np.isfinite(err) & (err > 0) & ((dq & 1) == 0)
    wt = np.where(good, 1.0 / np.where(good, err, 1.0) ** 2, 0.0)
    ws = np.where(good, sci, 0.0) * wt
    ny, nx = sci.shape
    cx, cy = grid.world_to_pixel_values(*w.pixel_to_world_values([0, nx - 1, nx - 1, 0], [0, 0, ny - 1, ny - 1]))
    xa, xb = max(int(np.floor(cx.min())) - 2, 0), min(int(np.ceil(cx.max())) + 3, shape[1])
    ya, yb = max(int(np.floor(cy.min())) - 2, 0), min(int(np.ceil(cy.max())) + 3, shape[0])
    if xb <= xa or yb <= ya:
        return None
    # exact positions on a control grid, interpolated in between (the mapping is smooth to << 0.01 px)
    gx = np.r_[np.arange(xa, xb, CONTROL_STEP), xb - 1].astype(float)
    gy = np.r_[np.arange(ya, yb, CONTROL_STEP), yb - 1].astype(float)
    GX, GY = np.meshgrid(gx, gy)
    ex, ey = w.world_to_pixel_values(*grid.pixel_to_world_values(GX, GY))
    iy = np.interp(np.arange(ya, yb), gy, np.arange(gy.size))
    ix = np.interp(np.arange(xa, xb), gx, np.arange(gx.size))
    num = np.zeros((yb - ya, xb - xa), np.float32)
    den = np.zeros_like(num)
    for r0 in range(0, yb - ya, 512):                        # row chunks bound the memory per worker
        II, JJ = np.meshgrid(iy[r0:r0 + 512], ix, indexing="ij")
        px = map_coordinates(ex, [II, JJ], order=1, mode="nearest")
        py = map_coordinates(ey, [II, JJ], order=1, mode="nearest")
        inside = (px >= -0.5) & (px <= nx - 0.5) & (py >= -0.5) & (py <= ny - 0.5)
        num[r0:r0 + 512] = np.where(inside, map_coordinates(ws, [py, px], order=1, mode="constant", cval=0.0), 0.0)
        den[r0:r0 + 512] = np.where(inside, map_coordinates(wt, [py, px], order=1, mode="constant", cval=0.0), 0.0)
    return ya, xa, num, den


def _preview(img, out: Path, title: str, binning: int, dpi: int = 300):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import warnings

    ny, nx = (s // binning * binning for s in img.shape)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # empty blocks off the footprint
        small = np.nanmean(img[:ny, :nx].reshape(ny // binning, binning, nx // binning, binning), axis=(1, 3))
    fin = small[np.isfinite(small)]
    if not fin.size:
        return
    med, sig = np.median(fin), 1.4826 * np.median(np.abs(fin - np.median(fin))) or 1.0
    disp = np.arcsinh((np.nan_to_num(small, nan=med) - med) / (3 * sig))
    fig, ax = plt.subplots(figsize=(12, 12 * small.shape[0] / small.shape[1] + 0.6))
    ax.imshow(disp, origin="lower", cmap="gray_r", vmin=-1, vmax=np.percentile(disp, 99.8), interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _rgb_preview(arrays: list, out: Path, binning: int, dpi: int = 300):
    """Blue to red in the given order (shortest wavelength first); asinh (Lupton-like) stretch."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chans = []
    for img in arrays:
        import warnings

        ny, nx = (s // binning * binning for s in img.shape)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            small = np.nanmean(img[:ny, :nx].reshape(ny // binning, binning, nx // binning, binning), axis=(1, 3))
        fin = small[np.isfinite(small)]
        med, sig = np.median(fin), 1.4826 * np.median(np.abs(fin - np.median(fin))) or 1.0
        chans.append(np.nan_to_num((small - med) / sig, nan=0.0))
    rgb = np.dstack([chans[-1], chans[len(chans) // 2], chans[0]])
    rgb = np.arcsinh(np.clip(rgb, 0, None) / 3.0)
    rgb = np.clip(rgb / np.percentile(rgb, 99.8), 0, 1)
    fig, ax = plt.subplots(figsize=(12, 12 * rgb.shape[0] / rgb.shape[1] + 0.6))
    ax.imshow(rgb, origin="lower", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def build_mosaics(prepared: list, out_dir, n_workers: int = 1, scale_arcsec: float | None = None, preview_bin: int = 8,
                  overwrite: bool = False, meta: dict | None = None) -> dict:
    """Per-band mosaics of ``prepared`` direct exposures (FITS from the imaging prepare step); returns
    ``{band: path}``.  Existing mosaics are kept unless ``overwrite``."""

    import asdf

    from ..parallel import map_workers

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feet = map_workers(_footprint, [str(p) for p in prepared], n_workers)
    bands = sorted({b for b, _, _ in feet})
    scale = float(scale_arcsec) if scale_arcsec else float(np.median([s for _, s, _ in feet]))
    grid = group_grid([c for _, _, c in feet], scale)
    shape = (grid.pixel_shape[1], grid.pixel_shape[0])
    header = {k: grid.to_header()[k] for k in grid.to_header()}
    header.update({"NAXIS1": shape[1], "NAXIS2": shape[0]})
    paths = {}
    for band in bands:
        path = out_dir / f"{band or 'direct'}_mosaic.asdf"
        paths[band] = path
        if path.exists() and not overwrite:
            continue
        files = [str(p) for p, (b, _, _) in zip(prepared, feet) if b == band]
        tmp = {k: np.lib.format.open_memmap(out_dir / f".{band}_{k}.npy", mode="w+", dtype=np.float32 if k != "nexp" else np.uint16,
                                            shape=shape) for k in ("num", "den", "nexp")}
        for k in tmp:
            tmp[k][:] = 0
        step = max(int(n_workers), 1)
        for i in range(0, len(files), step):                 # in batches: each result is ~140 MB
            for res in map_workers(resample_exposure, [(f, header, shape) for f in files[i:i + step]], n_workers):
                if res is None:
                    continue
                ya, xa, num, den = res
                sl = (slice(ya, ya + num.shape[0]), slice(xa, xa + num.shape[1]))
                tmp["num"][sl] += num
                tmp["den"][sl] += den
                tmp["nexp"][sl] += (den > 0).astype(np.uint16)
        data = np.lib.format.open_memmap(out_dir / f".{band}_data.npy", mode="w+", dtype=np.float32, shape=shape)
        for j in range(0, shape[0], 2048):                   # chunked: no full-size temporaries
            d = tmp["den"][j:j + 2048]
            with np.errstate(invalid="ignore", divide="ignore"):
                data[j:j + 2048] = np.where(d > 0, tmp["num"][j:j + 2048] / d, np.nan)
        # plain-ndarray views of the memory maps: asdf serialises ndarrays, and the views copy nothing into memory
        af = asdf.AsdfFile({"data": data.view(np.ndarray), "weight": tmp["den"].view(np.ndarray),
                            "nexp": tmp["nexp"].view(np.ndarray), "wcs": header,
                            "meta": {"band": band, "pixel_scale_arcsec": scale, "n_exposures": len(files),
                                     "units": "e-/s per native pixel", "orientation": "north up, east left", **(meta or {})}})
        af.write_to(path)
        _preview(data, out_dir / f"{band or 'direct'}_mosaic.png", f"{band}: {len(files)} exposures, north up, east left, "
                 f"{scale:.3f}\"/px (preview binned {preview_bin}x)", preview_bin)
        del data, tmp
        for k in ("num", "den", "nexp", "data"):
            (out_dir / f".{band}_{k}.npy").unlink(missing_ok=True)
    if len(bands) >= 3:
        from .workflow import BAND_PIVOT_UM

        order = sorted(bands, key=lambda b: BAND_PIVOT_UM.get(b.upper(), 99.0))
        files = [asdf.open(paths[b], memmap=True) for b in order]
        try:
            _rgb_preview([af["data"] for af in files], out_dir / "rgb_mosaic.png", preview_bin)
        finally:
            for af in files:
                af.close()
    return paths

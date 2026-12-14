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

``combine: clip`` (v0.3): where at least ``clip_min_n`` exposures overlap, samples with
``|s - median| > clip_sigma / sqrt(w) + clip_frac |median|`` are rejected before the weighted mean (detector dots and
residual spikes carried by a minority of the exposures); with fewer, the plain inverse-variance mean.  Each exposure
is resampled once into ``cache_dir`` (an SSD directory; ~140 MB per exposure, removed per band) and the mosaic is
combined in ``clip_tile``-px tiles.  ``weight`` is then the sum of the kept weights, ``nexp`` the overlapping count.

``zp`` (next round, items 12 / 14): every exposure is scaled to the band's reference AB zero point
(``10^(0.4 (zp_ref - RG_ZP + dz))``, ``dz`` the measured per-program/epoch + per-SCA terms of :mod:`.zpterms`) before the
combine, so that the mosaic's e-/s refer to one zero point, ``meta.zeropoint_ab``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

CONTROL_STEP = 16


def _footprint(path, with_zp: bool = False):
    with fits.open(path, memmap=False) as h:
        w = WCS(h["SCI"].header)
        ny, nx = h["SCI"].data.shape
        band = str(h[0].header.get("RG_ELEM", "") or "")
        zp = h[0].header.get("RG_ZP")
        scale = float(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))) * 3600.0
    corners = np.array(w.pixel_to_world_values([0, nx - 1, nx - 1, 0], [0, 0, ny - 1, ny - 1])).T
    if with_zp:
        return band, scale, corners, (float(zp) if zp not in (None, "") else np.nan)
    return band, scale, corners


def _footprint_zp(path):
    return _footprint(path, with_zp=True)


def exposure_scales(files: list, zps: list, band: str, zp_cfg: dict | None) -> tuple[np.ndarray, float, list]:
    """``(scale, zp_ref, dz)``: per-exposure multiplicative factors that put each exposure on the band's reference AB
    zero point (item 14).  ``zp_cfg``: ``normalise`` (scale by 10^(0.4 (zp_ref - RG_ZP)): the per-SCA photometric
    keywords differ by ~0.04 mag rms), ``terms`` (a :mod:`.zpterms` table: measured per-program/epoch + per-SCA terms,
    ``RG_ZP - dz``), ``reference`` ({band: zp}; default the median RG_ZP of the band), ``epoch`` (term key
    granularity).  Without ``zp_cfg`` (or normalise false and no terms) every factor is 1 and ``zp_ref`` the median."""

    from .zpterms import exposure_zeropoint, term_lookup

    zps = np.asarray(zps, float)
    zp_ref = float(np.nanmedian(zps)) if np.isfinite(zps).any() else np.nan
    c = dict(zp_cfg or {})
    if (c.get("reference") or {}).get(band) is not None:
        zp_ref = float(c["reference"][band])
    terms = term_lookup(c.get("terms"))
    if not (c.get("normalise") or terms) or not np.isfinite(zp_ref):
        return np.ones(len(files)), zp_ref, [0.0] * len(files)
    out, dzs = [], []
    for f, z in zip(files, zps):
        if not np.isfinite(z):
            out.append(1.0)
            dzs.append(0.0)
            continue
        zc, dz = exposure_zeropoint(f, z, band, terms, str(c.get("epoch", "pass")))
        out.append(10 ** (0.4 * (zp_ref - zc)) if c.get("normalise", True) else 10 ** (0.4 * dz))
        dzs.append(dz)
    return np.asarray(out, float), zp_ref, dzs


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

    path, grid_header, shape = task[:3]
    fscale = float(task[3]) if len(task) > 3 else 1.0           # zero-point normalisation (exposure_scales)
    grid = WCS(fits.Header(grid_header))
    with fits.open(path, memmap=False) as h:
        sci = np.asarray(h["SCI"].data, np.float64) * fscale
        err = np.asarray(h["ERR"].data, np.float64) * fscale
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


def clipped_combine(s, w, min_n: int = 5, nsig: float = 3.0, frac: float = 0.1):
    """``(mean, weight, n, n_rejected)`` over axis 0 of samples ``s`` with weights ``w`` (0 / NaN = no sample):
    the prototype's clipped weighted mean where ``n >= min_n``, the weighted mean elsewhere."""

    import warnings

    s = np.asarray(s, np.float32)
    w = np.asarray(w, np.float32)
    ok = np.isfinite(s) & (w > 0)
    n = ok.sum(0)
    ww = np.where(ok, w, 0.0)
    sv = np.where(ok, s, 0.0)
    den = ww.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(den > 0, (ww * sv).sum(0) / den, np.nan)
    clip = n >= int(min_n)
    if not clip.any():
        return mean.astype(np.float32), den.astype(np.float32), n, np.zeros(n.shape, np.int32)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.where(ok, s, np.nan), axis=0)
        bad = ok & (np.abs(s - med) > nsig / np.sqrt(np.where(ok, w, 1.0)) + frac * np.abs(med)) & clip[None]
        kw = np.where(bad, 0.0, ww)
        kden = kw.sum(0)
        kmean = np.where(kden > 0, (kw * sv).sum(0) / kden, np.nan)
    use = clip & (kden > 0)
    out = np.where(use, kmean, mean).astype(np.float32)
    wout = np.where(use, kden, den).astype(np.float32)
    return out, wout, n, np.where(use, bad.sum(0), 0).astype(np.int32)


def _resample_to_cache(task):
    """:func:`resample_exposure` of one exposure, written to ``<cache>/<k>_{s,w}.npy``; returns its box or None."""

    path, header, shape, cache, k = task[:5]
    res = resample_exposure((path, header, shape) + tuple(task[5:6]))
    if res is None:
        return None
    ya, xa, num, den = res
    with np.errstate(invalid="ignore", divide="ignore"):
        np.save(Path(cache) / f"{k}_s.npy", np.where(den > 0, num / den, np.nan).astype(np.float32))
    np.save(Path(cache) / f"{k}_w.npy", den.astype(np.float32))
    return k, ya, xa, num.shape[0], num.shape[1]


def _clip_tile(task):
    y0, y1, x0, x1, entries, cache, opts = task
    if not entries:
        return y0, x0, None
    s = np.full((len(entries), y1 - y0, x1 - x0), np.nan, np.float32)
    w = np.zeros_like(s)
    for i, (k, ya, xa, h, wd) in enumerate(entries):
        a0, a1, b0, b1 = max(y0, ya), min(y1, ya + h), max(x0, xa), min(x1, xa + wd)
        ss = np.load(Path(cache) / f"{k}_s.npy", mmap_mode="r")
        sw = np.load(Path(cache) / f"{k}_w.npy", mmap_mode="r")
        s[i, a0 - y0:a1 - y0, b0 - x0:b1 - x0] = ss[a0 - ya:a1 - ya, b0 - xa:b1 - xa]
        w[i, a0 - y0:a1 - y0, b0 - x0:b1 - x0] = sw[a0 - ya:a1 - ya, b0 - xa:b1 - xa]
    data, wt, n, nrej = clipped_combine(s, w, opts["min_n"], opts["nsig"], opts["frac"])
    return y0, x0, (data, wt, n.astype(np.uint16), int(nrej.sum()), int((n >= opts["min_n"]).sum()))


def _combine_clipped(files, header, shape, out_dir, band, n_workers, cache_dir, opts, scales=None):
    """``(data, den, nexp)`` memory maps of one band, clipped combine; plus a stats dict."""

    import shutil

    from ..parallel import map_workers

    cache = Path(cache_dir or out_dir) / f".resampled_{band}"
    cache.mkdir(parents=True, exist_ok=True)
    sc = np.ones(len(files)) if scales is None else np.asarray(scales, float)
    boxes = [b for b in map_workers(_resample_to_cache, [(f, header, shape, str(cache), k, sc[k]) for k, f in enumerate(files)],
                                    n_workers) if b is not None]
    out = {k: np.lib.format.open_memmap(out_dir / f".{band}_{k}.npy", mode="w+", dtype=np.float32 if k != "nexp" else np.uint16,
                                        shape=shape) for k in ("data", "den", "nexp")}
    out["data"][:] = np.nan
    out["den"][:] = 0
    out["nexp"][:] = 0
    t = int(opts.get("tile", 1024))
    tasks = []
    for y0 in range(0, shape[0], t):
        for x0 in range(0, shape[1], t):
            y1, x1 = min(y0 + t, shape[0]), min(x0 + t, shape[1])
            ent = [b for b in boxes if b[1] < y1 and b[1] + b[3] > y0 and b[2] < x1 and b[2] + b[4] > x0]
            if ent:
                tasks.append((y0, y1, x0, x1, ent, str(cache), opts))
    nrej = nclip = 0
    for y0, x0, res in map_workers(_clip_tile, tasks, n_workers):
        if res is None:
            continue
        data, wt, n, r, c = res
        sl = (slice(y0, y0 + data.shape[0]), slice(x0, x0 + data.shape[1]))
        out["data"][sl], out["den"][sl], out["nexp"][sl] = data, wt, n
        nrej += r
        nclip += c
    shutil.rmtree(cache, ignore_errors=True)
    return out, {"combine": "clip", "clip_pixels": int(nclip), "rejected_samples": int(nrej), "clip_min_n": int(opts["min_n"]),
                 "clip_sigma": float(opts["nsig"]), "clip_frac": float(opts["frac"])}


def build_mosaics(prepared: list, out_dir, n_workers: int = 1, scale_arcsec: float | None = None, preview_bin: int = 8,
                  overwrite: bool = False, meta: dict | None = None, combine: str = "mean", clip: dict | None = None,
                  zp: dict | None = None) -> dict:
    """Per-band mosaics of ``prepared`` direct exposures (FITS from the imaging prepare step); returns
    ``{band: path}``.  Existing mosaics are kept unless ``overwrite``.  ``combine``: ``mean`` (inverse-variance) or
    ``clip`` (``clip``: ``min_n``, ``nsig``, ``frac``, ``tile``, ``cache_dir``; see the module docstring).
    ``zp`` (``imaging.mosaic.zp``): per-exposure zero-point normalisation and measured terms (:func:`exposure_scales`);
    the mosaic's ``meta.zeropoint_ab`` is the zero point its e-/s refer to (the band's reference, else the median)."""

    import asdf

    from ..parallel import map_workers

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feet4 = map_workers(_footprint_zp, [str(p) for p in prepared], n_workers)
    feet = [f[:3] for f in feet4]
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
        scales, zp_ref, dzs = exposure_scales(files, [f[3] for p, f in zip(prepared, feet4) if f[0] == band], band, zp)
        stats = {"combine": "mean", "zeropoint_ab": zp_ref,
                 "zp_normalised": bool(np.any(scales != 1.0)), "zp_scale_range": [float(scales.min()), float(scales.max())],
                 "zp_terms_rms": float(np.std(dzs))}
        if combine == "clip":
            c = dict(clip or {})
            opts = {"min_n": int(c.get("min_n", 5)), "nsig": float(c.get("nsig", 3.0)), "frac": float(c.get("frac", 0.1)),
                    "tile": int(c.get("tile", 1024))}
            tmp, cst = _combine_clipped(files, header, shape, out_dir, band, n_workers, c.get("cache_dir"), opts, scales)
            stats.update(cst)
            data = tmp.pop("data")
        else:
            tmp = {k: np.lib.format.open_memmap(out_dir / f".{band}_{k}.npy", mode="w+",
                                                dtype=np.float32 if k != "nexp" else np.uint16, shape=shape)
                   for k in ("num", "den", "nexp")}
            for k in tmp:
                tmp[k][:] = 0
            step = max(int(n_workers), 1)
            for i in range(0, len(files), step):                 # in batches: each result is ~140 MB
                for res in map_workers(resample_exposure, [(f, header, shape, scales[i + j]) for j, f in enumerate(files[i:i + step])],
                                       n_workers):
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
                                     "units": "e-/s per native pixel", "orientation": "north up, east left", **stats,
                                     **(meta or {})}})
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

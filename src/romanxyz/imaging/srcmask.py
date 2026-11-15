"""Source masks grown with source size, for the direct-image background (v0.3).

A fixed 5-px dilation leaves the halo of a bright extended galaxy in the background mesh, which then over-subtracts
it (square patches around the galaxy).  Here every segment is dilated by ``r0 + k * r_eq`` (``r_eq`` = sqrt(area/pi)
of the segment, capped at ``rmax``):

* :func:`own_grown_mask` -- the exposure's own SEP segmentation (1.5 sigma, 5 px), grown;
* :func:`build_deep_mask` -- the segmentation of a deep mosaic (a previous pass's detection-band mosaic), grown,
  stored bit-packed (``np.packbits`` along x) next to a JSON with the mosaic grid;
* :func:`project_deep_mask` -- that mask looked up at every pixel of one exposure through its WCS (16-px control
  grid, nearest neighbour), so faint halos below the single-exposure limit are masked too.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_KERNEL = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], float)


def grow_by_size(seg, k: float = 2.5, r0: float = 3.0, rmax: float = 300.0) -> np.ndarray:
    """Every segment of ``seg`` (int labels, 0 = sky) dilated by ``r0 + k * r_eq`` px."""

    from scipy import ndimage

    seg = np.asarray(seg)
    if not seg.any():
        return np.zeros(seg.shape, bool)
    npix = np.bincount(seg.ravel())
    radius = np.minimum(r0 + k * np.sqrt(npix / np.pi), rmax)
    radius[0] = 0.0
    dist, (iy, ix) = ndimage.distance_transform_edt(seg == 0, return_indices=True)
    return dist <= radius[seg[iy, ix]]


def _sep_segmentation(data, good, err, thresh, minarea, bw):
    import sep

    sep.set_extract_pixstack(int(5e7))
    sep.set_sub_object_limit(8192)
    d = np.ascontiguousarray(np.where(good, data, 0.0), np.float32)
    bkg = sep.Background(d, mask=~good, bw=bw, bh=bw)
    if err is None:
        err = bkg.globalrms
    _, seg = sep.extract(d - bkg.back(), thresh, err=err, mask=~good, minarea=minarea, deblend_cont=1.0,
                         filter_kernel=_KERNEL, segmentation_map=True)
    return seg


def own_segmentation(img, good=None, thresh: float = 1.5, minarea: int = 5) -> np.ndarray:
    """SEP segmentation (no deblending) of one background-subtracted-or-not exposure."""

    img = np.asarray(img, float)
    good = np.isfinite(img) if good is None else (np.asarray(good, bool) & np.isfinite(img))
    med = np.nanmedian(img[good][::7]) if good.any() else 0.0
    return _sep_segmentation(img - med, good, None, thresh, minarea, 128)


def own_grown_mask(img, good=None, cfg: dict | None = None) -> np.ndarray:
    cfg = cfg or {}
    seg = own_segmentation(img, good, float(cfg.get("threshold", 1.5)), int(cfg.get("minarea", 5)))
    return grow_by_size(seg, float(cfg.get("grow_k", 2.5)), float(cfg.get("grow_r0", 3.0)), float(cfg.get("rmax", 300.0)))


def _deep_tile(task):
    """One tile of :func:`build_deep_mask`: segment ``[y0:y1, x0:x1]`` + ``m`` px margin, write the grown core packed.
    ``x0``, ``x1`` are multiples of 8; ``x1`` may run past the mosaic width (the core is padded with False)."""

    import asdf

    path, out, ny, nx, y0, y1, x0, x1, m, cfg = task
    ya, yb, xa, xb = max(y0 - m, 0), min(y1 + m, ny), max(x0 - m, 0), min(x1 + m, nx)
    with asdf.open(path, memmap=True, lazy_load=True) as af:
        data = np.array(af["data"][ya:yb, xa:xb], np.float32)
        wt = np.array(af["weight"][ya:yb, xa:xb], np.float32)
    good = np.isfinite(data) & (wt > 0)
    if good.mean() < 1e-3:
        return 0
    err = np.where(good, 1.0 / np.sqrt(np.where(good, wt, 1.0)), 1e10).astype(np.float32)
    seg = _sep_segmentation(data, good, err, float(cfg.get("deep_threshold", 1.5)), int(cfg.get("deep_minarea", 8)), 256)
    grown = grow_by_size(seg, float(cfg.get("grow_k", 2.5)), float(cfg.get("grow_r0", 3.0)), float(cfg.get("rmax", 300.0)))
    core = np.zeros((y1 - y0, x1 - x0), bool)
    part = grown[y0 - ya:y1 - ya, x0 - xa:min(x1, nx) - xa]
    core[:, :part.shape[1]] = part
    packed = np.lib.format.open_memmap(out, mode="r+")
    packed[y0:y1, x0 // 8:x1 // 8] = np.packbits(core, axis=1)
    packed.flush()
    return int(core.sum())


def build_deep_mask(mosaic_path, out_path, cfg: dict | None = None, n_workers: int = 1, tile: int = 4096, margin: int = 600,
                    overwrite: bool = False) -> Path:
    """Grown SEP segmentation of a deep mosaic (``<band>_mosaic.asdf``), bit-packed ``.npy`` + ``.json`` (grid)."""

    import asdf

    from ..parallel import map_workers

    cfg = cfg or {}
    out_path = Path(out_path)
    meta = out_path.with_suffix(".json")
    if out_path.exists() and meta.exists() and not overwrite:
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with asdf.open(mosaic_path, memmap=True, lazy_load=True) as af:
        ny, nx = af["data"].shape
        header = dict(af["wcs"])
    nx8 = (nx + 7) // 8 * 8
    packed = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8, shape=(ny, nx8 // 8))
    packed[:] = 0
    packed.flush()
    del packed
    tasks = [(str(mosaic_path), str(out_path), ny, nx, y0, min(y0 + tile, ny), x0, min(x0 + tile, nx8), margin, cfg)
             for y0 in range(0, ny, tile) for x0 in range(0, nx8, tile)]
    n = sum(map_workers(_deep_tile, tasks, n_workers))
    meta.write_text(json.dumps({"mosaic": str(mosaic_path), "shape": [ny, nx], "wcs": header, "n_masked": int(n), "cfg": cfg},
                               default=str))
    return out_path


def project_deep_mask(mask_path, exp_wcs, shape, step: int = 16) -> np.ndarray:
    """The deep mask (:func:`build_deep_mask`) at every pixel of an exposure with WCS ``exp_wcs`` and ``shape``."""

    from astropy.io import fits
    from astropy.wcs import WCS
    from scipy.ndimage import map_coordinates

    mask_path = Path(mask_path)
    info = json.loads(mask_path.with_suffix(".json").read_text())
    grid = WCS(fits.Header(info["wcs"]))
    mny, mnx = info["shape"]
    packed = np.load(mask_path, mmap_mode="r")
    ny, nx = shape
    gx = np.r_[np.arange(0, nx, step), nx - 1].astype(float)
    gy = np.r_[np.arange(0, ny, step), ny - 1].astype(float)
    GX, GY = np.meshgrid(gx, gy)
    mx, my = grid.world_to_pixel_values(*exp_wcs.pixel_to_world_values(GX, GY))
    if not (np.isfinite(mx).all() and np.isfinite(my).all()):
        return np.zeros(shape, bool)
    xa, xb = max(int(np.floor(mx.min())) - 2, 0), min(int(np.ceil(mx.max())) + 3, mnx)
    ya, yb = max(int(np.floor(my.min())) - 2, 0), min(int(np.ceil(my.max())) + 3, mny)
    out = np.zeros(shape, bool)
    if xb <= xa or yb <= ya:
        return out
    sub = np.unpackbits(np.asarray(packed[ya:yb, xa // 8:(xb + 7) // 8]), axis=1)
    x_off = (xa // 8) * 8
    iy = np.interp(np.arange(ny), gy, np.arange(gy.size))
    ix = np.interp(np.arange(nx), gx, np.arange(gx.size))
    for r0 in range(0, ny, 512):
        II, JJ = np.meshgrid(iy[r0:r0 + 512], ix, indexing="ij")
        px = np.rint(map_coordinates(mx, [II, JJ], order=1)).astype(int) - x_off
        py = np.rint(map_coordinates(my, [II, JJ], order=1)).astype(int) - ya
        inside = (px >= 0) & (px < sub.shape[1]) & (py >= 0) & (py < sub.shape[0])
        out[r0:r0 + 512] = inside & (sub[np.clip(py, 0, sub.shape[0] - 1), np.clip(px, 0, sub.shape[1] - 1)] > 0)
    return out

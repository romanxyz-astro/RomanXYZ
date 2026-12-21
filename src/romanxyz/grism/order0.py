"""Zeroth-order images on line candidates.

The line search vetoes a line that falls on the zeroth-order image of a bright source of the frame's source list
(``order0``, any exposure; :func:`romanxyz.grism.line_search.order0_index`).  That misses two kinds of culprit:

* sources whose order-1 trace is not on the frame (so not in its source list) but whose order-0 image is -- the
  rest of the Roman catalogue -- and bright stars / galaxies the Roman catalogue lacks (outside the imaging, or
  saturated inside it): Legacy DR10 (with its Gaia stars) and Euclid sources, magnitudes converted to the
  catalogue's ``mag_ab`` scale (:func:`external_sources`).  A line on such an image in at least ``min_exp_frac``
  of the exposures that cover it is vetoed (``order0_ext``; e.g. a G = 14 star 120 px beyond an SCA
  edge, outside the imaging);
* culprits nobody catalogued.  For every exposure the position whose zeroth order would land on the line is found
  (:class:`Order0Map`, the inverse of the sensitivity-weighted order-0 placement) and tested against the imaging
  footprint (inset by ``footprint_inset_arcsec``); ``order0_unchecked`` when it is outside the imaging in every
  exposure (geometric: ~95% of such lines are real, so a caution flag, never a cut).

``order0_nearby`` (caution) = an external / catalogue order-0 hit in any exposure short of the veto, or
``order0_unchecked``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULTS = {"enabled": True, "mag_limit": 22.0, "radius_pix": 5.0, "min_exp_frac": 0.5, "veto": True,
            "footprint": True, "footprint_inset_arcsec": 1.0, "legacy": None, "euclid": None, "table": None,
            "match_arcsec": 1.0}
NPIX = 4088
GX = np.arange(-900, 5001, 200.0)
GY = np.arange(-900, 6401, 200.0)
REF_XY = (2044.0, 3500.0)


def _models(trace_cfg: dict):
    from .sensitivity import Sensitivity
    from .trace import build_trace_model

    return (build_trace_model({**trace_cfg, "order": "0", "wave_range_um": (0.95, 1.95)}),
            Sensitivity({"backend": "optical_model", "order": "0"}))


def order0_centre(tm0, se0, sca: int, x0: float, y0: float):
    """Sensitivity-weighted centre (dx, dy) of a source's order-0 image relative to its direct position (NaNs off the
    model)."""

    dxs, dys, w = tm0.trace(sca, float(x0), float(y0))
    if dxs.size < 3:
        return np.nan, np.nan
    s = np.clip(se0(sca, w), 0, None)
    if s.sum() <= 0:
        return np.nan, np.nan
    s = s / s.sum()
    return float(np.sum(dxs * s)), float(np.sum(dys * s))


def offset_grid(task):
    """``(sca, dx, dy)``: the order-0 offset on the (GX, GY) grid of one SCA (base model; bound to the pointing of the
    reference frame ``ref``, a source list of that SCA, for backends that need one).  ``task``: (trace_cfg, sca[, ref])."""

    trace_cfg, sca, ref = (*task, None)[:3]
    tm0, se0 = _models(trace_cfg)
    if ref is not None:
        tm0 = tm0.bind_pointing(ref)
    dx = np.full((GX.size, GY.size), np.nan)
    dy = np.full_like(dx, np.nan)
    for i, x in enumerate(GX):
        for j, y in enumerate(GY):
            dx[i, j], dy[i, j] = order0_centre(tm0, se0, sca, x, y)
    return int(sca), dx, dy


class Order0Map:
    """Order-0 placement per SCA on a grid (interpolated; base trace model) plus each frame's rigid delta (its trace
    offsets): :meth:`forward` direct -> order-0 centre, :meth:`inverse` order-0 centre -> the direct position."""

    def __init__(self, grids: dict, deltas: dict | None = None, scas: dict | None = None):
        from scipy.interpolate import RegularGridInterpolator

        self.grids = grids
        self.deltas = dict(deltas or {})
        self.scas = dict(scas or {})            # frame name -> SCA
        self._f = {s: (RegularGridInterpolator((GX, GY), np.nan_to_num(dx, nan=np.nanmedian(dx)), bounds_error=False, fill_value=None),
                       RegularGridInterpolator((GX, GY), np.nan_to_num(dy, nan=np.nanmedian(dy)), bounds_error=False, fill_value=None))
                   for s, (dx, dy) in grids.items()}

    def __getstate__(self):
        return {"grids": self.grids, "deltas": self.deltas, "scas": self.scas}

    def __setstate__(self, state):
        self.__init__(state["grids"], state["deltas"], state.get("scas"))

    def forward(self, sca: int, x0, y0, frame: str | None = None):
        fx, fy = self._f[int(sca)]
        q = np.c_[np.ravel(x0), np.ravel(y0)]
        d = self.deltas.get(frame, (0.0, 0.0))
        return np.ravel(x0) + fx(q) + d[0], np.ravel(y0) + fy(q) + d[1]

    def inverse(self, sca: int, xs, ys, frame: str | None = None, n_iter: int = 8):
        xs, ys = np.ravel(np.asarray(xs, float)), np.ravel(np.asarray(ys, float))
        x0, y0 = xs.copy(), ys + 1450.0                 # order 0 sits ~1450 px below the direct position
        for _ in range(n_iter):
            px, py = self.forward(sca, x0, y0, frame)
            x0, y0 = x0 + (xs - px), y0 + (ys - py)
        return x0, y0


def build_order0_map(trace_cfg: dict, source_lists, n_workers: int = 1) -> Order0Map:
    """:class:`Order0Map` for the SCAs of ``source_lists`` (per-frame source lists: meta ``sca``), with each frame's
    delta (frame-bound order-0 model minus the base one at ``REF_XY``)."""

    from astropy.table import Table

    from ..parallel import map_workers

    scas, refs = {}, {}
    for p in source_lists:
        scas[Path(p).name.replace("_sources.ecsv", "_prep.fits")] = s = int(Table.read(p, format="ascii.ecsv").meta["sca"])
        refs.setdefault(s, str(p))           # the reference frame of each SCA's grid
    grids = {s: (dx, dy) for s, dx, dy in map_workers(offset_grid, [(trace_cfg, s, refs[s]) for s in sorted(refs)], n_workers)}
    deltas = dict(map_workers(_frame_delta, [(trace_cfg, str(p), scas[Path(p).name.replace("_sources.ecsv", "_prep.fits")],
                                              refs[scas[Path(p).name.replace("_sources.ecsv", "_prep.fits")]])
                                             for p in source_lists], n_workers))
    return Order0Map(grids, deltas, scas)


def _frame_delta(task):
    trace_cfg, srclist, sca, ref = (*task, None)[:4]
    tm0, se0 = _models(trace_cfg)
    a = order0_centre(tm0.for_frame(srclist), se0, sca, *REF_XY)
    b = order0_centre(tm0.bind_pointing(ref) if ref is not None else tm0, se0, sca, *REF_XY)
    name = Path(srclist).name.replace("_sources.ecsv", "_prep.fits")
    return name, (a[0] - b[0], a[1] - b[1]) if np.all(np.isfinite(a + b)) else (0.0, 0.0)


# ------------------------------------------------------------------------------------------- footprint
def imaging_outlines(paths, npts: int = 17) -> list[np.ndarray]:
    """Sky outlines ((n, 2) RA, Dec) of imaging frames (their SCI WCS; detector edges sampled ``npts`` per side)."""

    from astropy.io import fits
    from astropy.wcs import WCS

    e = np.linspace(0, NPIX - 1, npts)
    xy = np.r_[np.c_[e, np.zeros_like(e)], np.c_[np.full_like(e, NPIX - 1), e], np.c_[e[::-1], np.full_like(e, NPIX - 1)],
               np.c_[np.zeros_like(e), e[::-1]]]
    out = []
    for p in paths:
        try:
            h = fits.getheader(p, "SCI")
        except (KeyError, OSError, IndexError):
            try:
                h = fits.getheader(p, 1)
            except (OSError, IndexError):
                continue
        w = WCS(h)
        if not w.has_celestial:
            continue
        r, d = w.pixel_to_world_values(xy[:, 0], xy[:, 1])
        out.append(np.c_[r, d])
    return out


def tangent(ra, dec, ra0: float, dec0: float):
    """Gnomonic (xi, eta) in arcsec about (ra0, dec0)."""

    ra, dec = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    a0, d0 = np.radians(ra0), np.radians(dec0)
    cosc = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(ra - a0)
    xi = np.cos(dec) * np.sin(ra - a0) / cosc
    eta = (np.cos(d0) * np.sin(dec) - np.sin(d0) * np.cos(dec) * np.cos(ra - a0)) / cosc
    return np.degrees(xi) * 3600.0, np.degrees(eta) * 3600.0


def covered(ra, dec, outlines, inset_arcsec: float = 1.0) -> np.ndarray:
    """Is each position inside the union of ``outlines``, at least ``inset_arcsec`` from its edge (the point and its
    four neighbours at +-inset all inside some outline)?"""

    from matplotlib.path import Path as MPath

    ra, dec = np.atleast_1d(np.asarray(ra, float)), np.atleast_1d(np.asarray(dec, float))
    out = np.zeros(ra.size, bool)
    ok = np.isfinite(ra) & np.isfinite(dec)
    if not ok.any() or not outlines:
        return out
    ra0, dec0 = float(np.median(ra[ok])), float(np.median(dec[ok]))
    x, y = tangent(ra, dec, ra0, dec0)
    d = float(inset_arcsec)
    probes = [(0, 0)] + ([(d, 0), (-d, 0), (0, d), (0, -d)] if d > 0 else [])
    inside = np.zeros((len(probes), ra.size), bool)
    for o in outlines:
        ox, oy = tangent(o[:, 0], o[:, 1], ra0, dec0)
        if not np.all(np.isfinite(ox)) or np.hypot(ox.mean(), oy.mean()) > 4 * 3600:
            continue
        poly = MPath(np.c_[ox, oy])
        for k, (px, py) in enumerate(probes):
            inside[k] |= poly.contains_points(np.c_[x + px, y + py])
    out[ok] = np.all(inside[:, ok], axis=0)
    return out


# ------------------------------------------------------------------------------------------- external sources
def external_sources(cat_ra, cat_dec, cat_mag, legacy=None, euclid=None, table=None, mag_limit: float = 22.0,
                     match_arcsec: float = 1.0) -> dict:
    """Bright sources NOT in the Roman catalogue (no catalogue source within ``match_arcsec``), magnitudes on the
    catalogue's ``mag_ab`` scale: ``{ra, dec, mag, src}`` (src 1 Legacy DR10 / Gaia, 2 Euclid, 3 a ready table).

    * Legacy DR10 (``brick_primary``, ``flux_z``, ``flux_w1``, ``gaia_phot_g_mean_mag``): mag_ab = z + a + b (z - W1)
      fitted on catalogue matches (17 < mag_ab < 22.5, 3-sigma clipped), and Gaia G + median offset for stars, the
      brighter of the two (saturated Roman stars have bad Kron magnitudes);
    * Euclid MER (``flux_y_templfit``, ``flux_h_templfit``, uJy): mag_ab = H + a + b (Y - H), same fit;
    * ``table``: ra/RA, dec/DEC, mag_ab, used as given.
    Returns also ``fit`` (coefficients, rms per survey)."""

    from astropy.io import fits
    from astropy.table import Table
    from scipy.spatial import cKDTree

    cat_ra, cat_dec, cat_mag = (np.asarray(v, float) for v in (cat_ra, cat_dec, cat_mag))
    ra0, dec0 = float(np.nanmedian(cat_ra)), float(np.nanmedian(cat_dec))
    cx, cy = tangent(cat_ra, cat_dec, ra0, dec0)
    ctree = cKDTree(np.c_[cx, cy])
    lo_x, hi_x, lo_y, hi_y = cx.min() - 900, cx.max() + 900, cy.min() - 900, cy.max() + 900
    out = {"ra": [], "dec": [], "mag": [], "src": [], "fit": {}}
    added = None

    def calibrate(m_in, col, name):
        x, y = tangent(ra, dec, ra0, dec0)
        d, j = ctree.query(np.c_[x, y])
        m = (d < 0.5) & np.isfinite(m_in) & np.isfinite(cat_mag[j]) & (cat_mag[j] > 17) & (cat_mag[j] < 22.5)
        colv = np.where(np.isfinite(col) & (col > -3) & (col < 4), col, np.nan)
        mc = m & np.isfinite(colv)
        if mc.sum() < 10:
            return np.full(m_in.shape, np.nan), d
        X = np.c_[np.ones(mc.sum()), colv[mc]]
        yv = cat_mag[j][mc] - m_in[mc]
        coef = np.linalg.lstsq(X, yv, rcond=None)[0]
        for _ in range(3):
            res = yv - X @ coef
            s = 1.4826 * np.median(np.abs(res - np.median(res)))
            keep = np.abs(res - np.median(res)) < 3 * max(s, 1e-3)
            coef = np.linalg.lstsq(X[keep], yv[keep], rcond=None)[0]
        res = yv - X @ coef
        out["fit"][name] = {"n": int(mc.sum()), "coef": [float(c) for c in coef],
                            "rms": float(1.4826 * np.median(np.abs(res - np.median(res))))}
        return m_in + coef[0] + coef[1] * np.where(np.isfinite(colv), colv, float(np.nanmedian(colv[mc]))), d

    if legacy:
        L = fits.getdata(legacy, 1)
        if "brick_primary" in L.columns.names:
            L = L[np.asarray(L["brick_primary"]).astype(bool)]
        ra, dec = np.asarray(L["ra"], float), np.asarray(L["dec"], float)
        with np.errstate(all="ignore"):
            fz, fw = np.asarray(L["flux_z"], float), np.asarray(L["flux_w1"], float)
            mz = np.where(fz > 0, 22.5 - 2.5 * np.log10(fz), np.nan)
            mw = np.where(fw > 0, 22.5 - 2.5 * np.log10(fw), np.nan)
        G = np.asarray(L["gaia_phot_g_mean_mag"], float) if "gaia_phot_g_mean_mag" in L.columns.names else np.full(ra.size, np.nan)
        G = np.where(G > 0, G, np.nan)
        mconv, d = calibrate(mz, mz - mw, "legacy")
        x, y = tangent(ra, dec, ra0, dec0)
        j = ctree.query(np.c_[x, y])[1]
        mg = (d < 0.5) & np.isfinite(G) & np.isfinite(cat_mag[j]) & (cat_mag[j] > 17) & (cat_mag[j] < 22.5)
        if mg.sum() > 10:
            goff = float(np.median(cat_mag[j][mg] - G[mg]))
            out["fit"]["gaia"] = {"n": int(mg.sum()), "offset": goff}
            mconv = np.where(np.isfinite(mconv), np.fmin(mconv, G + goff), G + goff)
        new = (d > match_arcsec) & (np.nan_to_num(mconv, nan=99.0) <= mag_limit)
        new &= (x > lo_x) & (x < hi_x) & (y > lo_y) & (y < hi_y)
        out["ra"].append(ra[new]), out["dec"].append(dec[new]), out["mag"].append(mconv[new]), out["src"].append(np.full(new.sum(), 1))
        added = np.c_[x[new], y[new]]
    if euclid:
        with fits.open(euclid, memmap=True) as h:
            dd = h[1].data
            ra, dec = np.asarray(dd["ra"], float), np.asarray(dd["dec"], float)
            x, y = tangent(ra, dec, ra0, dec0)
            box = (x > lo_x) & (x < hi_x) & (y > lo_y) & (y < hi_y)
            ra, dec = ra[box], dec[box]
            fy, fh = np.asarray(dd["flux_y_templfit"], float)[box], np.asarray(dd["flux_h_templfit"], float)[box]
        with np.errstate(all="ignore"):
            my = np.where(fy > 0, 23.9 - 2.5 * np.log10(fy), np.nan)
            mh = np.where(fh > 0, 23.9 - 2.5 * np.log10(fh), np.nan)
        mconv, d = calibrate(mh, my - mh, "euclid")
        new = (d > match_arcsec) & (np.nan_to_num(mconv, nan=99.0) <= mag_limit)
        if added is not None and len(added):
            x, y = tangent(ra, dec, ra0, dec0)
            new &= cKDTree(added).query(np.c_[x, y])[0] > match_arcsec
        out["ra"].append(ra[new]), out["dec"].append(dec[new]), out["mag"].append(mconv[new]), out["src"].append(np.full(new.sum(), 2))
    if table:
        t = Table.read(table)
        rc = next(c for c in ("ra", "RA") if c in t.colnames)
        dc = next(c for c in ("dec", "DEC", "Dec") if c in t.colnames)
        ra, dec, m = np.asarray(t[rc], float), np.asarray(t[dc], float), np.asarray(t["mag_ab"], float)
        x, y = tangent(ra, dec, ra0, dec0)
        new = (ctree.query(np.c_[x, y])[0] > match_arcsec) & (np.nan_to_num(m, nan=99.0) <= mag_limit)
        out["ra"].append(ra[new]), out["dec"].append(dec[new]), out["mag"].append(m[new]), out["src"].append(np.full(new.sum(), 3))
    for k in ("ra", "dec", "mag"):
        out[k] = np.concatenate(out[k]) if out[k] else np.zeros(0)
    out["src"] = np.concatenate(out["src"]).astype(int) if out["src"] else np.zeros(0, int)
    return out


# ------------------------------------------------------------------------------------------- per-candidate checks
def line_pixels(task):
    """Per candidate line of one 2-D product: ``[(i, frame, xs, ys), ...]`` for every exposure that covers it."""

    from .extract2d import frame_count, frame_header
    from .spec2d import exposure_trace, open_2d

    path, items = task                    # items: [(i, center_A)]
    out = []
    try:
        with open_2d(path) as h:
            for k in range(frame_count(h)):
                t = exposure_trace(h, k)
                if t is None:
                    break
                fh = frame_header(h, k)
                frame = fh.get("DATAPATH") if fh is not None else None
                if frame is None or t["xs"] is None:
                    continue
                w = np.asarray(t["wavelength"], float) * 1e4
                for i, c in items:
                    if w.min() <= c <= w.max():
                        j = int(np.argmin(np.abs(w - c)))
                        out.append((int(i), str(frame), float(t["xs"][j]), float(t["ys"][j])))
    except Exception:  # noqa: BLE001 - unreadable product: no exposures (nothing flagged)
        return []
    return out


def frame_hits(task):
    """One grism frame: for each line pixel ``(i, own_id, xs, ys)``, the hits of its zeroth-order indices and the
    culprit footprint test.  Returns ``[(i, hit_pipe, hit_ext, mag_ext, unchecked), ...]``."""

    from astropy.io import fits
    from astropy.table import Table
    from astropy.wcs import WCS
    from scipy.spatial import cKDTree

    from ..skyproj import project_to_frame

    (frame, prepared, srclist, rows, o0map, cat, ext, mags_pipe, cfg, outlines) = task
    sca = int(o0map.scas.get(frame, -1))
    rad = float(cfg["radius_pix"])
    lim = float(cfg["mag_limit"])
    # (1) the pipeline's index: source-list members brighter than the limit (as line_search.order0_index)
    sl = Table.read(srclist, format="ascii.ecsv")
    sid = np.asarray(sl["ID"], int)
    m_sl = np.array([mags_pipe.get(int(i), 99.0) for i in sid])
    okp = m_sl <= lim
    tree_p = None
    if okp.any() and sca >= 0:
        px, py = o0map.forward(sca, np.asarray(sl["x0"], float)[okp], np.asarray(sl["y0"], float)[okp], frame)
        tree_p, ids_p = cKDTree(np.c_[px, py]), sid[okp]
    # (2) the extended index: every catalogue source + external source brighter than the limit near this frame
    w = None
    try:
        w = WCS(fits.getheader(prepared, "SCI"))
    except Exception:  # noqa: BLE001
        pass
    tree_e = None
    if w is not None and sca >= 0:
        ra = np.r_[cat["ra"], ext["ra"]]
        dec = np.r_[cat["dec"], ext["dec"]]
        mag = np.r_[cat["mag"], ext["mag"]]
        ids = np.r_[cat["id"], -1 - np.arange(ext["ra"].size)]
        x0, y0 = project_to_frame(w, ra, dec)
        ok = np.isfinite(x0) & (x0 > -600) & (x0 < NPIX + 600) & (y0 > -400) & (y0 < NPIX + 1900)
        if ok.any():
            ex, ey = o0map.forward(sca, x0[ok], y0[ok], frame)
            tree_e, ids_e, mag_e = cKDTree(np.c_[ex, ey]), ids[ok], mag[ok]
    unc = np.zeros(len(rows), bool)
    if outlines is not None and w is not None and sca >= 0 and rows:
        # the culprit: the direct position whose order-0 image lands on the line pixel, outside the imaging?
        xs_all, ys_all = np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
        xc, yc = o0map.inverse(sca, xs_all, ys_all, frame)
        rc, dc = w.pixel_to_world_values(xc, yc)
        unc = ~covered(rc, dc, outlines, float(cfg["footprint_inset_arcsec"]))
    out = []
    for k, (i, own, xs, ys) in enumerate(rows):
        hp = bool(tree_p is not None and any(ids_p[m] != own for m in tree_p.query_ball_point([xs, ys], rad)))
        he, me = False, np.nan
        if tree_e is not None:
            hh = [m for m in tree_e.query_ball_point([xs, ys], rad) if ids_e[m] != own]
            if hh:
                he, me = True, float(np.min(mag_e[hh]))
        out.append((i, hp, he, me, bool(unc[k])))
    return out


def order0_columns(cand_t, extract2d_dir, prepared_dir, source_lists_dir, trace_cfg: dict, catalog, cfg: dict,
                   outlines=None, n_workers: int = 1) -> dict:
    """The zeroth-order columns of a line-candidates table (module doc): ``order0`` (the pipeline rule, reproduced),
    ``order0_n_exp``, ``order0_n_hit``, ``order0_ext``, ``order0_ext_mag``, ``order0_unchecked``, ``order0_nearby``
    and ``order0_n_unchecked``; ``meta`` the external-catalogue fit."""

    from ..parallel import map_workers

    c = {**DEFAULTS, **(cfg or {})}
    n = len(cand_t)
    out = {"order0": np.zeros(n, bool), "order0_n_exp": np.zeros(n, int), "order0_n_hit": np.zeros(n, int),
           "order0_ext": np.zeros(n, bool), "order0_ext_mag": np.full(n, np.nan), "order0_n_unchecked": np.zeros(n, int),
           "order0_unchecked": np.zeros(n, bool), "order0_nearby": np.zeros(n, bool), "meta": {}}
    if not n:
        return out
    lists = sorted(Path(source_lists_dir).glob("*_sources.ecsv"))
    o0map = build_order0_map(trace_cfg, lists, n_workers)
    ids = np.asarray(catalog["ID"], int)
    mag = np.asarray(catalog["mag_ab"], float) if "mag_ab" in catalog.colnames else np.full(len(catalog), np.nan)
    mags_pipe = {int(i): float(m) for i, m in zip(ids, mag)}
    bright = np.nan_to_num(mag, nan=99.0) <= float(c["mag_limit"])
    cat = {"ra": np.asarray(catalog["RA"], float)[bright], "dec": np.asarray(catalog["DEC"], float)[bright],
           "mag": mag[bright], "id": ids[bright]}
    ext = external_sources(catalog["RA"], catalog["DEC"], mag, c.get("legacy"), c.get("euclid"), c.get("table"),
                           float(c["mag_limit"]), float(c["match_arcsec"]))
    out["meta"] = {"external_fit": ext.pop("fit"), "n_external": int(ext["ra"].size)}
    # (a) line pixels per exposure, from the 2-D products
    by = {}
    for i, r in enumerate(cand_t):
        by.setdefault(str(r["file"]), []).append((i, float(r["center_A"])))
    tasks = [(str(Path(extract2d_dir) / f.replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")), items) for f, items in by.items()]
    pix = [p for part in map_workers(_line_pixels_chunk, [tasks[k:k + 200] for k in range(0, len(tasks), 200)], n_workers)
           for p in part]
    own = np.asarray(cand_t["ID"], int)
    per_frame: dict = {}
    for i, frame, xs, ys in pix:
        per_frame.setdefault(frame, []).append((i, int(own[i]), xs, ys))
    # (b) per frame: hits and footprint
    ftasks = [(frame, str(Path(prepared_dir) / frame), str(Path(source_lists_dir) / frame.replace("_prep.fits", "_sources.ecsv")),
               rows, o0map, cat, ext, mags_pipe, c, outlines if c.get("footprint") else None)
              for frame, rows in per_frame.items() if (Path(source_lists_dir) / frame.replace("_prep.fits", "_sources.ecsv")).exists()]
    for part in map_workers(frame_hits, ftasks, n_workers):
        for i, hp, he, me, unc in part:
            out["order0_n_exp"][i] += 1
            out["order0"][i] |= hp
            out["order0_n_hit"][i] += int(he)
            out["order0_n_unchecked"][i] += int(unc)
            if he and not (me >= out["order0_ext_mag"][i]):
                out["order0_ext_mag"][i] = me
    ne, nh = out["order0_n_exp"], out["order0_n_hit"]
    out["order0_ext"] = (nh > 0) & (nh >= float(c["min_exp_frac"]) * np.maximum(ne, 1))
    out["order0_unchecked"] = (ne > 0) & (out["order0_n_unchecked"] == ne) if c.get("footprint") and outlines else np.zeros(n, bool)
    out["order0_nearby"] = ((nh > 0) & ~out["order0_ext"]) | out["order0_unchecked"]
    return out


def _line_pixels_chunk(tasks):
    return [p for t in tasks for p in line_pixels(t)]

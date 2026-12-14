"""Kinematic stamps: native detector cutouts centred on each emission line.

A kinematic fit needs only the few dozen detector rows around a line, so for
each target (an ID with a redshift) and each exposure this step cuts a square
stamp (51 x 51 px by default) of the *prepared* rate image centred on the
pixel where the trace reaches the observed wavelength of every requested line.
The pixels are the detector's own (no resampling), in e-/s, with

* ``VAR``: the pipeline variance; ``DQ``: data-quality flags;
* ``CONTAM`` / ``CONTAMERR``: the neighbours' contamination model and its 1-sigma
  systematic error (the source's own trace removed, as in ``CONTAM2D``);
* ``CONT`` / ``CONTVAR``: the source's continuum (SAPPHIRES's gapped running
  median along the trace of the decontaminated image) and its approximate variance;
* ``PSF``: the roman_disperser (STPSF) PSF at the line position and wavelength,
  5x oversampled, odd-sized, not integrated over the pixel;
* geometry: the sky -> detector Jacobian, the trace Jacobian and their product
  (sky offset -> stamp pixel), the dispersion vector, and per stamp row the
  trace centre, wavelength and Jacobian (``TRACE``).

Per roll angle the exposures' stamps of one line are also shifted to a common
line centre and averaged (``QL_*``) for quick look; fits should use the native
stamps.  ``romanxyz/stamp_reader.py`` reads the product with numpy and astropy only.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from .. import __version__
from .contamination import add_local, load_thumbnails
from .extract2d import (_card_value, _copy_source_row_to_header, dispersion_angles, own_source_model, position_sigma_pix,
                        read_contam_spectra, roll_groups, sky_orientation, trace_continuum, trace_jacobian)
from .line_search import LINES

#: Vacuum rest wavelengths (A) of lines a stamp can be centred on.
STAMP_LINES = {**LINES, "[SIII]9071": 9071.1, "[SIII]9533": 9533.2, "HeI10833": 10833.3, "Pagamma": 10941.1,
            "Pabeta": 12821.6, "Paalpha": 18756.1}
PLANES = ("SCI", "VAR", "DQ", "CONTAM", "CONTAMERR", "CONT", "CONTVAR")
QL_PLANES = ("SCI", "VAR", "CONTAM", "CONT")
DQ_DO_NOT_USE = 1
_CACHE: dict = {}


def stamp_output_path(output_dir, target: str, source_id) -> Path:
    return Path(output_dir) / f"stamps_{target}_ID{source_id}.fits"


def stamp_targets(targets_path=None, line_candidates=None) -> dict[int, float]:
    """``{ID: z}`` from a target table (columns ``ID``, ``z``) or the line-search's best candidate per ID (rank 1),
    when clean."""

    from astropy.table import Table

    if targets_path:
        t = Table.read(targets_path)
        return {int(r["ID"]): float(r["z"]) for r in t if np.isfinite(float(r["z"]))}
    if line_candidates is None or not Path(line_candidates).exists():
        return {}
    t = Table.read(line_candidates, format="ascii.ecsv")
    if "rank" in t.colnames:                # top-n candidates per source: the best (rank 1), if clean
        from .line_search import best_per_source

        t = best_per_source(t)
    if "clean" in t.colnames:
        t = t[np.asarray(t["clean"], bool)]
    best: dict[int, tuple[float, float]] = {}
    for r in t:
        sid, score = int(r["ID"]), float(r["score"])
        if sid not in best or score > best[sid][0]:
            best[sid] = (score, float(r["z"]))
    return {k: v[1] for k, v in best.items()}


def cut(arr, xc: int, yc: int, half: int, fill=np.nan):
    """``arr[yc-half:yc+half+1, xc-half:xc+half+1]``, padded with ``fill`` off the array."""

    n = 2 * half + 1
    out = np.full((n, n), fill, dtype=np.result_type(arr.dtype, np.asarray(fill).dtype))
    y0, x0 = yc - half, xc - half
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + n, arr.shape[0]), min(x0 + n, arr.shape[1])
    if ye > ys and xe > xs:
        out[ys - y0:ye - y0, xs - x0:xe - x0] = arr[ys:ye, xs:xe]
    return out


def line_geometry(trace_model, sca: int, x0: float, y0: float, lam_um: float, jac) -> dict | None:
    """Where the trace of a source at ``(x0, y0)`` reaches ``lam_um``, and the local mappings there.

    Returns detector position ``(xline, yline)`` (0-based), the trace Jacobian
    ``T`` = d(trace x, y)/d(source x, y), the dispersion vector d(x, y)/d(lambda)
    (px per A) and ``M = T J^-1``, the stamp-pixel offset per sky offset
    (xi east, eta north; px per arcsec), with ``J`` = d(E, N)/d(x, y).
    """

    dxs, dys, wavs = trace_model.trace(sca, x0, y0)
    if dxs.size < 3 or not (wavs[0] < lam_um < wavs[-1]):
        return None
    xl = x0 + float(np.interp(lam_um, wavs, dxs))
    yl = y0 + float(np.interp(lam_um, wavs, dys))
    dydl = float(np.interp(lam_um, wavs, 1.0 / np.gradient(wavs, dys))) * 1e-4      # px per A
    dxdl = float(np.interp(lam_um, wavs, np.gradient(dxs, dys))) * dydl
    T = trace_jacobian(trace_model, sca, x0, y0, [lam_um])[0]
    J = np.array([[jac[0], jac[1]], [jac[2], jac[3]]], float)
    M = T @ np.linalg.inv(J) if np.all(np.isfinite(J)) else np.full((2, 2), np.nan)
    return {"xline": xl, "yline": yl, "T": T, "M": M, "dxdlam": dxdl, "dydlam": dydl,
            "trace": (dxs, dys, wavs)}


def native_continuum(img, var, r0: int, c0: int, xs_rows, rows, stamp_rows, stamp_cols, cfg: dict | None, step: float = 0.25,
                     line_row: float | None = None, mask_rows: int = 0):
    """Continuum (and its variance) of the stamp pixels, filtered along the trace.

    ``img``/``var`` is a detector box with corner ``(r0, c0)``; ``rows`` are
    the detector rows of a strip around the stamp and ``xs_rows`` the trace
    centre on each.  The strip is sampled along the trace at offsets ``step``
    px apart with a cubic spline (a linear interpolation there and back would
    blur the undersampled cross-dispersion profile by ~8 %), filtered with
    :func:`trace_continuum`, and interpolated back onto the stamp's native
    pixels.  Rows within ``mask_rows`` of ``line_row`` (the line, whose light a
    spatially extended source spreads over many rows) are masked before
    filtering, so the continuum there is interpolated from both sides instead of
    absorbing the line's wings: a straight line between the medians of the
    ``short_box // 2`` rows on either side (:func:`_bridge`), with that
    interpolation's variance.  Elsewhere the variance is the running median of
    the sampled variance times pi / (2 short_box), that of a median of
    ``short_box`` samples (correlated along the trace).
    """

    from scipy import ndimage

    cfg = cfg or {}
    half = (len(stamp_cols) - 1) // 2 + 2
    offs = np.arange(-half, half + step / 2, step)
    bad = ~np.isfinite(img)
    filled = img.copy()
    cols = np.arange(img.shape[1])
    for k in np.where(bad.any(axis=1))[0]:     # splines spread NaNs: fill them along the row, flag them below
        good = ~bad[k]
        filled[k] = np.interp(cols, cols[good], img[k, good]) if good.any() else 0.0
    rr = np.broadcast_to((rows - r0)[:, None], (rows.size, offs.size)).astype(float)
    xx = xs_rows[:, None] + offs[None, :] - c0
    rect = ndimage.map_coordinates(filled, [rr, xx], order=3, mode="nearest")
    flag = ndimage.map_coordinates(bad.astype(float), [rr, xx], order=1, mode="nearest") > 0
    rect[flag | (xx < 0) | (xx > img.shape[1] - 1)] = np.nan
    vfill = np.where(np.isfinite(var), var, np.nanmedian(var) if np.isfinite(var).any() else 0.0)
    rvar = ndimage.map_coordinates(vfill, [rr, xx], order=1, mode="nearest")
    short = int(cfg.get("short_box", 51))
    gap = None
    if line_row is not None and mask_rows > 0:
        gap = np.abs(rows - float(line_row)) <= mask_rows
        gap_val, gap_var = _bridge(rect, rvar, gap, short // 2)
        rect[gap] = gap_val
    cont = trace_continuum(rect, cfg)
    cvar = ndimage.median_filter(rvar, size=(short, 1), mode="reflect") * np.pi / (2.0 * short)
    if gap is not None:
        cont[gap], cvar[gap] = gap_val, gap_var
    sel = np.searchsorted(rows, stamp_rows)
    out, outv = np.full((stamp_rows.size, stamp_cols.size), np.nan), np.full((stamp_rows.size, stamp_cols.size), np.nan)
    for j, (k, r) in enumerate(zip(sel, stamp_rows)):
        if k < rows.size and rows[k] == r:
            off = stamp_cols - xs_rows[k]
            out[j] = np.interp(off, offs, cont[k], left=np.nan, right=np.nan)
            outv[j] = np.interp(off, offs, cvar[k], left=np.nan, right=np.nan)
    return out, outv


def _bridge(rect, rvar, gap, n_side: int):
    """Fill the rows ``gap`` of ``rect`` (rows x along-trace samples) with a straight line between the medians of
    the ``n_side`` finite rows on either side; returns the values and their variance (pi/2 var/n per median)."""

    rows = np.arange(rect.shape[0])
    idx = np.where(gap)[0]
    lo, hi = idx.min(), idx.max()
    left, right = rows[max(lo - n_side, 0):lo], rows[hi + 1:hi + 1 + n_side]
    vals = np.full((idx.size, rect.shape[1]), np.nan)
    vars_ = np.full_like(vals, np.nan)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sides = []
        for side in (left, right):
            if side.size:
                n = np.isfinite(rect[side]).sum(axis=0)
                sides.append((side.mean(), np.nanmedian(rect[side], axis=0),
                              np.pi / 2 * np.nanmedian(rvar[side], axis=0) / np.maximum(n, 1), n > 0))
        if len(sides) == 2 and sides[1][0] > sides[0][0]:
            (ya, ma, va, oka), (yb, mb, vb, okb) = sides
            w = ((idx - ya) / (yb - ya))[:, None]
            both = oka & okb
            vals = np.where(both, (1 - w) * ma + w * mb, np.where(oka, ma, mb))
            vars_ = np.where(both, (1 - w) ** 2 * va + w ** 2 * vb, np.where(oka, va, vb))
        elif sides:
            vals[:], vars_[:] = sides[0][1], sides[0][2]
    return vals, vars_


def resample_psf(psf, os_in: int, os_out: int = 5, size_pix: int = 21):
    """Resample an oversampled PSF (centre at the array centre) to ``os_out`` x ``size_pix`` samples (odd), unit sum."""

    from scipy.ndimage import map_coordinates

    n = int(os_out) * int(size_pix)
    u = (np.arange(n) - (n - 1) / 2.0) / os_out
    idx = u * os_in + (psf.shape[0] - 1) / 2.0
    jdx = u * os_in + (psf.shape[1] - 1) / 2.0
    out = map_coordinates(np.asarray(psf, float), np.meshgrid(idx, jdx, indexing="ij"), order=3, mode="constant")
    out = np.clip(out, 0.0, None)
    return (out / out.sum()).astype(np.float32) if out.sum() > 0 else out.astype(np.float32)


def line_psf(sca: int, x: float, y: float, lam_um: float, os_out: int = 5, size_pix: int = 21):
    """roman_disperser's order-1 grism PSF at detector ``(x, y)`` (0-based) and ``lam_um``.

    ``None`` if the PSF cache was not fetched (``pixi run fetch-simdata``).
    """

    key = ("psf", int(sca))
    if key not in _CACHE:
        _CACHE[key] = None
        try:
            from roman_disperser import paths, psf_model

            name = psf_model.get_cache_filename(f"WFI{int(sca):02d}", "1", np.arange(0.9, 2.01, 0.02),
                                                {"x": np.linspace(1, 4088, 4), "y": np.linspace(1, 4088, 4)}, 5.0, 4)
            path = Path(paths.psf_cache_dir()) / name
            if path.exists():
                _CACHE[key] = psf_model.load_psf_payload(path, verbose=False)
        except Exception:  # noqa: BLE001 - PSFs are optional (pixi run fetch-simdata)
            _CACHE[key] = None
    payload = _CACHE[key]
    if payload is None:
        return None
    from roman_disperser import psf_model

    psf = np.asarray(psf_model.interpolate_psf(payload, x + 1.0, y + 1.0, lam_um), float)
    return resample_psf(psf, int(payload["oversample"]), os_out, size_pix)


def sens_at(sens, sca, wl, x0, y):
    """S(lambda) with the position term where the sensitivity has one (grism/sensitivity.py)."""

    if getattr(sens, "position_term", None):
        return sens(sca, wl, x=x0, y=y)
    return sens(sca, wl)


def _models(trace_cfg, sens_cfg):
    key = ("models", repr(sorted(trace_cfg.items())), repr(sorted(sens_cfg.items())))
    if key not in _CACHE:
        from .sensitivity import Sensitivity
        from .trace import build_trace_model

        _CACHE[key] = (build_trace_model(trace_cfg), Sensitivity(sens_cfg))
    return _CACHE[key]


def _frame_box(path: str, r0: int, r1: int, c0: int, c1: int) -> dict:
    """Detector box ``[r0:r1, c0:c1]`` (clipped, NaN/DQ-padded) of a prepared frame and its contamination model."""

    from astropy.io import fits

    out = {}
    with fits.open(path) as h:  # .section reads only the rows needed
        ny, nx = h["SCI"].shape
        header = h["SCI"].header.copy()
        for k in ("SCI", "ERR", "DQ"):
            out[k.lower()] = _box(h[k], r0, r1, c0, c1, fill=(DQ_DO_NOT_USE if k == "DQ" else np.nan))
    cpath = Path(path).with_name(Path(path).name.replace("_prep.fits", "_contam.fits"))
    out["contam"] = out["contam_err"] = None
    if cpath.exists():
        with fits.open(cpath) as h:
            out["contam"] = _box(h[0], r0, r1, c0, c1, fill=0.0)
            if "ERR" in h:
                out["contam_err"] = _box(h["ERR"], r0, r1, c0, c1, fill=0.0)
    out["header"], out["shape"] = header, (ny, nx)
    return out


def _box(hdu, r0, r1, c0, c1, fill):
    out = np.full((r1 - r0, c1 - c0), fill, dtype=np.float64)
    ys, ye = max(r0, 0), min(r1, hdu.shape[0])
    xs, xe = max(c0, 0), min(c1, hdu.shape[1])
    if ye > ys and xe > xs:
        out[ys - r0:ye - r0, xs - c0:xe - c0] = hdu.section[ys:ye, xs:xe]
    return out


def make_stamps(source_id: str, z: float, source_row: dict, frames: list[dict], cfg: dict) -> dict:
    """All stamps of one target: ``{"stamps": [...], "psf": bool}`` (see :func:`write_stamp_product`)."""

    from astropy.io import fits

    trace_model, sens = _models(cfg["trace_cfg"], cfg["sens_cfg"])
    key = ("thumbs", cfg.get("thumbnails"))
    if key not in _CACHE:
        _CACHE[key] = load_thumbnails(cfg.get("thumbnails"))
    thumbs = _CACHE[key]
    half = (int(cfg.get("size_pix", 51)) - 1) // 2
    cont_cfg = dict(cfg.get("continuum", {}))
    strip = half + int(cont_cfg.get("long_box", 150)) // 2 + 2
    zp = float(cfg.get("zeropoint_ab", 26.435))
    sigma_pos = position_sigma_pix(source_row, float(cfg.get("astrometry_sigma_pix", 0.0)))
    lines = [ln for ln in cfg.get("lines", ["Halpha"]) if ln in STAMP_LINES]
    fheaders = [fits.getheader(f["grism_file"], "SCI") for f in frames]
    orients = [sky_orientation(h, float(f["x0"]), float(f["y0"])) for h, f in zip(fheaders, frames)]
    # rolls as in extract2d: grouped by the sky dispersion direction at the source
    angles = dispersion_angles([{"pa_disp": o["pa_disp"], "roll": float(f.get("roll", np.nan))} for o, f in zip(orients, frames)])
    roll_index = {}
    for r, group in enumerate(roll_groups(angles, float(cfg.get("roll_tol_deg", 2.0)))):
        roll_index.update({k: r for k in group})
    stamps = []
    for i, frame in enumerate(frames):
        sca, x0, y0 = int(frame["sca"]), float(frame["x0"]), float(frame["y0"])
        fheader, orient = fheaders[i], orients[i]
        own_data = {"header": fheader, "spectra": read_contam_spectra(
            Path(frame["grism_file"]).with_name(Path(frame["grism_file"]).name.replace("_prep.fits", "_contam_spectra.ecsv")))}
        from .sensitivity import bind_frame

        fsens = bind_frame(sens, frame["grism_file"])        # the exposure's epoch set (sensitivity.epochs)
        own_model, own_eps2 = own_source_model(source_id, source_row, frame, own_data, trace_model=trace_model, sens=fsens,
                                               thumbs=thumbs, zeropoint=zp, sed_uncertainty=float(cfg.get("sed_uncertainty", 0.2)))
        for line in lines:
            lam = STAMP_LINES[line] * (1.0 + z) * 1e-4
            geo = line_geometry(trace_model.for_frame(frame["grism_file"]), sca, x0, y0, lam, orient["jacobian"])
            if geo is None:
                continue
            xc, yc = int(np.rint(geo["xline"])), int(np.rint(geo["yline"]))
            dxs, dys, wavs = geo["trace"]
            rows_all = np.rint(y0 + dys).astype(int)
            xs_all = x0 + dxs
            srows = np.arange(yc - strip, yc + strip + 1)
            xs_strip = np.interp(srows, rows_all, xs_all)
            c0 = int(np.floor(min(xs_strip.min(), xc) - half - 6))
            c1 = int(np.ceil(max(xs_strip.max(), xc) + half + 7))
            box = _frame_box(frame["grism_file"], srows[0], srows[-1] + 1, c0, c1)
            r0 = int(srows[0])
            var = np.where(np.isfinite(box["err"]) & (box["err"] > 0), box["err"] ** 2, np.nan)
            dq = box["dq"].astype(np.int64) | np.where(np.isfinite(var) & np.isfinite(box["sci"]), 0, DQ_DO_NOT_USE)
            # neighbours only: remove the source's own order-1 model (built as in the contamination step)
            own = np.zeros_like(box["sci"])
            if own_model is not None:
                add_local(own, own_model[0] - r0, own_model[1] - c0, own_model[2])
            contam = np.zeros_like(own) if box["contam"] is None else np.clip(box["contam"] - own, 0.0, None)
            cerr = np.zeros_like(own) if box["contam_err"] is None else \
                np.sqrt(np.clip(box["contam_err"] ** 2 - own_eps2 * own ** 2, 0.0, None))
            clean = np.where(dq & DQ_DO_NOT_USE, np.nan, box["sci"] - contam)
            scols = np.arange(xc - half, xc + half + 1)
            st_rows = np.arange(yc - half, yc + half + 1)
            cont, cvar = native_continuum(clean, var, r0, c0, xs_strip, srows, st_rows, scols, cont_cfg,
                                          line_row=geo["yline"], mask_rows=int(cfg.get("continuum_mask_rows", 20)))
            sl = np.s_[yc - half - r0:yc + half + 1 - r0, xc - half - c0:xc + half + 1 - c0]
            planes = {"SCI": box["sci"][sl], "VAR": var[sl], "DQ": dq[sl], "CONTAM": contam[sl], "CONTAMERR": cerr[sl],
                      "CONT": cont, "CONTVAR": cvar}
            valid = float(np.mean((planes["DQ"] & DQ_DO_NOT_USE) == 0))
            if valid < float(cfg.get("min_valid_frac", 0.5)):
                continue
            # per stamp row: trace centre, wavelength, Jacobian, wavelength errors, sensitivity
            on = (st_rows >= rows_all[0]) & (st_rows <= rows_all[-1])
            wl = np.interp(st_rows, rows_all, wavs)
            jac_rows = trace_jacobian(trace_model, sca, x0, y0, wl)
            dldy = np.abs(np.gradient(wl)) * 1e4
            trace_tab = {"row": np.arange(st_rows.size), "y": st_rows, "on_trace": on, "wavelength": wl,
                         "x": np.interp(st_rows, rows_all, xs_all) - (xc - half), "dlam": dldy,
                         "t_xx": jac_rows[:, 0, 0], "t_xy": jac_rows[:, 0, 1], "t_yx": jac_rows[:, 1, 0], "t_yy": jac_rows[:, 1, 1],
                         "wave_err_sys": dldy * 1e-4 * trace_model.sigma_dy(sca), "wave_err_pos": dldy * 1e-4 * sigma_pos,
                         "sens": np.asarray(sens_at(fsens, sca, wl, x0, y0 + np.interp(wl, np.sort(wavs), dys[np.argsort(wavs)])), float)}
            psf = None
            if cfg.get("psf", True):
                psf = line_psf(sca, geo["xline"], geo["yline"], lam, int(cfg.get("psf_oversample", 5)), int(cfg.get("psf_size_pix", 21)))
            meta = {"line": line, "lam_rest_A": STAMP_LINES[line], "lam_obs_um": lam, "exposure": i, "roll": float(frame.get("roll", np.nan)),
                    "roll_index": roll_index.get(i, -1),
                    "sca": sca, "file": Path(frame["grism_file"]).name, "x0": x0, "y0": y0,
                    "xline": geo["xline"], "yline": geo["yline"], "x_orig": xc - half, "y_orig": yc - half,
                    "pa_disp": orient["pa_disp"], **{f"jac{a}{b}": orient["jacobian"][2 * (a - 1) + (b - 1)] for a in (1, 2) for b in (1, 2)},
                    **{f"t{a + 1}{b + 1}": geo["T"][a, b] for a in range(2) for b in range(2)},
                    **{f"m{a + 1}{b + 1}": geo["M"][a, b] for a in range(2) for b in range(2)},
                    "dxdlam": geo["dxdlam"], "dydlam": geo["dydlam"], "sens": float(np.asarray(sens_at(fsens, sca, np.array([lam]), x0, np.array([geo["yline"]])), float)[0]),
                    "valid_frac": valid}
            stamps.append({"meta": meta, "planes": planes, "trace": trace_tab, "psf": psf})
    return {"stamps": stamps}


def quicklook(stamps: list[dict], tol_deg: float = 2.0) -> list[dict]:
    """Per (line, roll): stamps shifted to put the line centre on the central pixel, inverse-variance averaged.

    Rolls are the stamps' ``roll_index`` (:func:`make_stamps`: grouped by the dispersion direction at the source);
    stamps without one are grouped by their ``pa_disp`` within ``tol_deg``."""

    from scipy.ndimage import shift

    out = []
    for line in sorted({s["meta"]["line"] for s in stamps}):
        sel = [s for s in stamps if s["meta"]["line"] == line]
        rolls = [s["meta"]["roll"] for s in sel]
        if all(int(s["meta"].get("roll_index", -1)) >= 0 for s in sel):
            by_roll: dict = {}
            for k, s in enumerate(sel):
                by_roll.setdefault(int(s["meta"]["roll_index"]), []).append(k)
            grouped = sorted(by_roll.items())
        else:
            grouped = enumerate(roll_groups(dispersion_angles([s["meta"] for s in sel]), tol_deg))
        for r_index, group in grouped:
            acc = {k: 0.0 for k in QL_PLANES}
            wsum = 0.0
            for k in group:
                s = sel[k]
                n = s["planes"]["SCI"].shape[0]
                c = (n - 1) / 2.0
                d = (c - (s["meta"]["yline"] - s["meta"]["y_orig"]), c - (s["meta"]["xline"] - s["meta"]["x_orig"]))
                bad = (s["planes"]["DQ"] & DQ_DO_NOT_USE) != 0
                w = np.where(bad, 0.0, 1.0 / np.where(bad, 1.0, s["planes"]["VAR"]))
                ws = shift(w, d, order=1, mode="constant", cval=0.0)
                for name in QL_PLANES:
                    v = np.where(bad, 0.0, np.nan_to_num(s["planes"][name]))
                    if name == "VAR":
                        acc[name] = acc[name] + shift(w, d, order=1, mode="constant") ** 2 * shift(v, d, order=1, mode="constant")
                    else:
                        acc[name] = acc[name] + ws * shift(v, d, order=1, mode="constant")
                wsum = wsum + ws
            with np.errstate(invalid="ignore", divide="ignore"):
                planes = {name: np.where(wsum > 0, acc[name] / (wsum ** 2 if name == "VAR" else wsum), np.nan) for name in QL_PLANES}
            out.append({"line": line, "roll": float(np.mean([rolls[k] for k in group])), "roll_index": r_index,
                        "n_exp": len(group), "exposures": ",".join(str(sel[k]["meta"]["exposure"]) for k in group), "planes": planes})
    return out


def write_stamp_product(path, source_id, z, source_row: dict, stamps: list[dict], config: dict | None = None):
    """Write ``stamps_<group>_ID<id>.fits`` (layout in docs/implementation.md, section 4)."""

    from astropy.io import fits
    from astropy.table import Table

    from ..restricted import stamp_header

    config = config or {}
    prim = fits.PrimaryHDU()
    h = prim.header
    h["PIPELINE"] = ("RomanXYZ", "pipeline that made this file")
    h["PIPEVER"] = (__version__, "pipeline version")
    h["PRODUCT"] = ("LINE_STAMPS", "kinematic line stamps")
    h["RA0"], h["DEC0"] = _card_value(source_row.get("RA", np.nan)), _card_value(source_row.get("DEC", np.nan))
    h["Z"] = (_card_value(z), "redshift used to place the lines")
    h["Z_SRC"] = (str(config.get("z_source", "")), "where Z comes from")
    h["N_STAMP"] = (len(stamps), "number of native stamps")
    h["LINES"] = ",".join(sorted({s["meta"]["line"] for s in stamps}))
    h["BUNIT"] = "electron/s"
    h["STAMPSZ"] = (int(stamps[0]["planes"]["SCI"].shape[0]) if stamps else 0, "stamp side [native px]")
    h["PIXSCALE"] = (0.11, "native pixel scale [arcsec]")
    h["COMMENT"] = "Stamp k pixel [j, i] is detector pixel (x, y) = (X_ORIG + i, Y_ORIG + j), 0-based (STAMPS table)."
    h["COMMENT"] = "M = T J^-1 maps a sky offset (xi east, eta north) [arcsec] to a stamp-pixel offset [px]."
    stamp_header(h, config)
    _copy_source_row_to_header(h, source_row, source_id)
    hdus = [prim]
    if stamps:
        for name in PLANES:
            cube = np.array([s["planes"][name] for s in stamps])
            hdu = fits.ImageHDU(cube.astype(np.int32 if name == "DQ" else np.float32), name=name)
            hdu.header["BUNIT"] = {"SCI": "electron/s", "VAR": "(electron/s)**2", "DQ": "", "CONTAM": "electron/s",
                                   "CONTAMERR": "electron/s", "CONT": "electron/s", "CONTVAR": "(electron/s)**2"}[name]
            hdus.append(hdu)
        psfs = [s["psf"] for s in stamps]
        if all(p is not None for p in psfs):
            hdu = fits.ImageHDU(np.array(psfs, np.float32), name="PSF")
            hdu.header["OVERSAMP"] = (int(config.get("psf_oversample", 5)), "samples per native pixel")
            hdu.header["COMMENT"] = "roman_disperser/STPSF OVERDIST PSF at the line; unit sum; centre = central sample;"
            hdu.header["COMMENT"] = "not integrated over the detector pixel (convolve with the pixel, then bin)."
            hdus.append(hdu)
        meta = Table(rows=[s["meta"] for s in stamps])
        meta.add_column(np.arange(len(stamps)), name="stamp", index=0)
        hdus.append(fits.BinTableHDU(meta, name="STAMPS"))
        rows = []
        for k, s in enumerate(stamps):
            t = Table(s["trace"])
            t.add_column(np.full(len(t), k), name="stamp", index=0)
            rows.append(t)
        from astropy.table import vstack

        hdus.append(fits.BinTableHDU(vstack(rows), name="TRACE"))
        ql = quicklook(stamps, float(config.get("roll_tol_deg", 2.0)))
        if ql and config.get("quicklook", True):
            for name in QL_PLANES:
                hdus.append(fits.ImageHDU(np.array([q["planes"][name] for q in ql], np.float32), name=f"QL_{name}"))
            hdus.append(fits.BinTableHDU(Table(rows=[{k: v for k, v in q.items() if k != "planes"} for q in ql]), name="QL_INDEX"))
    hdul = fits.HDUList(hdus)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hdul.writeto(path, overwrite=True)
    return path


def _worker(task: dict) -> list[dict]:
    out = []
    for sid, z in task["targets"]:
        path = stamp_output_path(task["output_dir"], task["target"], sid)
        if path.exists() and not task["overwrite"]:
            out.append({"source_id": sid, "output_file": str(path), "status": "skipped_existing", "notes": ""})
            continue
        try:
            res = make_stamps(sid, z, task["rows"][sid], task["frames"][sid], task["cfg"])
            if not res["stamps"]:
                out.append({"source_id": sid, "output_file": str(path), "status": "skipped_no_line_on_detector", "notes": f"z={z:.4f}"})
                continue
            write_stamp_product(path, sid, z, task["rows"][sid], res["stamps"], task["cfg"])
            out.append({"source_id": sid, "output_file": str(path), "status": "completed", "notes": f"{len(res['stamps'])} stamps"})
        except Exception as exc:  # noqa: BLE001 - recorded per source
            from ..status import error_note

            out.append({"source_id": sid, "output_file": str(path), "status": "error", "notes": error_note(exc)})
    return out


def make_stamp_products(targets: dict[int, float], frames: dict[str, list[dict]], catalog, output_dir, cfg: dict,
                     target: str = "group", overwrite: bool = False, n_workers: int = 1) -> list[dict]:
    """Kinematic stamps for every target ``{ID: z}`` seen on at least one frame (``frames`` from ``source_frame_map``)."""

    from ..parallel import map_workers

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = {str(int(r["ID"])): {n: (r[n].item() if hasattr(r[n], "item") else r[n]) for n in catalog.colnames} for r in catalog}
    todo = [(str(sid), float(z)) for sid, z in sorted(targets.items()) if str(sid) in frames and str(sid) in rows]
    results = [{"source_id": str(sid), "output_file": "", "status": "skipped_not_extracted", "notes": ""}
               for sid in sorted(targets) if str(sid) not in frames or str(sid) not in rows]
    chunk = max(1, int(np.ceil(len(todo) / max(4 * n_workers, 1))))
    tasks = [{"targets": todo[i:i + chunk], "frames": {s: frames[s] for s, _ in todo[i:i + chunk]},
              "rows": {s: rows[s] for s, _ in todo[i:i + chunk]}, "cfg": cfg, "output_dir": str(output_dir), "target": target,
              "overwrite": overwrite} for i in range(0, len(todo), chunk)]
    for res in map_workers(_worker, tasks, n_workers):
        results.extend(res)
    return results


def embed_stamps(spec2d_path, stamp_path) -> int:
    """Copy a stamp product into the source's combined 2-D product, every extension prefixed ``STAMP_`` (SCI ->
    ``STAMP_SCI``, STAMPS -> ``STAMP_INDEX``, ...; the stamp primary header's Z, LINES, ... on ``STAMP_INDEX``).
    Replaces earlier ``STAMP_*`` extensions; returns the number copied."""

    from astropy.io import fits

    spec2d_path, stamp_path = Path(spec2d_path), Path(stamp_path)
    if not (spec2d_path.exists() and stamp_path.exists()):
        return 0
    with fits.open(stamp_path, memmap=False) as st:
        prim = st[0].header
        new = []
        for h in st[1:]:
            c = h.copy()
            c.header["EXTNAME"] = "STAMP_INDEX" if h.name == "STAMPS" else f"STAMP_{h.name}"
            if h.name == "STAMPS":
                for key in ("Z", "Z_SRC", "LINES", "N_STAMP", "STAMPSZ", "PIXSCALE"):
                    if key in prim:
                        c.header[key] = (prim[key], prim.comments[key])
                for line in prim.get("COMMENT", []):
                    c.header["COMMENT"] = str(line)
            new.append(c)
    import shutil

    tmp = spec2d_path.with_name(spec2d_path.name + ".tmp")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fits.open(spec2d_path, memmap=False) as h:
            keep = [x.copy() for x in h if not x.name.startswith("STAMP_")]
        fits.HDUList(keep + new).writeto(tmp, overwrite=True)
    shutil.copyfile(tmp, spec2d_path)          # rewrite in place: same inode, so hard links (product folders) follow
    tmp.unlink()
    return len(new)

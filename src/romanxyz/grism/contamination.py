"""Contamination model (orders 0, 1 and 2) from the direct-image catalog.

Roman traces are ~850 px long and tilted by up to a few degrees, so in a deep
field a faint source's aperture is crossed by the spectra of neighbours offset
along the trace.  SAPPHIRES leans on median filtering and multiple
orientations; with a single roll that is not enough, so -- as aXe and grizli do
-- every catalogued source is dispersed at its direct-image magnitude: with its
own direct-image cutout as the spatial profile when one is available (grizli),
otherwise a Gaussian set by its shape, and with a flat f_nu spectrum that is
refined for bright sources by fitting a smooth multiplier to the frame
(grizli's ``refine_list``).  Besides order 1, the compact order-0 image (~40 rows, ~1700 px from
the source along -y, as bright per row as a good part of the order-1 peak)
and the faint order 2 are added when the trace backend provides them; an
order-0 knot crossing another spectrum otherwise looks like an emission line.
With the per-source inputs of :mod:`contam_sources` (next round), every source carries its total flux, its photo-z
template / multi-band spectrum and, if bright, its PSF wings and light beyond the segment; the refinement then acts
on top of that spectrum.  The model is stored per grism frame (``*_contam.fits``) and cut out alongside
each spectrum (``CONTAM2D``) after removing the source's own order-1 trace.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

C_ANGSTROM = 2.99792458e18


def flat_fnu_flambda(mag_ab: np.ndarray, wave_um: np.ndarray) -> np.ndarray:
    """f_lambda (erg/s/cm^2/A) of a flat-f_nu source of AB magnitude ``mag_ab``."""

    fnu = 10.0 ** (-0.4 * (np.asarray(mag_ab, float) + 48.6))
    return fnu * C_ANGSTROM / (np.asarray(wave_um, float) * 1e4) ** 2


def cross_sigma(a, b, theta, floor: float = 0.65) -> np.ndarray:
    """Cross-dispersion (x) Gaussian sigma from SEP ellipse parameters (pixels)."""

    a, b, theta = (np.nan_to_num(np.asarray(v, float), nan=0.0) for v in (a, b, theta))
    sig = np.sqrt((a * np.cos(theta)) ** 2 + (b * np.sin(theta)) ** 2)
    return np.sqrt(sig**2 + floor**2)


def cross_sigma_frame(a, b, theta_sky_deg, jac, pixscale_cat: float, floor: float = 0.65) -> np.ndarray:
    """Cross-dispersion (frame x) Gaussian sigma (frame pixels) of an ellipse given on the sky.

    ``a``, ``b``: semi-axes in catalogue pixels of ``pixscale_cat`` arcsec; ``theta_sky_deg``: position angle of the
    major axis east of north (the deep catalogue's ``theta_sky``); ``jac``: (..., 4) frame Jacobians (dE/dx, dE/dy,
    dN/dx, dN/dy) in arcsec/px (:func:`extract2d.local_jacobians`).  The sky covariance is mapped into the frame,
    ``C_pix = J^-1 C_sky J^-T``; sigma = sqrt(C_pix[x, x]), with ``floor`` in quadrature as :func:`cross_sigma`.  A
    catalogue ``theta`` measured on another grid (the mosaic) says nothing about the frame's x axis."""

    shape = np.shape(a)
    a, b, th = (np.atleast_1d(np.nan_to_num(np.asarray(v, float), nan=0.0)) for v in (a, b, theta_sky_deg))
    J = np.asarray(jac, float).reshape(-1, 2, 2)
    pa = np.deg2rad(th)
    u = np.stack([np.sin(pa), np.cos(pa)], axis=-1)         # major axis (E, N)
    v = np.stack([np.cos(pa), -np.sin(pa)], axis=-1)        # minor axis
    sa2, sb2 = (a * pixscale_cat) ** 2, (b * pixscale_cat) ** 2
    C = sa2[:, None, None] * u[:, :, None] * u[:, None, :] + sb2[:, None, None] * v[:, :, None] * v[:, None, :]
    det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    ok = np.isfinite(det) & (np.abs(det) > 0)
    Ji = np.zeros_like(J)
    Ji[ok] = np.linalg.inv(J[ok])
    Cp = Ji @ C @ np.swapaxes(Ji, -1, -2)
    sig2 = np.where(ok, Cp[:, 0, 0], 0.0)
    return np.sqrt(np.clip(sig2, 0.0, None) + floor ** 2).reshape(shape)


def source_trace_counts(trace_model, sensitivity, sca, x0, y0, mag):
    """``(rows, x_centres, counts_per_row)`` for one source's order-1 trace (e-/s)."""

    dxs, dys, wavs = trace_model.trace(sca, x0, y0)
    if dxs.size < 2:
        return None
    dlam = np.abs(np.gradient(wavs)) * 1e4
    counts = flat_fnu_flambda(mag, wavs) * _sens(sensitivity, sca, wavs, x0, y0 + dys) * dlam
    return np.rint(y0 + dys).astype(int), x0 + dxs, counts


def _sens(sensitivity, sca, wavs, x0, ys):
    """S(lambda) along a trace, with the position term (x: the source column, y: the trace rows) where the
    sensitivity has one (grism/sensitivity.py)."""

    if getattr(sensitivity, "position_term", None):
        return sensitivity(sca, wavs, x=x0, y=ys)
    return sensitivity(sca, wavs)


def deposit(model, rows, xc, counts, sigma, half: int = 4, square: bool = False):
    """Add a Gaussian-profile trace into ``model`` (in place); ``square`` adds its squared pixel values instead."""

    ny, nx = model.shape
    ok = (rows >= 0) & (rows < ny)
    rows, xc, counts = rows[ok], xc[ok], counts[ok]
    if rows.size == 0:
        return
    offs = np.arange(-half, half + 1)
    cols = np.rint(xc).astype(int)[:, None] + offs[None, :]
    prof = np.exp(-0.5 * ((cols - xc[:, None]) / sigma) ** 2)
    prof /= prof.sum(axis=1, keepdims=True)
    vals = counts[:, None] * prof
    if square:
        vals = vals**2
    good = (cols >= 0) & (cols < nx)
    np.add.at(model, (np.broadcast_to(rows[:, None], cols.shape)[good], cols[good]), vals[good])


def build_contamination_model(header, sca: int, catalog, trace_model, sensitivity, shape=(4088, 4088),
                              zeropoint_ab: float = 26.435, mag_limit: float = 27.0, extra_orders=(),
                              sed_uncertainty: float = 0.2, with_error: bool = False, **kwargs):
    """Flat-f_nu model of every catalogued source's traces on one grism frame (e-/s).

    ``trace_model``/``sensitivity`` give order 1; ``extra_orders`` is a list of
    ``(trace_model, sensitivity)`` pairs for further orders (0 and 2).  Sources
    whose trace of a given order can reach the detector are included; the
    margins come from that order's trace extent at the detector centre.

    With ``with_error`` also returns the 1-sigma model uncertainty per pixel,
    ``sqrt(sum_i (eps_i m_i)^2)`` over the contributing sources i, where
    ``eps_i^2 = (sigma_F / F)_i^2 + sed_uncertainty^2``: the catalog flux error
    plus the error of assuming a flat f_nu spectrum (0.2 by default; the
    order-0 model is 0.98-1.27 x the simulation, see docs/validation.md).
    Keyword arguments of :func:`build_contamination` (``thumbnails``, ``refine``,
    ``sci``, ``err``) switch on the morphology model and the refinement.
    """

    out = build_contamination(header, sca, catalog, trace_model, sensitivity, shape=shape, zeropoint_ab=zeropoint_ab,
                              mag_limit=mag_limit, extra_orders=extra_orders, sed_uncertainty=sed_uncertainty, **kwargs)
    if with_error:
        return out["model"], out["error"]
    return out["model"]


# ---------------------------------------------------------------------------
# Source models: morphology (grizli-style dispersed thumbnails) and spectra
# ---------------------------------------------------------------------------

#: Legendre basis for the refined spectra: s(lambda) = sum_k c_k P_k((lambda - LAM_MID) / LAM_HALF).
LAM_MID, LAM_HALF = 1.45, 0.5


def spectrum_factor(wave_um, coeffs, clip: bool = True) -> np.ndarray:
    """Multiplier of the flat-f_nu spectrum (clipped at 0 unless ``clip`` is False, as for the fit basis); None means 1."""

    if coeffs is None:
        return np.ones(np.shape(wave_um))
    from numpy.polynomial import legendre

    s = legendre.legval((np.asarray(wave_um, float) - LAM_MID) / LAM_HALF, np.asarray(coeffs, float))
    return np.clip(s, 0.0, None) if clip else s


def morphology_kernel(thumb: dict, jac_grism) -> tuple:
    """A source's direct-image cutout mapped into a grism frame: ``(K, ox, oy)``.

    ``thumb`` holds the segmentation-masked direct-image cutout (``img``), its corner
    (``bx, by``), the source position (``xc, yc``) and the direct image's local
    Jacobian ``jac`` = (dE/dx, dE/dy, dN/dx, dN/dy).  Pixel (j, i) of ``K`` lies at
    offset (ox + i, oy + j) from the source in the grism frame.  When both frames
    share their orientation the cutout is used as is (exact); otherwise every
    cutout pixel is mapped with ``Jg^-1 Jd`` and spread bilinearly.
    """

    img = np.clip(np.asarray(thumb["img"], float), 0.0, None)
    if img.sum() <= 0:
        return None
    jd = np.array(thumb["jac"], float).reshape(2, 2)
    jg = np.array(jac_grism, float).reshape(2, 2)
    A = np.linalg.solve(jg, jd)
    ny, nx = img.shape
    ox0, oy0 = thumb["bx"] - thumb["xc"], thumb["by"] - thumb["yc"]
    if np.allclose(A, np.eye(2), atol=2e-3):
        return img / img.sum(), float(ox0), float(oy0)
    jj, ii = np.mgrid[:ny, :nx]
    d = A @ np.vstack([(ox0 + ii).ravel(), (oy0 + jj).ravel()])
    fx, fy = np.floor(d[0].min()), np.floor(d[1].min())
    gx, gy = d[0] - fx, d[1] - fy
    ix, iy = np.floor(gx).astype(int), np.floor(gy).astype(int)
    wx, wy = gx - ix, gy - iy
    K = np.zeros((iy.max() + 2, ix.max() + 2))
    v = img.ravel()
    for dx, dy, w in ((0, 0, (1 - wx) * (1 - wy)), (1, 0, wx * (1 - wy)), (0, 1, (1 - wx) * wy), (1, 1, wx * wy)):
        np.add.at(K, (iy + dy, ix + dx), v * w)
    return K / K.sum(), float(fx), float(fy)


def trace_position(x0, y0, kernel=None):
    """Where :func:`source_model` evaluates the trace: the source, or the pixel of its morphology kernel nearest to it.

    Every kernel pixel is dispersed with that trace, shifted by the pixel's (integer) offset.  Up to v1.2.0.1 the trace
    was evaluated at the kernel's corner: the trace's x offset varies by ~0.018 px per px across an SCA, so cut-outs
    were displaced by ~0.4 px across the dispersion (1.5 px for the ~90-px boxes of bright sources with extended light),
    which the refinement then absorbed as a too-low amplitude."""

    if kernel is None:
        return (x0, y0)
    ox, oy = kernel[1], kernel[2]
    return (x0 + ox + np.round(-ox), y0 + oy + np.round(-oy))


def source_model(trace_model, sensitivity, sca, x0, y0, mag, sigma=None, kernel=None, coeffs=None, half: int = 4, clip: bool = True,
                 trace=None, sed=None):
    """One source's dispersed model on a local box: ``(r0, c0, array)`` in e-/s, or None.

    Without ``kernel`` the cross-dispersion profile is a Gaussian of width ``sigma``
    on columns ``rint(x) +- half`` (the historical model, reproduced exactly).  With
    a :func:`morphology_kernel` the point-source trace is deposited at the kernel's
    origin and convolved with the cutout, i.e. every cutout pixel is dispersed.
    ``coeffs`` multiplies the flat-f_nu spectrum by :func:`spectrum_factor`.
    ``trace``: ``trace_model.trace`` at :func:`trace_position`, when the caller already has it.  ``sed``: the
    source's spectrum as a multiplier of the flat-f_nu spectrum on :data:`contam_sources.WAVE_GRID_UM` (None = flat).
    """

    raw = _raw_model(trace_model, sensitivity, sca, x0, y0, mag, sigma, kernel, coeffs, half, clip, trace, sed)
    return None if raw is None else _finish(raw, clip)


def _raw_model(trace_model, sensitivity, sca, x0, y0, mag, sigma, kernel, coeffs, half, clip, trace, sed=None):
    """:func:`source_model` before its final clipping: ``(r0, c0, array, convolved)``.  Linear in the spectrum
    multiplier when ``clip`` is False, so a source's model for any coefficients is the sum of its basis models."""

    if trace is None:
        trace = trace_model.trace(sca, *trace_position(x0, y0, kernel))
    dxs, dys, wavs = trace
    if dxs.size < 2:
        return None
    dlam = np.abs(np.gradient(wavs)) * 1e4
    counts = flat_fnu_flambda(mag, wavs) * _sens(sensitivity, sca, wavs, x0, y0 + dys) * dlam * spectrum_factor(wavs, coeffs, clip)
    if sed is not None:
        from .contam_sources import WAVE_GRID_UM

        counts = counts * np.interp(wavs, WAVE_GRID_UM, np.asarray(sed, float))
    if kernel is None:
        rows, xc = np.rint(y0 + dys).astype(int), x0 + dxs
        r0 = int(rows.min())
        c0 = int(np.rint(xc).min()) - half
        local = np.zeros((int(rows.max()) - r0 + 1, int(np.rint(xc).max()) + half - c0 + 1))
        deposit(local, rows - r0, xc - c0, counts, sigma=float(sigma), half=half)
        return r0, c0, local, False
    from scipy.signal import fftconvolve

    K, ox, oy = kernel
    px, py = trace_position(x0, y0, kernel)    # the trace was evaluated here (an integer offset from the corner)
    bx, by = px - np.round(-ox), py - np.round(-oy)
    rows = np.rint(by + dys).astype(int)
    xs = bx + dxs
    fl = np.floor(xs).astype(int)
    w = xs - fl
    r0, c0 = int(rows.min()), int(fl.min())
    T = np.zeros((int(rows.max()) - r0 + 1, int(fl.max()) - c0 + 2))
    np.add.at(T, (rows - r0, fl - c0), counts * (1 - w))
    np.add.at(T, (rows - r0, fl - c0 + 1), counts * w)
    return r0, c0, fftconvolve(T, K, mode="full"), True


def _finish(raw, clip: bool):
    """``(r0, c0, local)`` from :func:`_raw_model`: a convolved model clipped at 0, or (the fit basis, which can be
    negative) with only its FFT round-off removed."""

    r0, c0, local, convolved = raw
    if convolved:
        if clip:
            local = np.clip(local, 0.0, None)
        else:
            local = local.copy()
            local[np.abs(local) < 1e-12 * np.abs(local).max()] = 0.0
    return r0, c0, local


def _combine(raws, coeffs):
    """The clipped model for ``coeffs`` from the raw basis models (coefficient vectors e_k) of one source."""

    c = np.asarray(coeffs, float)
    local = c[0] * raws[0][2]
    for ck, raw in zip(c[1:], raws[1:]):
        local = local + ck * raw[2]
    return _finish((raws[0][0], raws[0][1], local, raws[0][3]), True)


#: Roman imaging band pivots (um) usable for a source's SED.  F146 is left out on purpose: it spans the whole grism
#: band, so it carries no colour.
SED_BAND_PIVOT_UM = {"F087": 0.869, "F106": 1.060, "F129": 1.293, "F158": 1.577, "F184": 1.842, "F213": 2.125}


def photometric_spectra(catalog, mag, bands=("F106", "F129", "F158", "F184"), order: int = 2, prior_sigma=(1.0, 0.5, 0.5),
                        mag_err_floor: float = 0.03, sed_floor: float = 0.05, max_factor: float = 5.0, reference_band=None):
    """Each source's spectrum from its imaging colours: the Legendre multiplier of the flat-f_nu spectrum of AB magnitude
    ``mag`` (:func:`spectrum_factor`) fitted to ``f_nu(band) / f_nu(mag)`` at the band pivots, from the catalogue's
    ``mag_<band>`` / ``snr_<band>``.

    Returns ``(coeffs, sed_err)``: ``coeffs`` (N, order + 1), NaN rows where fewer than two bands are measured (those keep
    the flat spectrum); ``sed_err`` the fractional error of that spectrum (the fit's, averaged over the bands, with
    ``sed_floor`` in quadrature for the shape between the pivots), NaN where no fit.  The coefficients have the
    refinement's prior around flat (widths ``prior_sigma``) and at most ``n_bands - 1`` free terms; a multiplier above
    ``max_factor`` or below 0 anywhere in 1.0-1.9 um falls back to one order lower.

    With ``reference_band`` and the forced mosaic photometry of ``catalog_mosaic`` (``mag_<band>_ap``, one aperture
    for every band) present, those colours are used, relative to the reference band (the multiplier is 1 there):
    the per-band Kron magnitudes come from separate catalogues with their own apertures."""

    from numpy.polynomial import legendre

    ref = str(reference_band or "").lower()
    suf = "_ap" if ref and f"mag_{ref}_ap" in catalog.colnames else ""
    names = [b.upper() for b in bands if b.upper() in SED_BAND_PIVOT_UM and f"mag_{b.lower()}{suf}" in catalog.colnames]
    n = len(catalog)
    coeffs = np.full((n, order + 1), np.nan)
    sed_err = np.full(n, np.nan)
    if len(names) < 2:
        return coeffs, sed_err
    x = np.array([(SED_BAND_PIVOT_UM[b] - LAM_MID) / LAM_HALF for b in names])
    m_b = np.column_stack([np.asarray(catalog[f"mag_{b.lower()}{suf}"], float) for b in names])
    snr = np.column_stack([np.asarray(catalog[f"snr_{b.lower()}{suf}"], float) if f"snr_{b.lower()}{suf}" in catalog.colnames
                           else np.full(n, 10.0) for b in names])
    mag = np.asarray(catalog[f"mag_{ref}_ap"], float) if suf else np.asarray(mag, float)
    ps = np.asarray(prior_sigma, float).ravel()
    ps = np.r_[ps, np.full(max(0, order + 1 - ps.size), ps[-1])][:order + 1]
    xg = (np.linspace(1.0, 1.9, 19) - LAM_MID) / LAM_HALF
    for i in range(n):
        ok = np.isfinite(m_b[i]) & np.isfinite(snr[i]) & (snr[i] > 0) & np.isfinite(mag[i])
        if ok.sum() < 2:
            continue
        s = 10 ** (-0.4 * (m_b[i, ok] - mag[i]))
        sig = s * 0.4 * np.log(10) * np.sqrt((1.0857 / snr[i, ok]) ** 2 + mag_err_floor ** 2)
        for nc in range(min(order + 1, int(ok.sum())), 0, -1):
            A = legendre.legvander(x[ok], nc - 1)
            P = np.diag(1.0 / ps[:nc] ** 2)
            G = A.T @ (A / sig[:, None] ** 2) + P
            c = np.linalg.solve(G, A.T @ (s / sig ** 2) + P @ np.r_[1.0, np.zeros(nc - 1)])
            mg = legendre.legval(xg, c)
            if nc == 1 or (np.all(mg > 0) and np.max(mg) <= max_factor):
                break
        if not np.isfinite(c).all() or c[0] <= 0:
            continue
        cov = np.linalg.inv(G)
        mb = A @ c
        rel = np.sqrt(np.einsum("ij,jk,ik->i", A, cov, A)) / np.where(mb > 0, mb, np.inf)
        coeffs[i] = np.r_[c, np.zeros(order + 1 - nc)]
        sed_err[i] = float(np.sqrt(np.mean(rel ** 2) + sed_floor ** 2))
    return coeffs, sed_err


def add_local(frame, r0: int, c0: int, local, scale: float = 1.0) -> None:
    """``frame[r0:, c0:] += scale * local`` where they overlap (in place)."""

    ny, nx = frame.shape
    ly, lx = local.shape
    ys, xs = max(r0, 0), max(c0, 0)
    ye, xe = min(r0 + ly, ny), min(c0 + lx, nx)
    if ye > ys and xe > xs:
        frame[ys:ye, xs:xe] += scale * local[ys - r0:ye - r0, xs - c0:xe - c0]


def rectify_local(r0: int, c0: int, local, wave_table, aperture_len: int) -> np.ndarray:
    """Sample a local model like ``extract_2d_spec`` samples the frame: (n_rows, aperture_len), counts."""

    xs = np.asarray(wave_table["xs"], float)
    ys = np.rint(np.asarray(wave_table["ys"], float)).astype(int)
    half = (aperture_len - 1) // 2
    base = np.floor(xs).astype(int)[:, None] - half + np.arange(aperture_len)[None, :]
    w = (xs - np.floor(xs))[:, None]
    rr = (ys - r0)[:, None]
    ly, lx = local.shape

    def at(cols):
        ok = (rr >= 0) & (rr < ly) & (cols - c0 >= 0) & (cols - c0 < lx)
        return np.where(ok, local[np.clip(rr, 0, ly - 1), np.clip(cols - c0, 0, lx - 1)], 0.0)

    return (1 - w) * at(base) + w * at(base + 1)


_THUMBS: dict = {}


def load_thumbnails(path) -> dict:
    """``{ID: thumb}`` from ``direct_catalog_thumbs.npz`` (written by the imaging catalog step).

    The last file read is kept per process (a worker models many frames of one group; the file is ~0.6 GB);
    callers must not modify the returned dictionary."""

    from pathlib import Path

    if not path or not Path(path).exists():
        return {}
    st = Path(path).stat()
    key = (str(Path(path).resolve()), st.st_mtime_ns, st.st_size)
    if key not in _THUMBS:
        _THUMBS.clear()
        cache = ensure_thumb_cache(path)
        _THUMBS[key] = MmapThumbnails(cache) if cache is not None else _read_thumbnails(path)
    return _THUMBS[key]


def ensure_thumb_cache(path):
    """Memory-mappable copy of a thumbnails npz (``<stem>.mmap/``: the npz arrays as .npy), built once (atomic rename).
    Every worker then maps the same pages instead of holding its own ~2 GB dictionary of a 1e6-source catalogue.
    Returns the directory, or None when it cannot be written (callers fall back to the in-memory dictionary)."""

    import os
    import shutil
    from pathlib import Path

    path = Path(path)
    out = path.with_suffix(".mmap")
    if (out / "done").exists() and (out / "done").stat().st_mtime >= path.stat().st_mtime:
        return out
    tmp = path.with_name(f".{path.stem}.mmap.{os.getpid()}")
    try:
        tmp.mkdir(parents=True, exist_ok=True)
        with np.load(path) as f:
            for name in f.files:
                np.save(tmp / f"{name}.npy", f[name])
        (tmp / "done").touch()
        if out.exists():
            if (out / "done").exists() and (out / "done").stat().st_mtime >= path.stat().st_mtime:
                shutil.rmtree(tmp, ignore_errors=True)        # another process finished first
                return out
            shutil.rmtree(out, ignore_errors=True)
        os.replace(tmp, out)
        return out
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
        return out if (out / "done").exists() else None


class MmapThumbnails(Mapping):
    """Read-only ``{ID: thumb}`` mapping over :func:`ensure_thumb_cache` arrays (same entries as :func:`_read_thumbnails`;
    each access returns a fresh dict with a copied image)."""

    def __init__(self, directory):
        from pathlib import Path

        d = Path(directory)
        ids = np.asarray(np.load(d / "ids.npy"), np.int64)
        self._order = np.argsort(ids, kind="stable")
        self._sorted = ids[self._order]
        self._shape = np.load(d / "shape.npy")
        self._offset = np.load(d / "offset.npy")
        self._box = np.load(d / "box.npy")
        self._center = np.load(d / "center.npy")
        self._jac = np.load(d / "jac.npy")
        self._data = np.load(d / "data.npy", mmap_mode="r")

    def _index(self, sid):
        try:
            sid = int(sid)
        except (TypeError, ValueError):
            return None
        j = int(np.searchsorted(self._sorted, sid))
        if j < len(self._sorted) and self._sorted[j] == sid:
            return int(self._order[j])
        return None

    def __getitem__(self, sid):
        k = self._index(sid)
        if k is None:
            raise KeyError(sid)
        ny, nx = (int(v) for v in self._shape[k])
        a = int(self._offset[k])
        return {"img": np.array(self._data[a:a + ny * nx]).reshape(ny, nx), "bx": float(self._box[k, 0]),
                "by": float(self._box[k, 1]), "xc": float(self._center[k, 0]), "yc": float(self._center[k, 1]),
                "jac": self._jac[k]}

    def __contains__(self, sid):
        return self._index(sid) is not None

    def __iter__(self):
        return (int(i) for i in np.asarray(self._sorted)[np.argsort(self._order, kind="stable")])

    def __len__(self):
        return len(self._sorted)


def _read_thumbnails(path) -> dict:
    with np.load(path) as f:   # read every array once: indexing the lazy archive re-reads it each time
        d = {name: f[name] for name in f.files}
    out = {}
    for k, sid in enumerate(d["ids"]):
        ny, nx = (int(v) for v in d["shape"][k])
        a = int(d["offset"][k])
        out[int(sid)] = {"img": d["data"][a:a + ny * nx].reshape(ny, nx), "bx": float(d["box"][k, 0]), "by": float(d["box"][k, 1]),
                         "xc": float(d["center"][k, 0]), "yc": float(d["center"][k, 1]), "jac": d["jac"][k]}
    return out


def frame_sigma(catalog, header, x, y, sources=None, floor: float = 0.65) -> np.ndarray:
    """Gaussian cross-dispersion sigma of every source in this frame: from ``theta_sky`` and the frame's Jacobian at
    the source (:func:`cross_sigma_frame`) when ``sources`` says the catalogue has a sky orientation, else the
    historical frame-aligned :func:`cross_sigma`."""

    legacy = cross_sigma(catalog["a"], catalog["b"], catalog["theta"], floor)
    if sources is None or not sources.meta.get("theta_sky") or "theta_sky" not in catalog.colnames or not len(catalog):
        return legacy
    from .extract2d import local_jacobians

    ok = np.isfinite(x) & np.isfinite(y)
    out = np.asarray(legacy, float).copy()
    if ok.any():
        jac = local_jacobians(header, np.asarray(x, float)[ok], np.asarray(y, float)[ok])
        sig = cross_sigma_frame(np.asarray(catalog["a"], float)[ok], np.asarray(catalog["b"], float)[ok],
                                np.asarray(catalog["theta_sky"], float)[ok], jac, float(sources.meta.get("pixscale_arcsec", 0.11)), floor)
        good = np.all(np.isfinite(jac), axis=1) & np.isfinite(np.asarray(catalog["theta_sky"], float)[ok])
        out[np.where(ok)[0][good]] = sig[good]
    return out


def build_contamination(header, sca: int, catalog, trace_model, sensitivity, shape=(4088, 4088), zeropoint_ab: float = 26.435,
                        mag_limit: float = 27.0, extra_orders=(), sed_uncertainty: float = 0.2, thumbnails=None,
                        morph_min_snr: float = 20.0, refine: dict | None = None, sci=None, err=None, background=None,
                        sed: dict | None = None, sources=None) -> dict:
    """Contamination model of one grism frame: ``{"model", "error", "spectra"}``.

    ``background``: ``f(model) -> the part of the model that the frame's own background subtraction removes`` (see
    :func:`background_of_model`).  The grism background step takes the smooth glow of the many overlapping faint
    spectra out of the data, so the model must not put it back: it is subtracted from the model the refined spectra
    are fitted against and from the model that is written.  (Without it, every faint source sits on a negative
    baseline of several times its own flux.)

    * **morphology** (``thumbnails``, grizli-style): sources with a direct-image cutout
      and S/N >= ``morph_min_snr`` are dispersed with their own image; the others
      keep the Gaussian profile.
    * **refinement** (``refine`` and the frame's ``sci``/``err``, grizli's
      ``refine_list``): sources brighter than ``refine["mag_limit"]``, brightest
      first, get their flat-f_nu spectrum multiplied by a Legendre polynomial of
      order ``refine["poly_order"]`` fitted to the frame (all other sources'
      models subtracted, 3-sigma clipping against lines and residuals); their
      SED error drops to ``refine["sed_uncertainty"]`` plus the fit error.  A fitted
      amplitude <= 0 (no light where the flat-f_nu model predicts some) sets that
      source's model to zero.

    * **photometric SED** (``sed["enabled"]``, the catalogue's ``mag_<band>`` columns): every source with >= 2 measured
      bands starts from the multiplier fitted to its colours (:func:`photometric_spectra`) instead of flat f_nu, with
      the fit's error as its SED error; the refinement's prior is then centred on it.

    * **per-source inputs** (``sources``, a :class:`contam_sources.ContamSources` built once per run): the model
      normalisation (total flux), the spectrum (photo-z template / multi-band interpolation, as a multiplier of the
      flat spectrum; the refinement's multiplier and prior act on top of it), the model error and the extended light
      (PSF wings + the profile beyond the segment) of bright sources; the Gaussian profile's width uses the catalogue's
      sky orientation (``theta_sky``) when given.  Sources absent from it are not modelled.

    ``spectra`` is a table (ID, morph, refined, sed, c0..cN, eps2) from which every
    source's model can be rebuilt with :func:`source_model` (the own-trace
    subtraction in extract2d and stamps does this).
    """

    from astropy.table import Table
    from astropy.wcs import WCS

    refine = dict(refine or {})
    do_refine = bool(refine.get("enabled", False)) and sci is not None and err is not None
    order = int(refine.get("poly_order", 2))
    from ..skyproj import MARGIN_PIX, project_to_frame

    # guarded projection (far-off sources / non-converged SIP inversions -> NaN, i.e. not near this frame); the margin
    # covers every modelled order's trace extent
    ext = max(float(np.max(np.abs(np.r_[c.dx, c.dy]))) for c in (tm.curve(sca, shape[1] / 2.0, shape[0] / 2.0)
                                                                for tm, _ in [(trace_model, sensitivity), *extra_orders]))
    x, y = project_to_frame(WCS(header), np.asarray(catalog["RA"], float), np.asarray(catalog["DEC"], float),
                            shape=shape, margin_pix=max(MARGIN_PIX, ext + 500.0))
    ids = np.asarray(catalog["ID"], int) if "ID" in catalog.colnames else np.arange(len(catalog)) + 1
    snr = np.asarray(catalog["snr"], float) if "snr" in catalog.colnames else np.full(len(catalog), np.inf)
    jrow = sources.index(ids) if sources is not None else None
    if sources is None:
        with np.errstate(invalid="ignore", divide="ignore"):
            mag = -2.5 * np.log10(np.asarray(catalog["kron_flux"], float)) + zeropoint_ab
        eps2 = np.asarray(relative_error2(catalog, sed_uncertainty), float)
    else:
        from .contam_sources import source_eps2

        mag = np.where(jrow >= 0, np.asarray(sources.mag, float)[np.clip(jrow, 0, None)], np.nan) if len(catalog) else np.zeros(0)
        eps2 = np.array([source_eps2(sources, j) if j >= 0 else sed_uncertainty ** 2 for j in jrow], float)
    sigma = frame_sigma(catalog, header, x, y, sources)
    bright = np.isfinite(mag) & (mag < mag_limit)
    seds = {} if sources is None else {i: sources.spectrum(int(jrow[i])) for i in np.where(bright & (jrow >= 0))[0]}
    seds = {i: v for i, v in seds.items() if v is not None}
    coeffs = {}
    sed = dict(sed or {})
    sed_used = np.zeros(len(catalog), bool)
    if sed.get("enabled", False) and len(catalog) and sources is None:
        c_ph, e_ph = photometric_spectra(catalog, mag, bands=tuple(sed.get("bands", ("F106", "F129", "F158", "F184"))),
                                         order=order, prior_sigma=refine.get("prior_sigma", (1.0, 0.5, 0.5)),
                                         mag_err_floor=float(sed.get("mag_err_floor", 0.03)),
                                         sed_floor=float(sed.get("sed_floor", 0.05)), reference_band=sed.get("reference_band"))
        flux = np.asarray(catalog["kron_flux"], float)
        ferr = np.asarray(catalog["kron_fluxerr"], float) if "kron_fluxerr" in catalog.colnames else np.zeros_like(flux)
        rel_flux2 = np.asarray(relative_error2_of(flux, ferr, 0.0), float)
        for i in np.where(bright & np.isfinite(e_ph))[0]:
            coeffs[i] = c_ph[i]
            eps2[i] = rel_flux2[i] + e_ph[i] ** 2
            sed_used[i] = True
    kernels = {}
    extended = np.zeros(len(catalog), bool)
    if thumbnails:
        import warnings

        from .extract2d import sky_orientation

        try:                                   # one celestial WCS per frame (sky_orientation builds the same per call)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cel = WCS(header).celestial
        except Exception:  # noqa: BLE001 - sky_orientation then returns NaNs per source, as before
            cel = None
        for i in np.where(bright & (snr >= morph_min_snr))[0]:
            th = thumbnails.get(int(ids[i]))
            if th is not None and 0 <= x[i] < shape[1] + 2000 and -3000 < y[i] < shape[0] + 3000:
                jac = sky_orientation(header, float(x[i]), float(y[i]), wcs=cel)["jacobian"]
                if np.all(np.isfinite(jac)):
                    if sources is not None and sources.ext_params(int(jrow[i])) is not None:
                        th = sources.extended_thumb(int(jrow[i]), th)
                        extended[i] = True
                    k = morphology_kernel(th, jac)
                    if k is not None:
                        kernels[i] = k
    orders = [(trace_model, sensitivity), *extra_orders]
    near = []
    for tm, sens in orders:
        c = tm.curve(sca, shape[1] / 2.0, shape[0] / 2.0)
        x_lo, x_hi = float(np.min(c.dx)) - 100, float(np.max(c.dx)) + 100  # + field variation
        y_lo, y_hi = float(np.min(c.dy)) - 100, float(np.max(c.dy)) + 100
        near.append(bright & (x + x_hi > 0) & (x + x_lo < shape[1]) & (y + y_hi > 0) & (y + y_lo < shape[0]))
    model = np.zeros(shape)
    var = np.zeros(shape)

    def traces_of(i):
        """Each order's trace of source i (None where the order cannot reach the frame): evaluated once per source."""

        pos = trace_position(x[i], y[i], kernels.get(i))
        return [tm.trace(sca, *pos) if near[k][i] else None for k, (tm, sens) in enumerate(orders)]

    def models_of(i, cf, tr, raws=None):
        """Source i's models ``[(order index, (r0, c0, local))]`` for coefficients ``cf`` (None: flat f_nu).  Order 1
        comes from the basis ``raws`` when given (the model is linear in the coefficients) unless the multiplier dips
        below 0 on the trace, where the clipped spectrum is not a sum of basis models."""

        out = []
        for k, (tm, sens) in enumerate(orders):
            if not near[k][i]:
                continue
            if k == 0 and raws is not None and (cf is None or np.min(spectrum_factor(tr[0][2], cf, False)) >= 0):
                m = _combine(raws, np.r_[1.0, np.zeros(order)] if cf is None else cf)
            else:
                m = source_model(tm, sens, sca, x[i], y[i], mag[i], sigma=sigma[i], kernel=kernels.get(i), coeffs=cf, trace=tr[k],
                                 sed=seds.get(i))
            if m is not None:
                out.append((k, m))
        return out

    for i in np.where(np.any(near, axis=0))[0]:
        for _, (r0, c0, loc) in models_of(i, coeffs.get(i), traces_of(i)):
            add_local(model, r0, c0, loc)
            add_local(var, r0, c0, eps2[i] * loc ** 2)
    refined = np.zeros(len(catalog), bool)
    bkg = background(model) if background is not None else 0.0
    if do_refine:
        sci = np.asarray(sci, float)
        err = np.asarray(err, float)
        lim = float(refine.get("mag_limit", 24.0))
        f_ref = float(refine.get("sed_uncertainty", 0.05))
        cand = np.where(near[0] & (mag < lim))[0]
        for _ in range(int(refine.get("iterations", 1))):
            for i in cand[np.argsort(mag[cand])]:
                tr = traces_of(i)
                raws = []                      # order-1 basis models (coefficient vectors e_k), built once per source
                for k in range(order + 1):
                    raw = _raw_model(trace_model, sensitivity, sca, x[i], y[i], mag[i], sigma[i], kernels.get(i),
                                     np.eye(order + 1)[k], 4, False, tr[0], seds.get(i))
                    if raw is None:
                        raws = None
                        break
                    raws.append(raw)
                if raws is None:
                    continue
                old = models_of(i, coeffs.get(i), tr, raws)
                wavs = tr[0][2]
                fit = _refine_one([_finish(r, False) for r in raws], next((m for k, m in old if k == 0), None),
                                  _Minus(model, bkg), sci, err, order, wavs,
                                  prior_sigma=refine.get("prior_sigma", (1.0, 0.5, 0.5)),
                                  max_factor=float(refine.get("max_factor", 5.0)), prior_center=coeffs.get(i))
                if fit is None:
                    continue
                cf, rel2 = fit
                for _, (r0, c0, loc) in old:
                    add_local(model, r0, c0, loc, -1.0)
                    add_local(var, r0, c0, eps2[i] * loc ** 2, -1.0)
                coeffs[i] = cf
                eps2[i] = rel2 + f_ref ** 2
                for _, (r0, c0, loc) in models_of(i, cf, tr, raws):
                    add_local(model, r0, c0, loc)
                    add_local(var, r0, c0, eps2[i] * loc ** 2)
                refined[i] = True
    nc = order + 1
    cols = np.array([np.pad(np.asarray(coeffs.get(i, [1.0]), float), (0, max(0, nc - len(coeffs.get(i, [1.0])))))[:nc]
                     for i in range(len(catalog))]) if len(catalog) else np.zeros((0, nc))
    spectra = Table({"ID": ids, "morph": [i in kernels for i in range(len(catalog))], "refined": refined, "sed": sed_used, "eps2": eps2})
    if sources is not None:
        spectra["sedk"] = np.where(jrow >= 0, np.asarray(sources.kind)[np.clip(jrow, 0, None)], 0).astype(np.int8) if len(catalog) else np.zeros(0, np.int8)
        spectra["ext"] = extended
        spectra["mag"] = mag.astype(np.float32)
    for k in range(nc):
        spectra[f"c{k}"] = cols[:, k]
    spectra.meta.update({"lam_mid": LAM_MID, "lam_half": LAM_HALF, "basis": "legendre", "zeropoint_ab": zeropoint_ab})
    if sources is not None:
        spectra.meta["sources"] = "contam_sources (normalisation, spectrum multiplier, extended light per source)"
    if background is not None:
        bkg = background(model)
        spectra.meta["background_removed_median"] = float(np.median(bkg))
        model = model - bkg
    return {"model": model.astype(np.float32), "error": np.sqrt(np.clip(var, 0, None)).astype(np.float32), "spectra": spectra}


def background_of_model(sci, bkg_cfg: dict, seed: int = 0):
    """``f(model)``: what the grism background step (:func:`romanxyz.grism.background.subtract_background`, same
    settings) removes from the model when it is observed with the frame's noise level.

    The model plus a seeded Gaussian realisation of the frame's pixel noise goes through the same step, so its masks
    (sources above 1 sigma, traces in the large-scale step) behave as on the data; the difference is the removed part.
    1/f destriping is left out (it acts on detector rows, not on the sky).
    """

    from astropy.stats import sigma_clipped_stats

    from .background import subtract_background

    _, _, rms = sigma_clipped_stats(np.asarray(sci, float)[200:-200:4, 200:-200:4])
    cfg = dict(bkg_cfg or {})
    cfg["one_over_f_channels"] = 0

    def f(model):
        noisy = np.asarray(model, float) + np.random.default_rng(seed).normal(0.0, float(rms), np.shape(model))
        clean = subtract_background(noisy, None, cfg)[0]
        return noisy - np.asarray(clean, float)

    return f


class _Minus:
    """``a - b`` evaluated only where indexed (the refinement reads a box around each source; the whole frame
    difference cost a full-frame allocation per source)."""

    def __init__(self, a, b):
        self.a, self.b, self.shape = a, b, a.shape

    def __getitem__(self, key):
        return self.a[key] - (self.b[key] if np.ndim(self.b) else self.b)


def _refine_one(basis, old, model, sci, err, order, wavs, prior_sigma=(1.0, 0.5, 0.5), max_factor: float = 5.0, prior_center=None):
    """Fit one source's spectrum multiplier to the frame; ``(coeffs, (sigma_c0/c0)^2)`` or None.

    ``basis``: the source's order-1 models ``(r0, c0, local)`` for the coefficient vectors e_k (unclipped);
    ``old``: its order-1 model now in ``model`` (same box), or None; ``wavs``: the wavelengths of its own trace.
    The Legendre coefficients have a Gaussian prior around ``prior_center`` (the photometric spectrum) or the flat
    spectrum (1, 0, 0, ...; widths ``prior_sigma``,
    the last one repeated for higher orders): a source whose trace is only partly usable (frame edge, masked core,
    a short stretch above 5 % of its peak) keeps a near-flat multiplier instead of an extrapolated polynomial.  If the
    multiplier still exceeds ``max_factor`` anywhere along the source's own trace, only a constant factor is fitted,
    capped at ``max_factor``.
    """

    r0, c0, b0 = basis[0]
    ny, nx = model.shape
    ys, xs = max(r0, 0), max(c0, 0)
    ye, xe = min(r0 + b0.shape[0], ny), min(c0 + b0.shape[1], nx)
    if ye - ys < 20 or xe <= xs:
        return None
    sl_f = np.s_[ys:ye, xs:xe]
    sl_l = np.s_[ys - r0:ye - r0, xs - c0:xe - c0]
    old = old[2] if old is not None and old[:2] == (r0, c0) and old[2].shape == b0.shape else np.zeros_like(b0)
    target = sci[sl_f] - model[sl_f] + old[sl_l]
    X = np.stack([b[2][sl_l] for b in basis], axis=-1)
    use = (np.abs(b0[sl_l]) > 0.05 * np.abs(b0[sl_l]).max()) & np.isfinite(target) & np.isfinite(err[sl_f]) & (err[sl_f] > 0)
    if use.sum() < 10 * (order + 1):
        return None
    w = 1.0 / err[sl_f] ** 2
    ps = np.asarray(prior_sigma, float).ravel()
    ps = np.r_[ps, np.full(max(0, order + 1 - ps.size), ps[-1])][:order + 1]

    def solve(n):
        """Fit the first ``n`` coefficients (prior-weighted, 3-sigma clipped); ``(c, G)`` or None."""

        P = np.diag(1.0 / ps[:n] ** 2)
        prior = np.r_[1.0, np.zeros(n - 1)] if prior_center is None else np.r_[np.asarray(prior_center, float), np.zeros(n)][:n]
        u = use.copy()
        for _ in range(3):
            A = X[u][:, :n] * w[u][:, None]
            G = X[u][:, :n].T @ A + P
            try:
                c = np.linalg.solve(G, A.T @ target[u] + P @ prior)
            except np.linalg.LinAlgError:
                return None
            res = (target - X[..., :n] @ c) * np.sqrt(w)
            u &= np.abs(res) < 3.0
        return (c, G) if np.isfinite(c).all() else None

    fit = solve(order + 1)
    if fit is None:
        return None
    c, G = fit
    if wavs.size and np.max(spectrum_factor(wavs, c)) > max_factor:      # an extrapolated polynomial: a constant only
        fit = solve(1)
        if fit is None:
            return None
        c1, G = fit
        c = np.r_[min(float(c1[0]), max_factor), np.zeros(order)]
        G = np.pad(G, ((0, order), (0, order)))
        G[1:, 1:] = np.diag(1.0 / ps[1:] ** 2)
    if c[0] <= 0:   # the frame holds no light of this source's predicted spectrum: drop its model
        return np.zeros_like(c), 0.0
    cov = np.linalg.inv(G)
    return c, float(cov[0, 0] / c[0] ** 2)


def relative_error2(catalog, sed_uncertainty: float = 0.2) -> np.ndarray:
    """Squared fractional error of each source's flat-f_nu model: catalog flux error plus SED-shape error."""

    flux = np.asarray(catalog["kron_flux"], float)
    ferr = np.asarray(catalog["kron_fluxerr"], float) if "kron_fluxerr" in catalog.colnames else np.zeros_like(flux)
    return relative_error2_of(flux, ferr, sed_uncertainty)


def relative_error2_of(flux, fluxerr, sed_uncertainty: float = 0.2):
    """``(sigma_F / F)^2 + sed_uncertainty^2`` (the flux term is 0 where it is undefined)."""

    flux, ferr = np.asarray(flux, float), np.asarray(fluxerr, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.where((flux > 0) & np.isfinite(ferr), ferr / flux, 0.0)
    return rel**2 + float(sed_uncertainty) ** 2

"""Synthetic sources for completeness tests: render, disperse and inject them into grism frames.

A synthetic source is a morphology (an image on a sky-aligned grid, PSF included) plus a spectrum (a continuum
f_lambda function and emission lines).  It is dispersed exactly as the contamination model disperses catalogued
sources (:func:`romanxyz.grism.contamination.source_model`: the order's trace sampled on detector rows, convolved
with the morphology kernel mapped into the grism frame), but with an arbitrary spectrum: each row receives the
spectrum integrated over its wavelength interval, so unresolved lines keep their flux wherever they fall.

The injected image of a frame is kept apart from the frame (:class:`OverlayPlane` adds it on read), so a frame
never has to be copied to inject into it.

Typical use (one source, one frame)::

    img = galaxy_image(re_pix=3.0, q=0.6, pa_deg=30.0, psf=psf)          # sky grid: +x east, +y north
    thumb = sky_thumbnail(img, pixel_arcsec=0.11)
    kernel = morphology_kernel(thumb, sky_orientation(header, x0, y0)["jacobian"])
    r0, c0, local = dispersed_model(trace_model, sens, sca, x0, y0, kernel,
                                    continuum=lambda w_A: 1e-19 * np.ones_like(w_A),
                                    lines=[(6564.61 * 2.3, 5e-17)])
    add = np.zeros(frame_sci.shape)                                       # injected signal of this frame (e-/s)
    sig = poisson_signal(local, exptime, rng)
    r1, c1 = max(r0, 0), max(c0, 0)                                       # clip the local box to the detector
    r2, c2 = min(r0 + sig.shape[0], add.shape[0]), min(c0 + sig.shape[1], add.shape[1])
    add[r1:r2, c1:c2] += sig[r1 - r0:r2 - r0, c1 - c0:c2 - c0]
    sci = OverlayPlane(frame_sci, add)                                    # read as frame + injection
    err = OverlayPlane(frame_err, add, mode="var", scale=1.0 / exptime)   # error plane + the injection's Poisson variance

``morphology_kernel`` and ``sky_orientation`` are in :mod:`romanxyz.grism.contamination` and
:mod:`romanxyz.grism.extract2d`.  The module has no pipeline step of its own: completeness campaigns call it from
their own drivers.
"""

from __future__ import annotations

import numpy as np

C_KMS = 299792.458


# ------------------------------------------------------------------------------------------------ morphology
def galaxy_image(re_pix: float, q: float = 1.0, pa_deg: float = 0.0, n_sersic: float = 1.0, psf=None, size: int | None = None,
                 offset=(0.0, 0.0), oversample: int = 5) -> np.ndarray:
    """Unit-flux Sersic image (``re_pix`` half-light semi-major axis, axis ratio ``q``, position angle ``pa_deg``
    from +y towards +x) on a square grid, convolved with ``psf`` (a unit-sum image on the same pixel scale).

    ``re_pix <= 0`` gives a point source (the PSF, shifted by ``offset``).  ``offset`` (dx, dy) moves the centre off
    the central pixel by sub-pixel amounts.  The profile is integrated over each pixel by ``oversample``-fold
    sampling and truncated at 6 re.
    """

    from scipy.ndimage import shift as nd_shift
    from scipy.signal import fftconvolve

    re_pix = float(re_pix)
    if size is None:
        size = int(2 * np.ceil(max(6.0 * re_pix, 4.0)) + 1)
        if psf is not None:
            size = max(size, int(np.asarray(psf).shape[0]) | 1)
    size = int(size) | 1
    half = (size - 1) / 2.0
    if re_pix <= 0:
        img = np.zeros((size, size))
        img[int(half), int(half)] = 1.0
    else:
        from scipy.special import gammaincinv

        b = gammaincinv(2.0 * n_sersic, 0.5)
        u = (np.arange(size * oversample) + 0.5) / oversample - size / 2.0
        xx, yy = np.meshgrid(u, u)
        t = np.deg2rad(pa_deg)
        maj = xx * np.sin(t) + yy * np.cos(t)
        mnr = xx * np.cos(t) - yy * np.sin(t)
        r = np.hypot(maj, mnr / max(float(q), 1e-3))
        prof = np.where(r <= 6.0 * re_pix, np.exp(-b * (r / re_pix) ** (1.0 / n_sersic)), 0.0)
        img = prof.reshape(size, oversample, size, oversample).sum(axis=(1, 3))
    if psf is not None:
        img = fftconvolve(img, np.asarray(psf, float) / np.sum(psf), mode="same")
    if offset[0] or offset[1]:
        img = nd_shift(img, (float(offset[1]), float(offset[0])), order=3, mode="constant")
    img = np.clip(img, 0.0, None)
    return img / img.sum()


def sky_thumbnail(img, pixel_arcsec: float, center=None) -> dict:
    """A morphology image on a sky-aligned grid (+x east, +y north) as a :func:`contamination.morphology_kernel`
    thumbnail (``img``, corner ``bx, by``, centre ``xc, yc``, Jacobian ``jac`` in arcsec/px)."""

    img = np.asarray(img, float)
    ny, nx = img.shape
    xc, yc = ((nx - 1) / 2.0, (ny - 1) / 2.0) if center is None else center
    s = float(pixel_arcsec)
    return {"img": img, "bx": 0.0, "by": 0.0, "xc": float(xc), "yc": float(yc), "jac": np.array([s, 0.0, 0.0, s])}


def resample_to_grid(img, jac_from, jac_to, out_shape=None) -> np.ndarray:
    """Resample a centred image from one pixel grid (Jacobian ``jac_from`` = d(E, N)/d(x, y)) onto another centred
    grid (``jac_to``), conserving flux (bilinear, as :func:`contamination.morphology_kernel`)."""

    from scipy.ndimage import map_coordinates

    img = np.asarray(img, float)
    ny, nx = img.shape
    out_shape = out_shape or img.shape
    A = np.linalg.solve(np.asarray(jac_from, float).reshape(2, 2), np.asarray(jac_to, float).reshape(2, 2))
    my, mx = out_shape
    jj, ii = np.mgrid[:my, :mx]
    d = A @ np.vstack([(ii - (mx - 1) / 2.0).ravel(), (jj - (my - 1) / 2.0).ravel()])
    out = map_coordinates(img, [d[1] + (ny - 1) / 2.0, d[0] + (nx - 1) / 2.0], order=1, mode="constant").reshape(out_shape)
    tot = img.sum()
    return out * (tot / out.sum()) if out.sum() > 0 else out


# ------------------------------------------------------------------------------------------------ spectra
def row_flux(wave_um, continuum=None, lines=(), sigma_kms: float = 60.0) -> np.ndarray:
    """Flux (erg/s/cm^2) falling on each trace sample: the continuum ``continuum(wave_A)`` (f_lambda, erg/s/cm^2/A)
    times the sample's wavelength interval, plus each line ``(observed centre A, flux erg/s/cm^2)`` integrated over
    that interval (Gaussian of velocity dispersion ``sigma_kms``; a narrow line lands in one or two samples)."""

    from scipy.special import erf

    w = np.asarray(wave_um, float) * 1e4
    if w.size < 2:
        return np.zeros(w.size)
    mid = 0.5 * (w[1:] + w[:-1])
    edges = np.r_[w[0] - (mid[0] - w[0]), mid, w[-1] + (w[-1] - mid[-1])]
    lo, hi = np.minimum(edges[:-1], edges[1:]), np.maximum(edges[:-1], edges[1:])
    out = np.zeros(w.size)
    if continuum is not None:
        out += np.asarray(continuum(w), float) * (hi - lo)
    for lam, flux in lines:
        sig = max(float(lam) * float(sigma_kms) / C_KMS, 1e-3)
        out += float(flux) * 0.5 * (erf((hi - lam) / (np.sqrt(2) * sig)) - erf((lo - lam) / (np.sqrt(2) * sig)))
    return out


def powerlaw_continuum(wave_A, mags) -> "callable":
    """f_lambda(wave_A) through AB magnitudes ``mags`` at pivot wavelengths ``wave_A`` (linear in ln f_nu - ln lambda,
    flat beyond the ends)."""

    wave_A, mags = np.asarray(wave_A, float), np.asarray(mags, float)
    o = np.argsort(wave_A)
    lw, lf = np.log(wave_A[o]), -0.4 * (mags[o] + 48.6) * np.log(10.0)

    def f(w):
        w = np.asarray(w, float)
        fnu = np.exp(np.interp(np.log(w), lw, lf))
        return fnu * 2.99792458e18 / w**2

    return f


# ------------------------------------------------------------------------------------------------ dispersion
def dispersed_model(trace_model, sensitivity, sca: int, x0: float, y0: float, kernel, continuum=None, lines=(),
                    sigma_kms: float = 60.0, shift=(0.0, 0.0)):
    """One synthetic source's dispersed image on a local box ``(r0, c0, array)`` in e-/s (None off the model).

    ``kernel`` is a :func:`contamination.morphology_kernel` ``(K, ox, oy)``; the point-source trace (row fluxes from
    :func:`row_flux` times the sensitivity) is deposited at the kernel origin and convolved with ``K``, as
    :func:`contamination.source_model` does for a flat spectrum.  ``shift`` = (dx, dy) moves the whole dispersed image
    on the detector by sub-pixel amounts (bilinear), e.g. to emulate trace-model errors.
    """

    from scipy.signal import fftconvolve

    K, ox, oy = kernel
    bx, by = x0 + ox, y0 + oy
    dxs, dys, wavs = trace_model.trace(sca, bx, by)
    if dxs.size < 2:
        return None
    counts = row_flux(wavs, continuum, lines, sigma_kms) * sensitivity(sca, wavs)
    ys = by + dys + float(shift[1])
    xs = bx + dxs + float(shift[0])
    fy, fx = np.floor(ys).astype(int), np.floor(xs).astype(int)
    wy, wx = ys - fy, xs - fx
    r0, c0 = int(fy.min()), int(fx.min())
    T = np.zeros((int(fy.max()) - r0 + 2, int(fx.max()) - c0 + 2))
    for dr, dc, wt in ((0, 0, (1 - wy) * (1 - wx)), (0, 1, (1 - wy) * wx), (1, 0, wy * (1 - wx)), (1, 1, wy * wx)):
        np.add.at(T, (fy - r0 + dr, fx - c0 + dc), counts * wt)
    local = np.clip(fftconvolve(T, K, mode="full"), 0.0, None)
    return r0, c0, local


def poisson_signal(local_rate, exptime: float, rng) -> np.ndarray:
    """A Poisson realisation of a source's own signal (e-/s; the frame already holds the sky and detector noise)."""

    t = float(exptime)
    return rng.poisson(np.clip(np.asarray(local_rate, float), 0.0, None) * t) / t


# ------------------------------------------------------------------------------------------------ injection on read
class OverlayPlane:
    """``base + add`` for the index operations the extraction uses (``plane[rows, cols]``, slices), read lazily:
    ``base`` may be a memory-mapped frame plane (only the indexed pixels are read); ``add`` is an in-memory array of
    the same shape.  ``mode="var"`` returns ``sqrt(base**2 + scale * max(add, 0))`` instead: an error plane plus the
    Poisson variance of an injected signal ``add`` (e-/s) when ``scale`` = 1 / exposure time."""

    def __init__(self, base, add, mode: str = "sum", scale: float = 1.0):
        self.base, self.add, self.mode, self.scale = base, add, mode, float(scale)
        self.shape = tuple(np.shape(base))
        self.dtype = np.result_type(getattr(base, "dtype", np.float32), np.float32)
        self.ndim = len(self.shape)

    def __getitem__(self, key):
        b = np.asarray(self.base[key], float)
        a = np.asarray(self.add[key], float)
        if self.mode == "var":
            return np.sqrt(b * b + self.scale * np.clip(a, 0.0, None))
        return b + a

    def __array__(self, dtype=None, copy=None):
        out = self[...]
        return out.astype(dtype) if dtype is not None else out

"""Contamination model (orders 0, 1 and 2) from the direct-image catalog.

Roman traces are ~850 px long and tilted by up to a few degrees, so in a deep
field a faint source's aperture is crossed by the spectra of neighbours offset
along the trace.  SAPPHIRES leans on median filtering and multiple
orientations; with a single roll that is not enough, so -- as aXe and grizli do
-- every catalogued source is dispersed with a flat f_nu spectrum at its
direct-image magnitude and a Gaussian cross-dispersion profile set by its
shape.  Besides order 1, the compact order-0 image (~40 rows, ~1700 px from
the source along -y, as bright per row as a good part of the order-1 peak)
and the faint order 2 are added when the trace backend provides them; an
order-0 knot crossing another spectrum otherwise looks like an emission line.
The model is stored per grism frame (``*_contam.fits``) and cut out alongside
each spectrum (``CONTAM2D``) after removing the source's own order-1 trace.
"""

from __future__ import annotations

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


def source_trace_counts(trace_model, sensitivity, sca, x0, y0, mag):
    """``(rows, x_centres, counts_per_row)`` for one source's order-1 trace (e-/s)."""

    dxs, dys, wavs = trace_model.trace(sca, x0, y0)
    if dxs.size < 2:
        return None
    dlam = np.abs(np.gradient(wavs)) * 1e4
    counts = flat_fnu_flambda(mag, wavs) * sensitivity(sca, wavs) * dlam
    return np.rint(y0 + dys).astype(int), x0 + dxs, counts


def deposit(model, rows, xc, counts, sigma, half: int = 4):
    """Add a Gaussian-profile trace into ``model`` (in place)."""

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
    good = (cols >= 0) & (cols < nx)
    np.add.at(model, (np.broadcast_to(rows[:, None], cols.shape)[good], cols[good]), vals[good])


def build_contamination_model(header, sca: int, catalog, trace_model, sensitivity, shape=(4088, 4088),
                              zeropoint_ab: float = 26.435, mag_limit: float = 27.0, extra_orders=()) -> np.ndarray:
    """Flat-f_nu model of every catalogued source's traces on one grism frame (e-/s).

    ``trace_model``/``sensitivity`` give order 1; ``extra_orders`` is a list of
    ``(trace_model, sensitivity)`` pairs for further orders (0 and 2).  Sources
    whose trace of a given order can reach the detector are included; the
    margins come from that order's trace extent at the detector centre.
    """

    from astropy.wcs import WCS

    model = np.zeros(shape, dtype=np.float64)
    x, y = WCS(header).world_to_pixel_values(np.asarray(catalog["RA"], float), np.asarray(catalog["DEC"], float))
    with np.errstate(invalid="ignore", divide="ignore"):
        mag = -2.5 * np.log10(np.asarray(catalog["kron_flux"], float)) + zeropoint_ab
    sigma = cross_sigma(catalog["a"], catalog["b"], catalog["theta"])
    bright = np.isfinite(mag) & (mag < mag_limit)
    for tm, sens in ((trace_model, sensitivity), *extra_orders):
        c = tm.curve(sca, shape[1] / 2.0, shape[0] / 2.0)
        x_lo, x_hi = float(np.min(c.dx)) - 100, float(np.max(c.dx)) + 100  # + field variation
        y_lo, y_hi = float(np.min(c.dy)) - 100, float(np.max(c.dy)) + 100
        near = bright & (x + x_hi > 0) & (x + x_lo < shape[1]) & (y + y_hi > 0) & (y + y_lo < shape[0])
        for i in np.where(near)[0]:
            out = source_trace_counts(tm, sens, sca, x[i], y[i], mag[i])
            if out is not None:
                deposit(model, *out, sigma=float(sigma[i]))
    return model.astype(np.float32)

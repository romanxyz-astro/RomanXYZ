"""Sky -> detector projection that cannot return spurious positions.

A frame WCS with SIP distortion (forward A/B order 5, inverse AP/BP order 3 for the Roman SCAs) is only valid near
its detector.  ``world_to_pixel_values`` of a position far off the detector (another SCA, or 0.5 deg away) does not
converge and returns a point ON the detector; without a guard 1.4-3.8% of the grism source-list entries (and
contamination models) of the commissioning fields landed there.  :func:`project_to_frame` guards every catalogue -> frame
projection with

1. a sky pre-cut: positions farther from the frame centre than the detector half-diagonal + ``margin_pix`` are not
   projected at all;
2. a round trip: ``pixel_to_world`` of the solution must come back within ``tol_arcsec`` of the input.

Rejected positions are returned as NaN, which every caller already treats as "not on this frame".
"""

from __future__ import annotations

import numpy as np

ROUNDTRIP_TOL_ARCSEC = 0.5
MARGIN_PIX = 3000.0       # beyond the detector edge: covers the source-list window (1100 px) and orders 0/2 (~2400 px)


def sky_sep_arcsec(ra1, dec1, ra2, dec2) -> np.ndarray:
    """Angular separation (arcsec, haversine)."""

    r1, d1, r2, d2 = (np.radians(np.asarray(v, float)) for v in (ra1, dec1, ra2, dec2))
    a = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))) * 3600.0


def _frame_geometry(wcs, shape):
    from astropy.wcs.utils import proj_plane_pixel_scales

    if shape is None:
        shape = wcs.array_shape if getattr(wcs, "array_shape", None) else (4088, 4088)
    ny, nx = (int(v) for v in shape)
    cra, cdec = (float(v) for v in wcs.pixel_to_world_values((nx - 1) / 2.0, (ny - 1) / 2.0))
    scale = float(np.mean(proj_plane_pixel_scales(wcs.celestial))) * 3600.0
    return nx, ny, cra, cdec, scale


def project_to_frame(wcs, ra, dec, shape=None, margin_pix: float = MARGIN_PIX, tol_arcsec: float = ROUNDTRIP_TOL_ARCSEC):
    """``(x, y)`` = ``wcs.world_to_pixel_values(ra, dec)`` with NaN where the position is not on this frame's sky.

    ``shape``: the frame's (ny, nx) (default: the WCS's own, else 4088 x 4088).  Positions farther from the frame
    centre than the half-diagonal + ``margin_pix`` (in arcsec through the pixel scale) are never projected; the others
    must survive a pixel -> world round trip within ``tol_arcsec``.
    """

    import warnings

    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    out_shape = np.broadcast(ra, dec).shape
    ra, dec = np.broadcast_to(ra, out_shape).ravel(), np.broadcast_to(dec, out_shape).ravel()
    x, y = np.full(ra.size, np.nan), np.full(ra.size, np.nan)
    nx, ny, cra, cdec, scale = _frame_geometry(wcs, shape)
    rmax = (0.5 * np.hypot(nx, ny) + float(margin_pix)) * scale
    k = np.flatnonzero(np.isfinite(ra) & np.isfinite(dec) & (sky_sep_arcsec(ra, dec, cra, cdec) <= rmax))
    if k.size:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            xk, yk = (np.asarray(v, float).ravel() for v in wcs.world_to_pixel_values(ra[k], dec[k]))
            rr, dd = (np.asarray(v, float).ravel() for v in wcs.pixel_to_world_values(xk, yk))
        ok = np.isfinite(xk) & np.isfinite(yk) & (sky_sep_arcsec(rr, dd, ra[k], dec[k]) <= float(tol_arcsec))
        x[k[ok]], y[k[ok]] = xk[ok], yk[ok]
    return x.reshape(out_shape), y.reshape(out_shape)

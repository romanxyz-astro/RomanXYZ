"""Direct-image cut-outs from the group's north-up mosaics (:mod:`romanxyz.imaging.mosaic`).

* :meth:`Mosaics.northup`: a north-up, east-left cut-out on the mosaic grid, with its WCS.
* :meth:`Mosaics.aligned`: the image resampled onto a 2-D spectrum's geometry (SAPPHIRES ``science/vi.aligned_cutout``):
  rows along the strip's cross-dispersion direction (+row toward position angle ``pa_row``), one row per strip
  pixel, the source on ``center_row``; columns along ``pa_col`` -- the direction of increasing wavelength on the
  sky, so a knot to the right of the source lands at longer wavelength in the spectrum.  Square, bilinear, NaN off
  the mosaic.
* :func:`strip_orientation`: ``(pa_row, pa_col, pixel_arcsec)`` of one exposure's strip from its 2-D product
  header (Jacobian ``JAC11..22`` = d(E, N)/d(x, y) at the source) and its wavelength table.

The mosaics are opened memory-mapped and only the window around a source is read.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS


class Mosaics:
    """The band mosaics of one group (``<group>/imaging/mosaics/*_mosaic.asdf``)."""

    def __init__(self, group_dir):
        self.dir = Path(group_dir) / "imaging" / "mosaics"
        self.paths = {p.name[: -len("_mosaic.asdf")]: p for p in sorted(self.dir.glob("*_mosaic.asdf"))}
        self._open = {}

    @property
    def bands(self) -> list[str]:
        from .workflow import BAND_PIVOT_UM

        return sorted(self.paths, key=lambda b: BAND_PIVOT_UM.get(b.upper(), 99.0))

    def __bool__(self):
        return bool(self.paths)

    def _get(self, band):
        if band not in self._open:
            import asdf

            af = asdf.open(self.paths[band], memmap=True)
            self._open[band] = (af, WCS(fits.Header(dict(af["wcs"]))), float(af["meta"]["pixel_scale_arcsec"]))
        return self._open[band]

    def close(self):
        for af, _, _ in self._open.values():
            af.close()
        self._open = {}

    def nearest_band(self, wave_um: float) -> str | None:
        from .workflow import BAND_PIVOT_UM

        return min(self.bands, key=lambda b: abs(BAND_PIVOT_UM.get(b.upper(), 99.0) - wave_um)) if self.paths else None

    def northup(self, band: str, ra: float, dec: float, half: int = 25):
        """``(image, header)``: (2 half + 1)^2 px north-up cut-out with its WCS header; NaN beyond the mosaic."""

        af, w, _ = self._get(band)
        data = af["data"]
        x, y = (float(v) for v in w.world_to_pixel_values(ra, dec))
        xi, yi = int(round(x)), int(round(y))
        n = 2 * half + 1
        out = np.full((n, n), np.nan, np.float32)
        ya, yb, xa, xb = yi - half, yi + half + 1, xi - half, xi + half + 1
        sy, sx = slice(max(ya, 0), min(yb, data.shape[0])), slice(max(xa, 0), min(xb, data.shape[1]))
        if sy.stop > sy.start and sx.stop > sx.start:
            out[sy.start - ya:sy.stop - ya, sx.start - xa:sx.stop - xa] = data[sy, sx]
        hdr = w.to_header()
        hdr["CRPIX1"], hdr["CRPIX2"] = hdr["CRPIX1"] - xa, hdr["CRPIX2"] - ya
        return out, hdr

    def aligned(self, band: str, ra: float, dec: float, pa_row: float, pa_col: float, n_rows: int = 21,
                center_row: float | None = None, pixel_arcsec: float | None = None):
        """Square cut-out on a strip's geometry (see the module docstring); None without coverage."""

        from scipy.ndimage import map_coordinates

        af, w, scale = self._get(band)
        data = af["data"]
        step = (pixel_arcsec or scale) / 3600.0
        center_row = (n_rows - 1) / 2.0 if center_row is None else float(center_row)
        rows = (np.arange(n_rows) - center_row) * step
        cols = (np.arange(n_rows) - (n_rows - 1) / 2.0) * step
        r, c = np.meshgrid(rows, cols, indexing="ij")
        tr, tc = np.deg2rad(pa_row), np.deg2rad(pa_col)
        cosd = np.cos(np.deg2rad(dec))
        ra_g = ra + (r * np.sin(tr) + c * np.sin(tc)) / cosd
        dec_g = dec + r * np.cos(tr) + c * np.cos(tc)
        x, y = w.world_to_pixel_values(ra_g.ravel(), dec_g.ravel())
        x, y = np.asarray(x), np.asarray(y)
        if not (np.isfinite(x).any() and np.isfinite(y).any()):
            return None
        xa, ya = max(int(np.floor(np.nanmin(x))) - 1, 0), max(int(np.floor(np.nanmin(y))) - 1, 0)
        xb, yb = min(int(np.ceil(np.nanmax(x))) + 2, data.shape[1]), min(int(np.ceil(np.nanmax(y))) + 2, data.shape[0])
        if xb <= xa or yb <= ya:
            return None
        win = np.asarray(data[ya:yb, xa:xb], float)
        img = map_coordinates(win, [y - ya, x - xa], order=1, cval=np.nan, prefilter=False).reshape(n_rows, n_rows)
        return img.astype(np.float32) if np.isfinite(img).any() else None


def strip_orientation(header, wave_table) -> tuple[float, float, float] | None:
    """``(pa_row, pa_col, pixel_arcsec)`` of one exposure's 2-D strip.

    Rows of RomanXYZ 2-D products run along detector +x (cross-dispersion) and columns along the trace (detector y);
    ``JAC11, JAC21`` = d(E, N)/dx and ``JAC12, JAC22`` = d(E, N)/dy [arcsec/px] at the source.  ``pa_col`` points
    along increasing wavelength (+y or -y, from the wavelength table).
    """

    try:
        j11, j12, j21, j22 = (float(header[k]) for k in ("JAC11", "JAC12", "JAC21", "JAC22"))
    except (KeyError, TypeError, ValueError):
        return None
    if not all(np.isfinite(v) for v in (j11, j12, j21, j22)):
        return None
    pa_row = float(np.degrees(np.arctan2(j11, j21)) % 360.0)
    sign = 1.0
    try:
        w, ys = np.asarray(wave_table["wavelength"], float), np.asarray(wave_table["ys"], float)
        sign = float(np.sign(np.median(np.gradient(w, ys)))) or 1.0
    except (KeyError, TypeError, ValueError):
        pass
    pa_col = float(np.degrees(np.arctan2(sign * j12, sign * j22)) % 360.0)
    return pa_row, pa_col, float(np.hypot(j11, j21))

"""Reader for RomanXYZ kinematic stamp products (``stamps_<group>_ID<id>.fits``).

Self-contained: it needs only numpy and astropy, so it can be copied into
another environment (e.g. a kinematics or lensing pipeline with different numpy/jax
pins).  See docs/implementation.md (section 4.3) for the file layout.

    from stamp_reader import read_stamps
    prod = read_stamps("stamps_group_001_ID12.fits")
    for st in prod.stamps:                       # one per (exposure, line)
        data, var, mask = st.combined(decontaminate=True, subtract_continuum=True)
        M = st.sky_to_pixel                      # stamp px per arcsec (xi east, eta north)
        x_line, y_line = st.line_pixel           # line centre in stamp pixels

Conventions
-----------
* Arrays are stored with FITS/numpy axis order ``[y, x]`` (detector rows,
  columns): ``arr[j, i]`` is detector pixel ``(x_orig + i, y_orig + j)``,
  0-based.  ``indexing="ij"`` in the accessors returns ``arr[i, j]``
  (first axis = x) instead.
* ``mask`` is True for *valid* pixels; invalid pixels are sanitised to
  ``data = 0`` and ``var = 1`` so they can enter a diagonal likelihood
  multiplied by the mask.
* Sky offsets are ``(xi, eta)`` in arcsec, xi towards east, eta north.  A sky
  offset maps to the stamp-pixel offset ``M @ (xi, eta)`` from the line pixel;
  a wavelength offset ``dlam`` (A) moves the light by ``(dxdlam, dydlam) * dlam``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DQ_DO_NOT_USE = 1
PLANES = ("SCI", "VAR", "DQ", "CONTAM", "CONTAMERR", "CONT", "CONTVAR")


def _orient(arr, indexing):
    if indexing == "ij":
        return np.swapaxes(arr, -1, -2)
    if indexing != "xy":
        raise ValueError("indexing must be 'xy' (arr[y, x], FITS) or 'ij' (arr[x, y])")
    return arr


@dataclass
class GrismStamp:
    """One native-pixel stamp: one exposure, one emission line."""

    sci: np.ndarray
    var: np.ndarray
    dq: np.ndarray
    contam: np.ndarray
    contam_err: np.ndarray
    cont: np.ndarray
    cont_var: np.ndarray
    meta: dict
    trace: dict
    psf: np.ndarray | None = None
    psf_oversample: int = 5
    pixel_scale: float = 0.11

    def combined(self, decontaminate: bool = True, subtract_continuum: bool = True, contam_in_variance: bool = True,
                 indexing: str = "xy"):
        """``(data, var, mask)``: the stamp with contamination and/or continuum removed.

        ``var`` is the pixel variance plus, for each model subtracted, its
        variance (``CONTAMERR**2``, ``CONTVAR``).  The contamination error is a
        systematic, correlated along the trace and between exposures; set
        ``contam_in_variance=False`` to model it separately.  The continuum is
        measured on the decontaminated image, so ``decontaminate=False,
        subtract_continuum=True`` leaves the neighbours' light in.
        """

        data = np.array(self.sci, float)
        var = np.array(self.var, float)
        if decontaminate:
            data = data - self.contam
            if contam_in_variance:
                var = var + np.asarray(self.contam_err, float) ** 2
        if subtract_continuum:
            data = data - self.cont
            var = var + np.nan_to_num(self.cont_var, nan=0.0)
        mask = ((self.dq & DQ_DO_NOT_USE) == 0) & np.isfinite(data) & np.isfinite(var) & (var > 0)
        data = np.where(mask, data, 0.0)
        var = np.where(mask, var, 1.0)
        return _orient(data, indexing), _orient(var, indexing), _orient(mask, indexing)

    def image_pars(self, indexing: str = "ij") -> dict:
        """Shape / indexing / pixel scale of the stamp, as kl_pipe's ``ImagePars`` expects (pixels are detector axes)."""

        ny, nx = self.sci.shape
        return {"shape": (nx, ny) if indexing == "ij" else (ny, nx), "indexing": indexing, "pixel_scale": self.pixel_scale}

    @property
    def line_pixel(self) -> tuple[float, float]:
        """Trace centre at the line's observed wavelength, in stamp pixels ``(x, y)``."""

        return (self.meta["xline"] - self.meta["x_orig"], self.meta["yline"] - self.meta["y_orig"])

    @property
    def sky_to_pixel(self) -> np.ndarray:
        """``M = T J^-1``: stamp-pixel offset per sky offset ``(xi, eta)`` [px / arcsec]."""

        return np.array([[self.meta["m11"], self.meta["m12"]], [self.meta["m21"], self.meta["m22"]]], float)

    @property
    def pixel_to_sky(self) -> np.ndarray:
        """``J`` = d(xi, eta)/d(x, y) of the direct image at the source [arcsec / px]."""

        return np.array([[self.meta["jac11"], self.meta["jac12"]], [self.meta["jac21"], self.meta["jac22"]]], float)

    @property
    def trace_jacobian(self) -> np.ndarray:
        """``T`` at the line: d(trace position)/d(source position)."""

        return np.array([[self.meta["t11"], self.meta["t12"]], [self.meta["t21"], self.meta["t22"]]], float)

    @property
    def dispersion(self) -> np.ndarray:
        """``(dx/dlambda, dy/dlambda)`` at the line [px / A]."""

        return np.array([self.meta["dxdlam"], self.meta["dydlam"]], float)

    def predict_pixel(self, xi, eta, dlam_A=0.0):
        """Stamp pixel ``(x, y)`` of light at sky offset ``(xi, eta)`` [arcsec] and wavelength offset ``dlam_A`` from the line."""

        off = self.sky_to_pixel @ np.vstack([np.ravel(xi), np.ravel(eta)])
        x0, y0 = self.line_pixel
        return x0 + off[0] + self.meta["dxdlam"] * np.ravel(dlam_A), y0 + off[1] + self.meta["dydlam"] * np.ravel(dlam_A)


@dataclass
class StampProduct:
    header: dict
    stamps: list[GrismStamp]
    quicklook: list[dict] = field(default_factory=list)

    def select(self, line: str | None = None, roll_index: int | None = None, exposure: int | None = None) -> list[GrismStamp]:
        out = self.stamps
        if line is not None:
            out = [s for s in out if s.meta["line"] == line]
        if exposure is not None:
            out = [s for s in out if int(s.meta["exposure"]) == exposure]
        if roll_index is not None:
            out = [s for s in out if int(s.meta["roll_index"]) == roll_index]
        return out

    @property
    def lines(self) -> list[str]:
        return sorted({s.meta["line"] for s in self.stamps})


def read_stamps(path) -> StampProduct:
    from astropy.io import fits

    with fits.open(path) as h:
        header = {k: h[0].header[k] for k in h[0].header if k not in ("COMMENT", "HISTORY", "")}
        if "STAMPS" not in h:
            return StampProduct(header, [])
        cubes = {name: np.asarray(h[name].data) for name in PLANES}
        psf = np.asarray(h["PSF"].data, float) if "PSF" in h else None
        os_ = int(h["PSF"].header.get("OVERSAMP", 5)) if "PSF" in h else 5
        meta = h["STAMPS"].data
        names = meta.columns.names
        trace = h["TRACE"].data
        tnames = [n for n in trace.columns.names if n != "stamp"]
        stamps = []
        for k in range(len(meta)):
            m = {n: (meta[n][k].item() if hasattr(meta[n][k], "item") else meta[n][k]) for n in names}
            m = {n: (v.strip() if isinstance(v, str) else v) for n, v in m.items()}
            sel = trace["stamp"] == k
            stamps.append(GrismStamp(sci=cubes["SCI"][k].astype(float), var=cubes["VAR"][k].astype(float), dq=cubes["DQ"][k].astype(int),
                                     contam=cubes["CONTAM"][k].astype(float), contam_err=cubes["CONTAMERR"][k].astype(float),
                                     cont=cubes["CONT"][k].astype(float), cont_var=cubes["CONTVAR"][k].astype(float), meta=m,
                                     trace={n: np.asarray(trace[n][sel]) for n in tnames},
                                     psf=None if psf is None else psf[k], psf_oversample=os_,
                                     pixel_scale=float(header.get("PIXSCALE", 0.11))))
        ql = []
        if "QL_INDEX" in h:
            idx = h["QL_INDEX"].data
            for k in range(len(idx)):
                row = {n: idx[n][k] for n in idx.columns.names}
                row.update({name.lower(): np.asarray(h[f"QL_{name}"].data[k], float) for name in ("SCI", "VAR", "CONTAM", "CONT")})
                ql.append(row)
    return StampProduct(header, stamps, ql)

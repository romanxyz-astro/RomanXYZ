"""Spectral-trace models for the Roman WFI grism.

This replaces the F. Sun NIRCam polynomial tables used by SAPPHIRES
(``grism_conf_preparation``).  A trace model answers one question: for a
source at undispersed detector position ``(x0, y0)`` on SCA ``sca``, where do
the order-1 photons of wavelength ``lambda`` land?

Conventions (everywhere in RomanXYZ):

* Pixel coordinates are 0-indexed NumPy positions, ``x`` = column, ``y`` = row,
  pixel centres on integers.  Backends convert to their own convention.
* Roman disperses along +y (wavelength increases with row), so extraction uses
  the SAPPHIRES GRISMC branch: one sample per detector row.
* Wavelengths are microns.

Two backends:

``optical_model``
    The roman_disperser optical model (SCA -> FPA -> MPA -> SCA).  Default for
    real data and for anything simulated with roman_disperser.
``axe_conf``
    aXe ``.conf`` trace/dispersion polynomials, needed for the Wang et al. 2022
    HLSS simulations, which were made with aXeSIM.  aXeSIM disperses along x,
    so the simulation team rotated inputs and outputs by 90 degrees; the
    mapping between the Roman frame and the aXe frame is configurable and was
    fixed empirically on bright stars (see ``scripts/validate_trace.py``).

Either backend can carry a per-SCA :class:`TraceOffsets` correction measured by
``tracecal.py`` (trace self-calibration).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Science-pixel size of a Roman H4RG SCA.
DETECTOR_NPIX = 4088


@dataclass(frozen=True)
class TraceCurve:
    """A trace sampled finely in wavelength, relative to the source position."""

    dx: np.ndarray  # cross-dispersion offset (pixels)
    dy: np.ndarray  # along-dispersion offset (pixels), increasing with wavelength
    wave: np.ndarray  # microns


@dataclass
class TraceOffsets:
    """Per-SCA trace correction from self-calibration (pixels).

    Each SCA carries a linear field model ``c0 + cx * x/4088 + cy * y/4088``
    for the cross-dispersion (``dx``) and along-dispersion (``dy``) offsets.
    """

    dx: dict = field(default_factory=dict)  # sca -> (c0, cx, cy)
    dy: dict = field(default_factory=dict)
    dy_sigma: dict = field(default_factory=dict)  # sca -> 1-sigma error of the fitted dy zero point (pix)

    def get(self, sca: int, x: float = 2044.0, y: float = 2044.0) -> tuple[float, float]:
        out = []
        for coeffs in (self.dx.get(int(sca)), self.dy.get(int(sca))):
            if coeffs is None:
                out.append(0.0)
            else:
                c0, cx, cy = coeffs
                out.append(float(c0 + cx * x / DETECTOR_NPIX + cy * y / DETECTOR_NPIX))
        return out[0], out[1]

    @classmethod
    def read(cls, path: str | Path | None) -> "TraceOffsets":
        if not path or not Path(path).exists():
            return cls()
        from astropy.table import Table

        table = Table.read(path, format="ascii.ecsv")
        dx, dy, dys = {}, {}, {}
        for row in table:
            sca = int(row["sca"])
            dx[sca] = (float(row["dx_c0"]), float(row["dx_cx"]), float(row["dx_cy"]))
            dy[sca] = (float(row["dy_c0"]), float(row["dy_cx"]), float(row["dy_cy"]))
            if "dy_rms" in table.colnames:
                n = max(int(row["n_used_dy"]) if "n_used_dy" in table.colnames else 1, 1)
                dys[sca] = float(row["dy_rms"]) / np.sqrt(n)
        return cls(dx=dx, dy=dy, dy_sigma=dys)


class TraceModel:
    """Common interface; subclasses implement :meth:`curve`."""

    name = "base"

    def __init__(self, wave_range=(0.95, 1.95), offsets: TraceOffsets | None = None, sigma_dy_pix: float = 1.0):
        self.wave_range = tuple(float(v) for v in wave_range)
        self.offsets = offsets or TraceOffsets()
        self.sigma_dy_pix = float(sigma_dy_pix)

    def sigma_dy(self, sca: int) -> float:
        """1-sigma along-dispersion zero-point uncertainty of this trace model on ``sca`` (pixels).

        The self-calibration's statistical error when offsets for ``sca`` are
        applied, else the configured ``sigma_dy_pix`` (an assumption about the
        uncalibrated model; set 0 for simulations made with the same model).
        """

        return float(self.offsets.dy_sigma.get(int(sca), self.sigma_dy_pix))

    def curve(self, sca: int, x0: float, y0: float) -> TraceCurve:  # pragma: no cover - abstract
        raise NotImplementedError

    def trace(self, sca: int, x0: float, y0: float):
        """Return ``dxs, dys, wavs`` sampled on integer detector rows.

        Same contract as SAPPHIRES ``grism_conf_preparation`` for pupil C:
        ``y0 + dys`` is an integer row for every sample.
        """

        curve = self.curve(sca, x0, y0)
        off_x, off_y = self.offsets.get(sca, x0, y0)
        keep = (curve.wave >= self.wave_range[0]) & (curve.wave <= self.wave_range[1])
        dy = curve.dy[keep] + off_y
        dx = curve.dx[keep] + off_x
        wave = curve.wave[keep]
        if dy.size < 2:
            return np.array([]), np.array([]), np.array([])
        order = np.argsort(dy)
        dy, dx, wave = dy[order], dx[order], wave[order]
        rows = np.arange(np.ceil(y0 + dy[0]), np.floor(y0 + dy[-1]) + 1)
        dys = rows - y0
        return np.interp(dys, dy, dx), dys, np.interp(dys, dy, wave)

    def trace_extent(self, sca: int, x: np.ndarray, y: np.ndarray):
        """Blue and red trace end points for many sources: ``(xb, yb, xr, yr)``."""

        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        out = np.full((4, x.size), np.nan)
        for i, (xi, yi) in enumerate(zip(x, y)):
            dxs, dys, _ = self.trace(sca, xi, yi)
            if dxs.size:
                out[:, i] = xi + dxs[0], yi + dys[0], xi + dxs[-1], yi + dys[-1]
        return tuple(out)

    def dispersion(self, sca: int, x0: float, y0: float, wave_um: float = 1.5) -> float:
        """Local dispersion in Angstrom per pixel at ``wave_um``."""

        _, dys, wavs = self.trace(sca, x0, y0)
        dwdy = np.gradient(wavs, dys)
        return float(np.interp(wave_um, wavs, dwdy) * 1e4)


# ---------------------------------------------------------------------------
# aXe .conf backend
# ---------------------------------------------------------------------------


def read_axe_conf(path: str | Path) -> dict:
    """Parse the beam-A keywords of an aXe configuration file."""

    conf: dict[str, list[float] | str] = {}
    for raw in Path(path).read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split(";")[0].split()
        key, values = parts[0], parts[1:]
        try:
            conf[key] = [float(v) for v in values]
        except ValueError:
            conf[key] = " ".join(values)
    return conf


def _field_poly(coeffs, x, y) -> float:
    """aXe 2-D field dependence: c0 + c1 x + c2 y + c3 x^2 + c4 x y + c5 y^2 + ..."""

    terms = [1.0, x, y, x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3]
    return float(sum(c * t for c, t in zip(coeffs, terms)))


class AxeConfTrace(TraceModel):
    """Trace from aXe ``Roman.det<N>.*.conf`` files (Wang et al. 2022 sims).

    aXeSIM disperses along its own x axis; the simulation team rotated inputs
    and outputs by 90 degrees.  Fitted on 65 bright-star traces across all 18
    SCAs (``scripts/validate_trace.py``), the mapping is:

    * field dependence evaluated at the Roman 1-indexed pixel ``(x + 1, y + 1)``;
    * along dispersion ``dy = -dxa`` (aXe dispersion axis runs against +y);
    * cross dispersion ``dx = +dya``.

    Residuals: 0.05 px rms in trace offset, 3e-4 in slope.
    """

    name = "axe_conf"

    def __init__(self, conf_dir: str | Path, pattern: str = "Roman.det{sca}.*.conf", step: float = 0.25, **kwargs):
        super().__init__(**kwargs)
        self.conf_dir = Path(conf_dir)
        self.pattern = pattern
        self.step = float(step)
        self._confs: dict[int, dict] = {}

    def conf(self, sca: int) -> dict:
        sca = int(sca)
        if sca not in self._confs:
            matches = sorted(self.conf_dir.glob(self.pattern.format(sca=sca)))
            if not matches:
                raise FileNotFoundError(f"No aXe conf for SCA{sca} in {self.conf_dir}")
            self._confs[sca] = read_axe_conf(matches[0])
        return self._confs[sca]

    def sensitivity_file(self, sca: int) -> Path:
        return self.conf_dir / str(self.conf(sca)["SENSITIVITY_A"])

    def curve(self, sca: int, x0: float, y0: float) -> TraceCurve:
        conf = self.conf(sca)
        xa, ya = x0 + 1.0, y0 + 1.0  # field dependence in Roman 1-indexed pixels
        n_dydx = int(conf["DYDX_ORDER_A"][0])
        n_disp = int(conf["DISP_ORDER_A"][0])
        dydx = [_field_poly(conf[f"DYDX_A_{i}"], xa, ya) for i in range(n_dydx + 1)]
        dldp = [_field_poly(conf[f"DLDP_A_{i}"], xa, ya) for i in range(n_disp + 1)]
        lo, hi = conf["BEAMA"][:2]
        dxa = np.arange(lo, hi + self.step, self.step)
        dya = np.polyval(dydx[::-1], dxa)
        # Path length along the trace, signed like dxa (aXe convention).
        slope = np.polyval(np.polyder(np.asarray(dydx[::-1])), dxa) if n_dydx >= 1 else np.zeros_like(dxa)
        ds = np.sqrt(1.0 + slope**2)
        path = np.concatenate([[0.0], np.cumsum(0.5 * (ds[1:] + ds[:-1]) * np.diff(dxa))])
        path -= np.interp(0.0, dxa, path)
        wave = np.polyval(dldp[::-1], path) / 1e4
        x_off = float(conf.get("XOFF_A", [0.0])[0])
        y_off = float(conf.get("YOFF_A", [0.0])[0])
        # Back to the Roman frame: dispersion along -xa  ==  +y; cross axis ya == x.
        return TraceCurve(dx=dya + y_off, dy=-(dxa + x_off), wave=wave)


# ---------------------------------------------------------------------------
# roman_disperser optical-model backend
# ---------------------------------------------------------------------------


class OpticalModelTrace(TraceModel):
    """Trace from the roman_disperser optical model (order 1 by default)."""

    name = "optical_model"

    def __init__(self, model_path: str | Path | None = None, order: str = "1", wave_step: float = 0.0005, **kwargs):
        super().__init__(**kwargs)
        self.model_path = model_path
        self.order = str(order)
        self.wave_grid = np.arange(0.9, 2.0 + wave_step, wave_step)
        self._funcs: dict[int, object] = {}
        self._model = None

    def __getstate__(self):
        # Compiled JAX functions do not pickle; workers rebuild them on first use.
        state = self.__dict__.copy()
        state["_funcs"], state["_model"] = {}, None
        return state

    def _load_model(self):
        if self._model is None:
            from roman_disperser import paths
            from roman_disperser.optical_model import RomanOpticalModel

            path = self.model_path or paths.optical_model_path()
            self._model = RomanOpticalModel(str(path))
        return self._model

    def _func(self, sca: int):
        sca = int(sca)
        if sca not in self._funcs:
            import jax
            import jax.numpy as jnp
            from roman_disperser import optical_model_jax as omj

            payload = omj.make_sca_payload(self._load_model(), sca=sca, order=self.order)
            wl = jnp.asarray(self.wave_grid)
            n_wave = wl.shape[0]

            @jax.jit
            def disperse(x1, y1):
                # trace_beam is element-wise (one wavelength per point), so
                # broadcast every source against the whole wavelength grid.
                xfpa, yfpa = omj.sca_to_fpa(payload, x1, y1)
                n_src = xfpa.shape[0]
                xf = jnp.repeat(xfpa, n_wave)
                yf = jnp.repeat(yfpa, n_wave)
                wave = jnp.tile(wl, n_src)
                xmpa, ympa = omj.trace_beam(payload, xf, yf, wave)
                xs, ys = omj.mpa_to_sca(payload, xmpa, ympa)
                return xs.reshape(n_src, n_wave), ys.reshape(n_src, n_wave)

            self._funcs[sca] = disperse
        return self._funcs[sca]

    def curves(self, sca: int, x0, y0):
        """Vectorised: dispersed positions for many sources, shape (N, n_wave)."""

        x1 = np.atleast_1d(np.asarray(x0, dtype=np.float32)) + 1.0
        y1 = np.atleast_1d(np.asarray(y0, dtype=np.float32)) + 1.0
        xs, ys = self._func(sca)(x1, y1)
        return np.asarray(xs) - 1.0, np.asarray(ys) - 1.0

    def curve(self, sca: int, x0: float, y0: float) -> TraceCurve:
        xs, ys = self.curves(sca, x0, y0)
        return TraceCurve(dx=xs[0] - x0, dy=ys[0] - y0, wave=self.wave_grid.copy())

    def trace_extent(self, sca: int, x, y):
        xs, ys = self.curves(sca, x, y)
        keep = (self.wave_grid >= self.wave_range[0]) & (self.wave_grid <= self.wave_range[1])
        ib, ir = np.where(keep)[0][[0, -1]]
        offs = np.array([self.offsets.get(sca, xi, yi) for xi, yi in zip(np.atleast_1d(x), np.atleast_1d(y))]).reshape(-1, 2)
        return xs[:, ib] + offs[:, 0], ys[:, ib] + offs[:, 1], xs[:, ir] + offs[:, 0], ys[:, ir] + offs[:, 1]


def build_trace_model(config: dict) -> TraceModel:
    """Construct a backend from the ``grism.trace`` config section."""

    config = dict(config or {})
    backend = str(config.pop("backend", "optical_model")).lower()
    offsets = TraceOffsets.read(config.pop("offsets_file", None))
    wave_range = tuple(config.pop("wave_range_um", (0.95, 1.95)))
    sigma_dy = float(config.pop("sigma_dy_pix", 1.0))
    # The merged config carries both backends' keys; pass each only its own.
    if backend == "axe_conf":
        extra = {k: config[k] for k in ("pattern", "step") if k in config}
        return AxeConfTrace(config["conf_dir"], offsets=offsets, wave_range=wave_range, sigma_dy_pix=sigma_dy, **extra)
    if backend == "optical_model":
        extra = {k: config[k] for k in ("order", "wave_step") if k in config}
        return OpticalModelTrace(config.get("model_path"), offsets=offsets, wave_range=wave_range, sigma_dy_pix=sigma_dy, **extra)
    raise ValueError(f"Unknown trace backend {backend!r}; choose axe_conf or optical_model")


def sca_from_name(text: str) -> int | None:
    match = re.search(r"(?:SCA|wfi)0?(\d{1,2})", str(text), flags=re.IGNORECASE)
    return int(match.group(1)) if match else None

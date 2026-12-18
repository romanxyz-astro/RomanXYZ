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

Three backends:

``optical_model``
    The roman_disperser optical model (SCA -> FPA -> MPA -> SCA; pre-flight
    delivery).  Default, and the model of the roman_disperser simulations.
``gdps``
    The official in-flight WFI grism optical model of the Roman SSC GDPS
    pipeline (``roman_gdps_optical_model``; optional dependency).  Used for
    flight data (``configs/flight.yaml``).
``axe_conf``
    aXe ``.conf`` trace/dispersion polynomials, needed for the Wang et al. 2022
    HLSS simulations, which were made with aXeSIM.  aXeSIM disperses along x,
    so the simulation team rotated inputs and outputs by 90 degrees; the
    mapping between the Roman frame and the aXe frame is configurable and was
    fixed empirically on bright stars (see ``scripts/validation/validate_trace.py``).

Either backend can carry a per-SCA :class:`TraceOffsets` correction measured by
``tracecal.py`` (trace self-calibration).
"""

from __future__ import annotations

import re
from collections import OrderedDict
import copy
from dataclasses import dataclass, field, replace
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


def field_value(coeffs, x, y):
    """Field model ``c0 + cx u + cy v [+ cxx u^2 + cxy u v + cyy v^2]`` with ``u, v = x, y / 4088``."""

    u, v = np.asarray(x, float) / DETECTOR_NPIX, np.asarray(y, float) / DETECTOR_NPIX
    c = tuple(coeffs) + (0.0,) * (6 - len(coeffs))
    return c[0] + c[1] * u + c[2] * v + c[3] * u * u + c[4] * u * v + c[5] * v * v


#: tracecal statuses whose offsets are applied
APPLIED_STATUSES = ("quadratic", "linear", "constant")


@dataclass
class TraceOffsets:
    """Per-SCA trace correction from self-calibration (pixels).

    Each SCA carries a field model (:func:`field_value`: constant, linear or quadratic in position)
    for the cross-dispersion (``dx``) and along-dispersion (``dy``) offsets.  ``frame`` adds one constant
    per grism exposure (its pointing offset relative to the direct-image catalog, ``trace_offsets_frames.ecsv``);
    :meth:`for_frame` binds one exposure's constant, which :meth:`get` then adds.
    """

    dx: dict = field(default_factory=dict)  # sca -> (c0, cx, cy)
    dy: dict = field(default_factory=dict)
    dy_sigma: dict = field(default_factory=dict)  # sca -> 1-sigma along-dispersion error of a source (pix)
    default_sigma: float | None = None  # for SCAs without calibrators, when a calibration ran
    frame: dict = field(default_factory=dict)  # frame key -> (dx, dy) constant of that exposure
    bound: tuple = (0.0, 0.0)                  # the constant of the exposure bound by for_frame

    def get(self, sca: int, x: float = 2044.0, y: float = 2044.0) -> tuple[float, float]:
        out = []
        for coeffs, const in zip((self.dx.get(int(sca)), self.dy.get(int(sca))), self.bound):
            out.append((0.0 if coeffs is None else float(field_value(coeffs, x, y))) + const)
        return out[0], out[1]

    def for_frame(self, path) -> "TraceOffsets":
        """These offsets with the constant of the grism exposure ``path`` (any of its file names) bound."""

        return replace(self, bound=self.frame.get(frame_key(path), (0.0, 0.0)))

    @classmethod
    def read(cls, path: str | Path | None, apply: bool = True) -> "TraceOffsets":
        """Offsets from ``trace_offsets.ecsv``.

        ``apply=False`` keeps only the wavelength errors (``dy_sigma_raw``, what the
        uncorrected model is off by) and no correction.  SCAs the calibration
        ``rejected`` get no correction and their raw error either way; ``small`` SCAs get no field but their
        exposures' constants, which tracecal measures from the raw star offsets there (the SCA's mean offset
        included: a visit-wide pointing offset is corrected even where the model needs no field).
        """

        if not path or not Path(path).exists():
            return cls()
        from astropy.table import Table

        table = Table.read(path, format="ascii.ecsv")
        new_format = "status" in table.colnames
        dx, dy, dys, with_frames = {}, {}, {}, set()
        for row in table:
            sca = int(row["sca"])
            if apply and new_format and str(row["status"]) in APPLIED_STATUSES + ("small",):
                with_frames.add(sca)          # per-exposure constants apply on a small field too (good base model)
            if new_format:
                use = apply and str(row["status"]) in APPLIED_STATUSES
                sig = float(row["dy_sigma"] if use else row["dy_sigma_raw"])
                if np.isfinite(sig):             # no measurement at all: the default applies
                    dys[sca] = sig
                if not use:
                    continue
            elif not apply:
                continue
            dx[sca], dy[sca] = (tuple(float(row[f"{q}_{t}"]) if f"{q}_{t}" in table.colnames else 0.0
                                      for t in ("c0", "cx", "cy", "cxx", "cxy", "cyy")) for q in ("dx", "dy"))
            if not new_format and "dy_rms" in table.colnames:
                n = max(int(row["n_used_dy"]) if "n_used_dy" in table.colnames else 1, 1)
                dys[sca] = float(row["dy_rms"]) / np.sqrt(n)
        finite = [v for v in dys.values() if np.isfinite(v)]
        default = float(np.median(finite)) if new_format and finite else None
        frames = {}
        fpath = Path(path).with_name("trace_offsets_frames.ecsv")
        if fpath.exists():
            for row in Table.read(fpath, format="ascii.ecsv"):
                if int(row["sca"]) in with_frames:
                    frames[str(row["frame"])] = (float(row["dx"]), float(row["dy"]))
        return cls(dx=dx, dy=dy, dy_sigma=dys, default_sigma=default, frame=frames)


def frame_key(path) -> str:
    """The grism exposure a file belongs to: its stem without the pipeline's suffixes (``_prep``, ``_contam``, ...)."""

    stem = Path(str(path)).name.split(".")[0]
    return re.sub(r"_(prep|bkgsub|contam|contam_spectra|sources)$", "", stem)


def _interp_linear_ends(x, xp, fp, n_end: int = 5):
    """``np.interp`` that continues the end slopes (over ``n_end`` samples) instead of holding the end values."""

    out = np.interp(x, xp, fp)
    if xp.size >= 2:
        k = min(n_end, xp.size - 1)
        lo, hi = x < xp[0], x > xp[-1]
        out[lo] = fp[0] + (x[lo] - xp[0]) * (fp[k] - fp[0]) / (xp[k] - xp[0])
        out[hi] = fp[-1] + (x[hi] - xp[-1]) * (fp[-1] - fp[-1 - k]) / (xp[-1] - xp[-1 - k])
    return out


class TraceModel:
    """Common interface; subclasses implement :meth:`curve`."""

    name = "base"

    def __init__(self, wave_range=(0.95, 1.95), offsets: TraceOffsets | None = None, sigma_dy_pix: float = 1.0):
        self.wave_range = tuple(float(v) for v in wave_range)
        self.offsets = offsets or TraceOffsets()
        self.sigma_dy_pix = float(sigma_dy_pix)

    def sigma_dy(self, sca: int) -> float:
        """1-sigma along-dispersion (wavelength zero-point) uncertainty of a source on ``sca`` (pixels).

        From the trace calibration when it ran: the calibrators' residual scatter
        when its correction is applied, their scatter about zero when it is not
        (or the SCA was rejected), and the median over SCAs for an SCA without
        calibrators.  Otherwise the configured ``sigma_dy_pix`` (an assumption
        about the uncalibrated model; set 0 for simulations made with the same model).
        """

        fallback = self.offsets.default_sigma if self.offsets.default_sigma is not None else self.sigma_dy_pix
        return float(self.offsets.dy_sigma.get(int(sca), fallback))

    def __copy__(self):
        # A shallow copy shares the loaded models and compiled curve functions.  The default copy goes through
        # __getstate__, which drops them for pickling, so every per-frame copy would reload and recompile the model.
        out = type(self).__new__(type(self))
        out.__dict__.update(self.__dict__)
        return out

    def for_frame(self, path) -> "TraceModel":
        """This model with the per-exposure constant of grism exposure ``path`` (shares the curve caches)."""

        if not self.offsets.frame:
            return self
        out = copy.copy(self)
        out.offsets = self.offsets.for_frame(path)
        return out

    def bind_pointing(self, path) -> "TraceModel":
        """This model bound to the pointing of grism exposure ``path`` (backends that place traces from the sky
        position, ``gdps``); the others are returned unchanged.  :meth:`for_frame` binds it too."""

        return self

    def curve(self, sca: int, x0: float, y0: float) -> TraceCurve:  # pragma: no cover - abstract
        raise NotImplementedError

    def trace(self, sca: int, x0: float, y0: float):
        """Return ``dxs, dys, wavs`` sampled on integer detector rows.

        Same contract as SAPPHIRES ``grism_conf_preparation`` for pupil C:
        ``y0 + dys`` is an integer row for every sample.

        The calibration offsets are applied the way ``tracecal`` measures them:
        ``dx`` moves the trace across the dispersion at each detector row, and
        ``dy`` relabels the wavelengths along it (row ``y`` gets the model's
        wavelength at ``y - dy``).  Sliding the whole curve by ``dy`` instead would
        also move a tilted trace sideways by slope x ``dy`` (a few pixels for
        offsets of ~100 px).
        """

        curve = self.curve(sca, x0, y0)
        off_x, off_y = self.offsets.get(sca, x0, y0)
        order = np.argsort(curve.dy)
        dy, dx, wave = curve.dy[order], curve.dx[order], curve.wave[order]
        keep = (wave >= self.wave_range[0]) & (wave <= self.wave_range[1])
        if keep.sum() < 2:
            return np.array([]), np.array([]), np.array([])
        lo, hi = dy[keep][0] + off_y, dy[keep][-1] + off_y
        rows = np.arange(np.ceil(y0 + lo), np.floor(y0 + hi) + 1)
        dys = rows - y0
        return _interp_linear_ends(dys, dy, dx) + off_x, dys, np.interp(dys - off_y, dy, wave)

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
    SCAs (``scripts/validation/validate_trace.py``), the mapping is:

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


CURVE_CACHE = 256       # curves kept per process (OpticalModelTrace.curve), shared by every model of the same file
_CURVES: OrderedDict = OrderedDict()


class OpticalModelTrace(TraceModel):
    """Trace from the roman_disperser optical model (order 1 by default).

    ``model_path`` may contain ``{sca}`` (e.g. ``..._SCA{sca}.yaml``): one model file per SCA, each in
    roman_disperser's format (e.g. an in-flight model rebuilt SCA by SCA).
    """

    name = "optical_model"

    def __init__(self, model_path: str | Path | None = None, order: str = "1", wave_step: float = 0.0005, **kwargs):
        super().__init__(**kwargs)
        self.model_path = model_path
        self.order = str(order)
        self.wave_grid = np.arange(0.9, 2.0 + wave_step, wave_step)
        self._funcs: dict[int, object] = {}
        self._model = {}

    def __getstate__(self):
        # Compiled JAX functions do not pickle; workers rebuild them on first use.
        state = self.__dict__.copy()
        state["_funcs"], state["_model"] = {}, {}
        state.pop("_order1", None)
        state.pop("_curve_lru", None)
        return state

    def trace(self, sca: int, x0: float, y0: float):
        """Order 1: as :meth:`TraceModel.trace`.  Other orders (0, 2): the calibration measured on order 1 is a
        translation of the whole dispersed image -- across ``dx + s1 dy`` (``s1`` the order-1 trace slope at the
        source; ``dx`` is measured at a fixed row of the tilted order-1 trace) and along ``dy`` -- so these orders
        are moved rigidly by it, wavelengths unchanged.  (Relabelling them instead leaves order 0 off by s1 dy across --
        tens of px for offsets of a few hundred px -- and its compact images then pose as lines in other spectra.)"""

        off_x, off_y = self.offsets.get(sca, x0, y0)
        if self.order == "1" or (off_x == 0.0 and off_y == 0.0):
            return super().trace(sca, x0, y0)
        curve = self.curve(sca, x0, y0)
        order = np.argsort(curve.dy)
        dy, dx, wave = curve.dy[order], curve.dx[order], curve.wave[order]
        keep = (wave >= self.wave_range[0]) & (wave <= self.wave_range[1])
        if keep.sum() < 2:
            return np.array([]), np.array([]), np.array([])
        tx = off_x + self._order1_slope(sca, x0, y0) * off_y
        rows = np.arange(np.ceil(y0 + dy[keep][0] + off_y), np.floor(y0 + dy[keep][-1] + off_y) + 1)
        dys = rows - y0
        return np.interp(dys - off_y, dy, dx) + tx, dys, np.interp(dys - off_y, dy, wave)

    def _cache_tag(self):
        return ""                      # curves depend on the bound exposure (gdps): part of the cache key

    def _order1_slope(self, sca: int, x0: float, y0: float) -> float:
        if getattr(self, "_order1", None) is None:
            self._order1 = type(self)(self.model_path, order="1", wave_range=(1.0, 1.9))
        c = self._order1.curve(sca, x0, y0)
        if c.dy.size < 3:
            return 0.0
        o = np.argsort(c.dy)
        return float(np.median(np.gradient(c.dx[o], c.dy[o])))

    def _load_model(self, sca: int | None = None):
        from roman_disperser import paths

        path = str(self.model_path or paths.optical_model_path())
        if "{sca" in path:
            path = path.format(sca=int(sca))
        if path not in self._model:
            from roman_disperser.optical_model import RomanOpticalModel

            self._model[path] = RomanOpticalModel(path)
        return self._model[path]

    def _func(self, sca: int):
        sca = int(sca)
        if sca not in self._funcs:
            import jax
            import jax.numpy as jnp
            from roman_disperser import optical_model_jax as omj

            payload = omj.make_sca_payload(self._load_model(sca), sca=sca, order=self.order)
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
        # The same positions are traced repeatedly (a source's trace and its contamination model, orders 0 and 2
        # both taking the order-1 slope from their own order-1 model, the refinement pass), so the last CURVE_CACHE
        # curves are kept, keyed by model file, order and grid as well: every model instance of the same file shares
        # them.  A cached curve is the very result of the single-source call (a batched call differs at float32 rounding).
        key = (self.name, self._cache_tag(), str(self.model_path), self.order, len(self.wave_grid),
               float(self.wave_grid[1] - self.wave_grid[0]), int(sca), type(x0), float(x0), type(y0), float(y0))
        cache = _CURVES
        hit = cache.get(key)
        if hit is None:
            xs, ys = self.curves(sca, x0, y0)
            hit = cache[key] = (xs[0] - x0, ys[0] - y0)
            if len(cache) > CURVE_CACHE:
                cache.popitem(last=False)
        else:
            cache.move_to_end(key)
        return TraceCurve(dx=hit[0].copy(), dy=hit[1].copy(), wave=self.wave_grid.copy())

    def trace_extent(self, sca: int, x, y):
        xs, ys = self.curves(sca, x, y)
        keep = (self.wave_grid >= self.wave_range[0]) & (self.wave_grid <= self.wave_range[1])
        ib, ir = np.where(keep)[0][[0, -1]]
        offs = np.array([self.offsets.get(sca, xi, yi) for xi, yi in zip(np.atleast_1d(x), np.atleast_1d(y))]).reshape(-1, 2)
        return xs[:, ib] + offs[:, 0], ys[:, ib] + offs[:, 1], xs[:, ir] + offs[:, 0], ys[:, ir] + offs[:, 1]


# ---------------------------------------------------------------------------
# GDPS (official in-flight) optical-model backend
# ---------------------------------------------------------------------------


#: The model file shipped with roman_gdps_optical_model (first in-flight calibration, programs 1012 + 1014).
GDPS_DEFAULT_MODEL = "roman_wfi_grism_optmodel_20261214.yaml"

_FRAME_GEOMETRY: dict = {}      # prepared grism frame -> (name, pointing, WCS), read once per process


def gdps_pointing(header) -> dict:
    """WFI_CEN pointing ``{ra, dec, pa, k}`` of an exposure for GDPS ``calculate_fpa_pos``, from the L2 pointing keywords
    that prepare copies into the frame's primary header (``RG_V1RA`` ... :data:`romanxyz.io.POINTING_KEYS`).

    As GDPS prescribes: the target keywords when the target aperture is ``WFI_CEN``, else ``wfi_cen_pointing`` of the
    V1 keywords (calibration programs place targets on other apertures).  ``k`` is the velocity-aberration scale
    (``meta.velocity_aberration.scale_factor``), 1 for romancal 1.0.x, whose V1 keywords are already de-aberrated."""

    def get(key):
        v = header.get(key)
        if v is None:
            raise KeyError(f"no {key} in the prepared frame: the gdps trace backend needs the L2 pointing keywords "
                           "(romancal L2 inputs; re-run grism prepare with --overwrite)")
        return v

    k = 1.0 if str(header.get("RG_CALV", "")).startswith("1.0") else float(get("RG_VASC"))
    if str(header.get("RG_TAPER", "")).strip().upper() == "WFI_CEN":
        return {"ra": float(get("RG_TRA")), "dec": float(get("RG_TDEC")), "pa": float(get("RG_PAAP")), "k": k}
    from roman_gdps_optical_model.calc_pointing import wfi_cen_pointing

    p = wfi_cen_pointing(float(get("RG_V1RA")), float(get("RG_V1DEC")), float(get("RG_V3PA")), k)
    return {"ra": p["target_ra"], "dec": p["target_dec"], "pa": p["pa_aperture"], "k": k}


def prepared_frame(path) -> Path:
    """The prepared grism frame of ``path``: itself (``*_prep.fits``) or, for a per-frame product (source list,
    contamination model, ...), ``<grism dir>/prepared/<frame>_prep.fits``."""

    p = Path(str(path))
    if p.name.endswith("_prep.fits"):
        return p
    cand = p.parent.parent / "prepared" / f"{frame_key(p)}_prep.fits"
    if cand.exists():
        return cand
    raise FileNotFoundError(f"no prepared grism frame for {path!r} (the gdps trace backend reads its pointing and WCS)")


def frame_geometry(path):
    """``(name, pointing, WCS)`` of the prepared grism frame of ``path`` (cached)."""

    from astropy.io import fits
    from astropy.wcs import WCS

    p = prepared_frame(path)
    key = str(p.resolve())
    if key not in _FRAME_GEOMETRY:
        with fits.open(p, memmap=False) as hdul:
            pointing = gdps_pointing(hdul[0].header)
            wcs = WCS(hdul["SCI"].header if "SCI" in hdul else hdul[1].header)
        _FRAME_GEOMETRY[key] = (frame_key(p), pointing, wcs)
    return _FRAME_GEOMETRY[key]


class GdpsTrace(OpticalModelTrace):
    """Trace from the GDPS optical model (``roman_gdps_optical_model``, the SSC grism pipeline's model).

    ``model_path``: a GDPS optical-model YAML (e.g. a newer CRDS ``optmodel`` delivery); default
    :data:`GDPS_DEFAULT_MODEL` from the installed package.  Orders ``1``, ``0``, ``2`` (and ``m1``) as defined
    there; the order handling and caches are those of :class:`OpticalModelTrace`.

    GDPS places a source from its sky position and the exposure's WFI_CEN pointing (sky -> FPA with
    ``calculate_fpa_pos``), not from its detector pixel: the model must be bound to a grism exposure
    (:meth:`for_frame` / :meth:`bind_pointing`), which supplies the pointing (:func:`gdps_pointing`) and the frame WCS
    that turns the source's ``(x0, y0)`` back into RA, Dec.  Unbound calls raise.  (Feeding the pixel through
    GDPS ``convert_sca_to_fpa`` instead puts the trace 20-320 px off on EDF-N commissioning data.)

    Pixel convention: GDPS SCA pixels are 0-indexed NumPy positions with ``x`` = column, as in RomanXYZ (its demo
    overlays the traces on the L2 array with pixel centres at 0 ... 4087; confirmed on EDF-N stars), so its trace
    positions are used unchanged (roman_disperser instead is 1-indexed).  ``trace_sca_x/y`` include the in-flight
    chip distortion.
    """

    name = "gdps"
    _frame = None

    def bind_pointing(self, path) -> "GdpsTrace":
        out = copy.copy(self)
        out._frame = frame_geometry(path)
        out.__dict__.pop("_order1", None)          # bound to this exposure too (on first use)
        return out

    def for_frame(self, path) -> "GdpsTrace":
        return super().for_frame(path).bind_pointing(path)

    def _cache_tag(self):
        return self._frame[0] if self._frame is not None else ""

    def _load_model(self, sca: int | None = None):
        path = str(self.model_path) if self.model_path else None
        if path is None:
            from importlib.resources import files

            path = str(files("roman_gdps_optical_model") / "config" / GDPS_DEFAULT_MODEL)
        if path not in self._model:
            from roman_gdps_optical_model import RomanOpticalModel

            self._model[path] = RomanOpticalModel(config_file=path)
        return self._model[path]

    def sky_curves(self, sca: int, ra, dec, pointing: dict, wave=None):
        """Absolute trace positions on ``sca`` (0-indexed, shape (N, n_wave)) of sources at ``ra``, ``dec`` (deg) in an
        exposure with ``pointing`` (:func:`gdps_pointing`).  The steps of GDPS ``calculate_fpa_pos`` +
        ``_get_beam_trace`` (width 1), vectorised over sources: sky -> FPA, trace reference point (MPA), inverse
        dispersion (offset along the trace vs wavelength) and curvature polynomials (Horner), back to SCA with the
        chip distortion."""

        import warnings

        from numpy.polynomial.polynomial import polyval
        from roman_gdps_optical_model.optical_model_utils import transform_wl

        m = self._load_model()
        ra = np.atleast_1d(np.asarray(ra, dtype=float))
        dec = np.atleast_1d(np.asarray(dec, dtype=float))
        wl = self.wave_grid if wave is None else np.atleast_1d(np.asarray(wave, dtype=float))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")     # GDPS warns per call when an SCA has no distortion terms
            xf, yf = m.coords.calculate_fpa_pos(ra=ra, dec=dec, pointing_ra=pointing["ra"], pointing_dec=pointing["dec"],
                                                pointing_pa=pointing["pa"], va_scale_factor=pointing["k"])
            xm, ym = m.get_map_coords(xf, yf, order=self.order)
            crv, ids = m.get_trace_coeffs(xf, yf, order=self.order)
            dely = polyval(transform_wl(wl, m.wl_reference, m.wl_transform.lower()), ids)      # (N, n_wave), mm
            delx = polyval(dely, crv[:, :, None], tensor=False)
            xs, ys = m.coords.convert_mpa_to_sca(xm[:, None] + delx, ym[:, None] + dely, int(sca))
        return np.asarray(xs, float), np.asarray(ys, float)

    def curves(self, sca: int, x0, y0, wave=None):
        """Dispersed positions for many sources at detector ``(x0, y0)`` of the bound exposure, shape (N, n_wave)
        (``wave``: default the model's grid): their RA, Dec from the frame WCS, then :meth:`sky_curves`."""

        if self._frame is None:
            raise RuntimeError("gdps trace model used without an exposure: GDPS places traces from the source's sky "
                               "position and the exposure's pointing; bind it with trace_model.for_frame(<grism frame>)")
        _, pointing, wcs = self._frame
        x = np.atleast_1d(np.asarray(x0, dtype=float))
        y = np.atleast_1d(np.asarray(y0, dtype=float))
        ra, dec = wcs.all_pix2world(x, y, 0)
        return self.sky_curves(sca, ra, dec, pointing, wave)

    def _order1_slope(self, sca: int, x0: float, y0: float) -> float:
        if getattr(self, "_order1", None) is None:
            self._order1 = GdpsTrace(self.model_path, order="1", wave_range=(1.0, 1.9))
            self._order1._frame = self._frame
        return super()._order1_slope(sca, x0, y0)

    def curve(self, sca: int, x0: float, y0: float) -> TraceCurve:
        c = super().curve(sca, x0, y0)
        ok = np.isfinite(c.dx) & np.isfinite(c.dy)      # GDPS leaves points > 1000 px off the SCA undefined (NaN)
        return c if ok.all() else TraceCurve(dx=c.dx[ok], dy=c.dy[ok], wave=c.wave[ok])

    def trace_extent(self, sca: int, x, y):
        # Only the two end wavelengths (the same grid samples as the full curves): fast for whole catalogues.
        keep = (self.wave_grid >= self.wave_range[0]) & (self.wave_grid <= self.wave_range[1])
        xs, ys = self.curves(sca, x, y, wave=self.wave_grid[np.where(keep)[0][[0, -1]]])
        offs = np.array([self.offsets.get(sca, xi, yi) for xi, yi in zip(np.atleast_1d(x), np.atleast_1d(y))]).reshape(-1, 2)
        return xs[:, 0] + offs[:, 0], ys[:, 0] + offs[:, 1], xs[:, 1] + offs[:, 0], ys[:, 1] + offs[:, 1]


def build_trace_model(config: dict) -> TraceModel:
    """Construct a backend from the ``grism.trace`` config section."""

    config = dict(config or {})
    backend = str(config.pop("backend", "optical_model")).lower()
    offsets = TraceOffsets.read(config.pop("offsets_file", None), apply=bool(config.pop("offsets_apply", True)))
    wave_range = tuple(config.pop("wave_range_um", (0.95, 1.95)))
    sigma_dy = float(config.pop("sigma_dy_pix", 1.0))
    # The merged config carries both backends' keys; pass each only its own.
    if backend == "axe_conf":
        extra = {k: config[k] for k in ("pattern", "step") if k in config}
        return AxeConfTrace(config["conf_dir"], offsets=offsets, wave_range=wave_range, sigma_dy_pix=sigma_dy, **extra)
    if backend in ("optical_model", "gdps"):
        extra = {k: config[k] for k in ("order", "wave_step") if k in config}
        cls = GdpsTrace if backend == "gdps" else OpticalModelTrace
        return cls(config.get("model_path"), offsets=offsets, wave_range=wave_range, sigma_dy_pix=sigma_dy, **extra)
    raise ValueError(f"Unknown trace backend {backend!r}; choose axe_conf, optical_model or gdps")

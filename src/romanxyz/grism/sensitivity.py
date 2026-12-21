"""Grism sensitivity curves, in e-/s per (erg/s/cm^2/A).

Backends: the aXe ``SENSITIVITY_A`` file used by the Wang et al. 2022
simulations (``axe``), or per-SCA curves in roman_disperser's layout
(``optical_model``: a directory with ``sensitivity_map.yaml``; default the
roman_disperser pre-flight curves, or an in-flight set in the same layout).
Both tables are aXe-style (WAVELENGTH in A, SENSITIVITY).  The ``gdps`` trace
backend has no sensitivity counterpart yet: the GDPS absolute-flux file is in
DN (per-SCA gain needed) and still provisional, so flight data use these curves.

In-flight sets:

* ``epochs``: a list of ``{directory, mjd_min, mjd_max}`` (half-open [mjd_min, mjd_max); None = open); an exposure
  uses the first set whose range holds its start MJD (:meth:`Sensitivity.for_frame`).  The MJD comes from the
  prepared frame's ``RG_MJD`` (written by prepare from the L2 ``meta.exposure.start_time``) or, for frames prepared
  before that, from ``mjd_table`` (json ``{program: [[mjd, date, exposure_id], ...]}``, or a table with ``exposure`` +
  ``mjd``), keyed by the exposure id (file name up to the first ``_``).  An exposure without an MJD, or outside every
  range, uses ``directory`` (counted in :data:`EPOCH_FALLBACKS`).
* ``position_term``: per-SCA (1 + p(x, y)) factor, ``ln S(x, y) / S(centre) = gx u + gy v`` with u = (x0 - 2044) / 2044
  of the source and v = (y_trace(lambda) - 2044) / 2044 (ECSV ``sca, gx, gy``; typically ~1 % rms, up to +-5 % in
  corners); applied where the caller passes the positions (``x``, ``y`` of
  :meth:`Sensitivity.__call__`).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=64)
def _read_table(path: str):
    from astropy.io import fits

    with fits.open(path) as hdul:
        data = hdul[1].data
        return np.asarray(data["WAVELENGTH"], float) / 1e4, np.asarray(data["SENSITIVITY"], float)


#: Exposures that fell back to the default ``directory`` although ``epochs`` were configured (no MJD / no range).
EPOCH_FALLBACKS: dict = {}


class Sensitivity:
    def __init__(self, config: dict | None = None):
        config = dict(config or {})
        self.config = config
        self.backend = str(config.get("backend", "optical_model")).lower()
        self.file = config.get("file")
        self.directory = config.get("directory")
        self.order = str(config.get("order", "1"))
        self.epochs = [dict(e) for e in (config.get("epochs") or [])]
        self.mjd_table = config.get("mjd_table")
        self.position_term = config.get("position_term")
        self._epoch_cache: dict = {}

    # ------------------------------------------------------------------ epochs
    def directory_for_mjd(self, mjd) -> str | None:
        """The set directory of an exposure starting at ``mjd`` (the first matching epoch; else ``directory``)."""

        if mjd is not None and np.isfinite(float(mjd)):
            for e in self.epochs:
                lo, hi = e.get("mjd_min"), e.get("mjd_max")
                if (lo is None or float(mjd) >= float(lo)) and (hi is None or float(mjd) < float(hi)):
                    return e["directory"]
        return self.directory

    def for_mjd(self, mjd) -> "Sensitivity":
        """This sensitivity with the epoch set of ``mjd`` (itself without ``epochs``)."""

        if not self.epochs:
            return self
        d = self.directory_for_mjd(mjd)
        if d not in self._epoch_cache:
            self._epoch_cache[d] = Sensitivity({**self.config, "directory": d, "epochs": []})
        return self._epoch_cache[d]

    def for_frame(self, path, header=None) -> "Sensitivity":
        """The epoch set of grism exposure ``path`` (MJD from ``header`` ``RG_MJD`` or the ``mjd_table``)."""

        if not self.epochs:
            return self
        mjd = frame_mjd(path, header, self.mjd_table) if header is not None else _path_mjd(str(path), self.mjd_table)
        d = self.directory_for_mjd(mjd)
        if d == self.directory:
            key = Path(str(path)).name.split("_")[0]
            EPOCH_FALLBACKS[key] = mjd
        return self.for_mjd(mjd)

    # ------------------------------------------------------------------ curves
    def path(self, sca: int) -> str:
        if self.backend == "axe":
            return str(self.file)
        return _map_path(self.directory, int(sca), self.order)

    def position_factor(self, sca: int, x, y) -> np.ndarray | float:
        """exp(gx u + gy v) of the position term (1 without one)."""

        if not self.position_term:
            return 1.0
        g = _position_table(str(self.position_term)).get(int(sca))
        if g is None:
            return 1.0
        u = (np.asarray(x, float) - 2044.0) / 2044.0
        v = (np.asarray(y, float) - 2044.0) / 2044.0
        return np.exp(g[0] * u + g[1] * v)

    def __call__(self, sca: int, wave_um, x=None, y=None) -> np.ndarray:
        """S(lambda) of ``sca``; with ``x`` (the source's detector column) and ``y`` (the trace row at each wavelength)
        the position term multiplies it."""

        wl, sens = _read_table(self.path(sca))
        out = np.interp(np.asarray(wave_um, float), wl, sens, left=0.0, right=0.0)
        if self.position_term and x is not None and y is not None:
            out = out * self.position_factor(sca, x, y)
        return out


def bind_frame(sens, path):
    """``sens.for_frame(path)`` for a :class:`Sensitivity`; any other callable (tests, simulations) as it is."""

    return sens.for_frame(path) if hasattr(sens, "for_frame") else sens


def frame_mjd(path, header=None, mjd_table=None) -> float:
    """Start MJD of a grism exposure: ``RG_MJD`` of ``header`` (or of the prepared file ``path``), else the
    ``mjd_table`` entry of its exposure id (file name up to the first ``_``); NaN if none."""

    if header is not None and header.get("RG_MJD") is not None:
        return float(header["RG_MJD"])
    if header is None and path and str(path).endswith(".fits") and Path(str(path)).exists():
        from astropy.io import fits

        try:
            v = fits.getheader(str(path), 0).get("RG_MJD")
        except OSError:
            v = None
        if v is not None:
            return float(v)
    if mjd_table:
        return float(_mjd_table(str(mjd_table)).get(Path(str(path)).name.split("_")[0], np.nan))
    return np.nan


@lru_cache(maxsize=8192)
def _path_mjd(path: str, mjd_table) -> float:
    """:func:`frame_mjd` of a file (cached: called per source and exposure in the extraction)."""

    return frame_mjd(path, None, mjd_table)


@lru_cache(maxsize=8)
def _mjd_table(path: str) -> dict:
    """{exposure id: MJD} from a visit-dates json (``{program: [[mjd, date, id], ...]}``) or a table (exposure, mjd)."""

    if path.endswith(".json"):
        import json

        d = json.loads(Path(path).read_text())
        return {str(v[2]): float(v[0]) for rows in d.values() for v in rows}
    from astropy.table import Table

    t = Table.read(path, format="ascii.ecsv") if path.endswith(".ecsv") else Table.read(path)
    return {str(e).split("_")[0]: float(m) for e, m in zip(t["exposure"], t["mjd"])}


@lru_cache(maxsize=8)
def _position_table(path: str) -> dict:
    from astropy.table import Table

    t = Table.read(path, format="ascii.ecsv")
    return {int(r["sca"]): (float(r["gx"]), float(r["gy"])) for r in t}


@lru_cache(maxsize=256)
def _map_path(directory, sca: int, order: str) -> str:
    """The curve file of one SCA and order (called for every source of a contamination model: cached)."""

    directory = Path(directory) if directory else _disperser_sensitivity_dir()
    return str(directory / _sensitivity_map(str(directory))[f"SCA{int(sca)}"][order])


@lru_cache(maxsize=8)
def _sensitivity_map(directory: str) -> dict:
    import yaml

    return yaml.safe_load((Path(directory) / "sensitivity_map.yaml").read_text())


def _disperser_sensitivity_dir() -> Path:
    from roman_disperser import paths

    return Path(paths.sensitivity_dir())

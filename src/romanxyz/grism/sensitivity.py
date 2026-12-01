"""Grism sensitivity curves, in e-/s per (erg/s/cm^2/A).

Backends match the trace models: the aXe ``SENSITIVITY_A`` file used by the
Wang et al. 2022 simulations, or the roman_disperser per-SCA order-1 curves.
Both tables are aXe-style (WAVELENGTH in A, SENSITIVITY).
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


class Sensitivity:
    def __init__(self, config: dict | None = None):
        config = dict(config or {})
        self.backend = str(config.get("backend", "optical_model")).lower()
        self.file = config.get("file")
        self.directory = config.get("directory")
        self.order = str(config.get("order", "1"))

    def path(self, sca: int) -> str:
        if self.backend == "axe":
            return str(self.file)
        return _map_path(self.directory, int(sca), self.order)

    def __call__(self, sca: int, wave_um) -> np.ndarray:
        wl, sens = _read_table(self.path(sca))
        return np.interp(np.asarray(wave_um, float), wl, sens, left=0.0, right=0.0)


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

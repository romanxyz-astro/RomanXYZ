import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("tilt_flag", Path(__file__).parents[1] / "scripts" / "tilt_flag.py")
tf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tf)


def _scene(width, slope, amp=5.0, ny=21, nx=60, j0=30):
    rng = np.random.default_rng(0)
    y, x = np.mgrid[:ny, :nx]
    L = amp * np.exp(-0.5 * ((x - j0 - slope * (y - ny // 2)) / width) ** 2) + rng.normal(0, 0.3, (ny, nx))
    W = np.full((ny, nx), 1 / 0.09)
    ys, xs = np.mgrid[:21, :21]
    stamp = np.exp(-0.5 * (((xs - 10) / 1.5) ** 2 + ((ys - 10) / 1.5) ** 2))
    return L, W, stamp


def test_broad_tilted_band_is_flagged():
    L, W, st = _scene(width=4.0, slope=0.6)
    m = tf.line_tilt(L, W, 30, 12, st)
    assert tf.tilted({k: np.array([v]) for k, v in m.items()})[0]


def test_compact_line_is_not():
    L, W, st = _scene(width=1.5, slope=0.0)
    m = tf.line_tilt(L, W, 30, 6, st)
    assert not tf.tilted({k: np.array([v]) for k, v in m.items()})[0]

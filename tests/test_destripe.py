"""1/f removal (romanxyz.destripe) on a synthetic frame with Roman channel geometry."""

import numpy as np
import pytest

from romanxyz import destripe


def test_channel_edges_follow_roman_readout():
    e = destripe.channel_edges(4088, 32)
    assert e[0] == 0 and e[1] == 124 and e[-2] == 3964 and e[-1] == 4088 and len(e) == 33
    assert np.all(np.diff(e[1:-1]) == 128)
    assert list(destripe.channel_edges(400, 4)) == [0, 100, 200, 300, 400]


def _frame(rng, ny=300, columns=False):
    nx = 4088
    edges = destripe.channel_edges(nx, 32)
    stripes = np.zeros((ny, nx))
    for c0, c1 in zip(edges[:-1], edges[1:]):
        stripes[:, c0:c1] = rng.normal(0, 0.05) + rng.normal(0, 0.05, ny)[:, None]   # channel offset + row stripes
    if columns:
        stripes += rng.normal(0, 0.03, nx)[None, :]
    yy, xx = np.mgrid[:ny, :nx]
    sky = np.zeros((ny, nx))
    sky += 2.0 * np.exp(-0.5 * ((xx - 1000.3) / 1.2) ** 2)                            # a vertical trace (spectrum along y)
    for x0, y0 in ((2500, 150), (3333, 80), (600, 220)):
        sky += 20.0 * np.exp(-0.5 * (((xx - x0) / 1.5) ** 2 + ((yy - y0) / 1.5) ** 2))  # compact sources
    noise = rng.normal(0, 0.1, (ny, nx))
    return sky, stripes, noise


def test_row_stripes_removed_and_trace_kept():
    rng = np.random.default_rng(3)
    sky, stripes, noise = _frame(rng)
    clean, model, note = destripe.destripe(sky + stripes + noise, n_channels=32, columns=False)
    assert "readout channel" in note
    resid = clean - sky - noise
    assert np.std(resid) < 0.2 * np.std(stripes)                                 # stripes and offsets gone
    t = np.s_[:, 994:1007]
    assert np.sum(clean[t] - noise[t]) / np.sum(sky[t]) == pytest.approx(1.0, abs=0.01)   # spectrum kept
    p = np.s_[140:161, 2490:2511]
    assert np.sum(clean[p] - noise[p]) / np.sum(sky[p]) == pytest.approx(1.0, abs=0.01)


def test_column_pass_for_direct_images():
    rng = np.random.default_rng(4)
    sky, stripes, noise = _frame(rng, ny=600, columns=True)
    rows_only, _, _ = destripe.destripe(sky + stripes + noise, n_channels=32, columns=False)
    both, _, note = destripe.destripe(sky + stripes + noise, n_channels=32, columns=True)
    assert "column" in note
    col = lambda img: np.std(np.median(img - sky - noise, axis=0))  # noqa: E731
    assert col(both) < 0.3 * col(rows_only)
    p = np.s_[205:236, 585:616]
    assert np.sum(both[p] - noise[p]) / np.sum(sky[p]) == pytest.approx(1.0, abs=0.02)

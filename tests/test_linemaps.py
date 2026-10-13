"""Line maps: stamps from two roll angles map back onto one sky image with the right flux and orientation."""

import numpy as np
import pytest

from romanxyz.grism import linemaps
from romanxyz.stamp_reader import GrismStamp

F_LINE, SENS = 5.0e-16, 1.4e16


def _sky(xi, eta):
    """Elongated line emission, major axis along xi (east), unit integral per arcsec^2."""

    s1, s2 = 0.35, 0.15
    return np.exp(-0.5 * ((xi / s1) ** 2 + (eta / s2) ** 2)) / (2 * np.pi * s1 * s2)


def _stamp(roll_deg, rng, noise=1e-3):
    t = np.deg2rad(roll_deg)
    J = 0.11 * np.array([[-np.cos(t), np.sin(t)], [np.sin(t), np.cos(t)]])   # d(xi, eta)/d(x, y), arcsec/px
    M = np.linalg.inv(J)
    n = 51
    yy, xx = np.mgrid[:n, :n].astype(float)
    xl, yl = 25.3, 24.6
    sub = 5                                                                  # integrate over each detector pixel
    acc = np.zeros((n, n))
    for a in (np.arange(sub) + 0.5) / sub - 0.5:
        for b in (np.arange(sub) + 0.5) / sub - 0.5:
            d = J @ np.vstack([(xx + a - xl).ravel(), (yy + b - yl).ravel()])
            acc += _sky(d[0], d[1]).reshape(n, n)
    counts = F_LINE * SENS * acc / sub ** 2 * abs(np.linalg.det(J))
    var = np.full((n, n), noise ** 2)
    meta = {"xline": xl, "yline": yl, "x_orig": 0, "y_orig": 0, "dxdlam": 0.0, "dydlam": 0.0926, "sens": SENS, "line": "Halpha",
            "lam_obs_um": 1.5, "roll": roll_deg, "roll_index": 0}
    meta.update({f"m{i + 1}{j + 1}": M[i, j] for i in range(2) for j in range(2)})
    z = np.zeros((n, n))
    return GrismStamp(sci=counts + rng.normal(0, noise, (n, n)), var=var, dq=np.zeros((n, n), int), contam=z, contam_err=z, cont=z,
                      cont_var=z, meta=meta, trace={})


def test_two_rolls_recover_flux_and_orientation():
    rng = np.random.default_rng(1)
    stamps = [_stamp(0.0, rng), _stamp(170.0, rng)]
    m, e, k = linemaps.line_map(stamps, pixscale=0.055, size_arcsec=4.0)
    assert np.nansum(m) * 1e-17 == pytest.approx(F_LINE, rel=0.02)
    assert k.max() == 2 and np.all(np.isfinite(e[k > 0]))
    clean = linemaps.line_map([_stamp(0.0, rng, 1e-7), _stamp(170.0, rng, 1e-7)], pixscale=0.055, size_arcsec=4.0)[0]
    n = clean.shape[0]
    c = (n - 1) // 2
    jj, ii = np.mgrid[:n, :n]
    w = np.clip(clean, 0, None)
    assert (w * ii).sum() / w.sum() == pytest.approx(c, abs=0.2) and (w * jj).sum() / w.sum() == pytest.approx(c, abs=0.2)
    vx = (w * (ii - c) ** 2).sum() / w.sum()
    vy = (w * (jj - c) ** 2).sum() / w.sum()
    assert vx > 3.5 * vy        # elongated east-west on the sky (intrinsic 5.4x, less after pixel integration)
    single = [linemaps.line_map([s], 0.055, 4.0)[0] for s in stamps]
    assert np.nansum(np.abs(single[0] - single[1])) < 0.2 * np.nansum(np.abs(single[0]))   # the two rolls agree on the sky

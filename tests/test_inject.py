"""Synthetic-source injection helpers (romanxyz.grism.inject)."""

import numpy as np

from romanxyz.grism.contamination import morphology_kernel
from romanxyz.grism.inject import (OverlayPlane, dispersed_model, galaxy_image, poisson_signal, powerlaw_continuum, row_flux,
                                   sky_thumbnail)


class _Trace:
    """Vertical trace, 10 A per row from 1.0 um."""

    def trace(self, sca, x0, y0):
        rows = np.arange(np.ceil(y0), np.ceil(y0) + 800)
        dys = rows - y0
        return np.zeros(dys.size) + 0.3, dys, 1.0 + 0.001 * np.arange(dys.size)


def test_row_flux_conserves_lines():
    w = 1.0 + 0.001 * np.arange(800)
    for lam in (12000.0, 12004.3, 15555.5):
        f = row_flux(w, lines=[(lam, 3e-17)], sigma_kms=50.0)
        assert np.isclose(f.sum(), 3e-17, rtol=1e-6)
        assert np.count_nonzero(f > 1e-19) <= 3


def test_galaxy_image_unit_flux_and_size():
    psf = galaxy_image(1.0, size=21)
    for re in (0.0, 2.0, 5.0):
        g = galaxy_image(re, q=0.5, pa_deg=30.0, psf=psf)
        assert np.isclose(g.sum(), 1.0)
        assert g.shape[0] % 2 == 1


def test_dispersed_model_counts():
    tr = _Trace()
    sens = lambda sca, w: np.full(np.shape(w), 2e17)  # noqa: E731
    g = galaxy_image(2.0, psf=galaxy_image(1.0, size=15))
    k = morphology_kernel(sky_thumbnail(g, 0.11), (0.11, 0.0, 0.0, 0.11))
    cont = powerlaw_continuum([10000.0, 20000.0], [23.0, 23.0])
    lines = [(15000.0, 5e-17)]
    r0, c0, loc = dispersed_model(tr, sens, 1, 100.0, 100.0, k, continuum=cont, lines=lines, shift=(0.4, -0.7))
    w = tr.trace(1, 100.0 + k[1], 100.0 + k[2])[2]
    expect = (row_flux(w, cont, lines) * 2e17).sum()
    assert np.isclose(loc.sum(), expect, rtol=1e-3)
    noisy = poisson_signal(loc, 300.0, np.random.default_rng(1))
    assert abs(noisy.sum() - loc.sum()) < 5 * np.sqrt(loc.sum() / 300.0)


def test_overlay_plane():
    base = np.ones((5, 5), np.float32)
    add = np.zeros((5, 5))
    add[2, 3] = 4.0
    p = OverlayPlane(base, add)
    assert p[np.array([2]), np.array([3])][0] == 5.0
    e = OverlayPlane(base, add, mode="var", scale=0.25)
    assert np.isclose(e[2, 3], np.sqrt(2.0))

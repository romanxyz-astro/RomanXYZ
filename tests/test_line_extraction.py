"""Faint-source line extraction: the direct-image optimal profile and the collapsed line mask of the continuum filter."""

import numpy as np

from romanxyz.grism.extract1d import direct_profile, spatial_profile
from romanxyz.grism.extract2d import trace_continuum


def _galaxy(n_rows=21, r=2.5):
    y = np.arange(n_rows) - (n_rows - 1) / 2
    p = np.exp(-np.abs(y) / r)
    return p / p.sum()


def test_direct_profile_keeps_wings_and_drops_a_neighbour():
    p = _galaxy()
    cube = np.repeat(p[None, :, None], 21, axis=2) * 100.0  # (exposures, rows, columns)
    cube[0, 18:21] += 5.0                                    # a neighbour rising at the edge
    d = direct_profile(cube, 21, center=10)
    assert d[17] > 0 and d[18:].sum() == 0 and abs(d.sum() - 1) < 1e-12
    assert np.allclose(d[:18] / d[:18].sum(), p[:18] / p[:18].sum())
    # a faint 2-D spectrum: the optimal profile falls back to it, not to a narrow Gaussian
    rng = np.random.default_rng(1)
    spec = p[:, None] * 0.2 + rng.normal(0, 1, (21, 300))
    P = spatial_profile(spec, np.ones_like(spec), fallback_sigma=0.8, fallback_center=10, direct=d)
    assert np.allclose(P[:, 0], d)


def test_line_mask_recovers_faint_line_flux():
    prof = _galaxy()
    w = np.arange(600)
    line = 6.0 * np.exp(-0.5 * ((w - 300) / 3.0) ** 2)      # a few sigma per pixel in the core rows, ~1 sigma in the wings
    truth = np.outer(line, prof)
    cfgs = ({}, {"line_mask_sigma": 2.0, "line_mask_width": 7, "line_mask_grow": 10})
    flux, blank = [[], []], [[], []]
    for seed in range(12):
        noise = np.random.default_rng(seed).normal(0, 0.15, (600, 21))
        for k, cfg in enumerate(cfgs):
            for spec, out in ((1.0 + truth + noise, flux), (1.0 + noise, blank)):
                rows = (spec - trace_continuum(spec, cfg))[280:321].sum(axis=0)
                out[k].append(rows @ prof / (prof @ prof) / line.sum())        # optimal-weighted line flux / true
    old, new = np.mean(flux[0]), np.mean(flux[1])
    assert new > old + 0.02 and abs(np.mean(blank[1])) < 0.05
    noiseless = 1.0 + truth
    assert np.allclose((noiseless - trace_continuum(noiseless, cfgs[1]))[280:321].sum(), truth[280:321].sum(), rtol=1e-3)


def test_psf_encircled_energy_table():
    from romanxyz.grism.extract1d import psf_encircled_energy

    ee = psf_encircled_energy(np.array([0.9, 1.5, 2.0]), 10.0)
    assert np.all(np.diff(ee) < 0)                              # the PSF widens with wavelength
    assert 0.85 < ee[-1] < ee[0] < 1.0
    assert psf_encircled_energy(1.5, 20.0) > psf_encircled_energy(1.5, 6.0)
    assert psf_encircled_energy(0.5, 50.0) == psf_encircled_energy(0.9, 20.0)   # clamped to the table


def test_direct_profiles_follow_the_band_widths():
    from romanxyz.grism.extract1d import direct_profiles_by_wavelength

    rng = np.random.default_rng(1)
    k = np.arange(21)[:, None]

    def cube(sigma):
        img = 50 * np.exp(-0.5 * ((k - 10) / sigma) ** 2) * np.ones((21, 21))
        return (img + rng.normal(0, 0.1, img.shape))[None]

    wave = np.linspace(1.0, 1.9, 91)
    P = direct_profiles_by_wavelength([("F106", cube(1.0)), ("F184", cube(2.0)), ("F146", cube(5.0))], wave, 21, 10.0)
    assert P is not None and np.allclose(P.sum(axis=0), 1.0)
    width = np.sqrt((P * (k - 10) ** 2).sum(axis=0))
    assert width[0] < width[45] < width[-1]                     # interpolated between the F106 and F184 pivots
    assert width[-1] < 2.5                                      # F146 (no pivot) is not used
    assert direct_profiles_by_wavelength([("F158", cube(1.5))], wave, 21, 10.0) is None   # one band: caller's fallback


def test_aperture_correction_applies_the_psf_wings(tmp_path):
    from romanxyz.grism.extract1d import psf_encircled_energy
    from romanxyz.grism.line_search import aperture_correction

    p = tmp_path / "spec.dat"
    p.write_text("# APCORR_OPT = 1.2000\n# APCORR_R = 10.0\n# wavelength_um flux\n1.5 1.0\n")
    assert aperture_correction(p) == 1.2
    assert np.isclose(aperture_correction(p, 1.5), 1.2 / psf_encircled_energy(1.5, 10.0))
    old = tmp_path / "old.dat"
    old.write_text("# APCORR_OPT = 1.2000\n# wavelength_um flux\n1.5 1.0\n")
    assert aperture_correction(old, 1.5) == 1.2                 # older products: no PSF term

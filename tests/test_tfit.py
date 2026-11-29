"""Full-spectrum template redshifts (post/tfit.py): chi2 minima, and z recovered from a synthetic grism spectrum."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from romanxyz.grism.extract1d import COLUMNS
from romanxyz.post import tfit, workflow


def _have_templates() -> bool:
    try:
        tfit.load_templates()
    except (ImportError, FileNotFoundError):
        return False
    return True


needs_eazy = pytest.mark.skipif(not _have_templates(), reason="eazy-py templates not installed (pixi run -e post fetch-eazy)")


def test_chi2_minima_refined_and_separated():
    lnz = np.arange(0.0, 1.0, 1e-3)
    chi2 = 100 + 1e5 * (lnz - 0.3004) ** 2
    chi2 = np.minimum(chi2, 130 + 1e5 * (lnz - 0.7) ** 2)
    c = tfit.chi2_minima(lnz, chi2, n=5, min_sep=0.01)
    assert np.log1p(c[0][0]) == pytest.approx(0.3004, abs=2e-5) and c[0][1] == pytest.approx(100, abs=1e-6)
    assert np.log1p(c[1][0]) == pytest.approx(0.7, abs=2e-5) and c[1][1] == pytest.approx(130, abs=1e-6)
    assert len(c) == 2


def _synthetic(z, seed=0, snr=20.0):
    """Template mix at z, LSF-smoothed, times a smooth calibration error plus an additive offset, with noise."""

    rng = np.random.default_rng(seed)
    wave = np.arange(0.95, 1.95, 0.00109)
    T = tfit.smooth_templates(tfit.load_templates(), 7e-4)
    x = np.log(wave * 1e4) - np.log1p(z)
    model = 0.7 * np.interp(x, tfit.REST_LNL, T[2]) + 0.3 * np.interp(x, tfit.REST_LNL, T[9])
    model /= np.median(model)
    u = (wave - 1.45) / 0.5
    model = model * (1 + 0.15 * u - 0.1 * u ** 2) + 0.05 * u
    err = np.full(wave.size, 1.0 / snr)
    return wave, model + rng.normal(0, 1, wave.size) * err, err


@needs_eazy
@pytest.mark.parametrize("z", [0.45, 1.3])
def test_template_redshift_recovered(z):
    wave, flux, err = _synthetic(z, seed=int(10 * z))
    r = tfit.fit_spectrum(wave, flux, err, contam=np.zeros_like(flux), contam_err=np.zeros_like(flux))
    assert abs(r.z - z) < 0.002 * (1 + z)
    assert r.chi2_poly - r.chi2_min > 100 and r.dchi2 > 0


@needs_eazy
def test_tfit_step_writes_common_table(tmp_path):
    root = tmp_path / "g1"
    (root / "grism" / "extract1d").mkdir(parents=True)
    wave, flux, err = _synthetic(0.8, seed=3)
    t = Table({c: np.zeros(wave.size) for c in COLUMNS})
    t["wavelength_um"], t["flux_opt"], t["fluxerr_opt"] = wave, flux, err
    t.write(root / "grism" / "extract1d" / "spec_1d_g1_GRISM_ID7_comb.dat", format="ascii.commented_header")
    cfg = {"post": {"tfit": {"z_min": 0.5, "z_max": 1.2}}}
    out = workflow.run_post_group(Table({"group_id": ["g1"]}), tmp_path, cfg, step="tfit")
    tab = Table.read(out["tfit"], format="ascii.ecsv")
    assert tab.colnames[:len(workflow.COMMON_COLUMNS)] == workflow.COMMON_COLUMNS
    assert tab["z"][0] == pytest.approx(0.8, abs=0.002 * 1.8) and tab["method"][0] == "tfit"
    g = np.load(out["tfit_chi2"])
    assert g["chi2"].shape == (1, g["lnz"].size) and int(g["ids"][0]) == 7

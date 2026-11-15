"""Synthetic tests for the line-template redshift scorer (post/lineid.py, SAPPHIRES v2 on G150).

Spectra are Gaussian lines at the G150 resolution on white noise, sampled at
10 A from 0.95 to 1.95 um, in arbitrary f_lambda units.
"""

from __future__ import annotations

import numpy as np
import pytest

from romanxyz.post import lineid as li
from romanxyz.post.lines import REST_LINES, instrumental_sigma_A


def spectrum(z: float, lines: dict, seed: int = 1, extra: dict | None = None):
    """Lines (name -> peak amplitude in units of the per-pixel noise) at ``z``; ``extra`` adds features at fixed um."""

    wave_A = np.arange(0.95e4, 1.95e4, 10.0)
    rng = np.random.default_rng(seed)
    flam = rng.normal(0.0, 1.0, wave_A.size)
    feats = [(REST_LINES[n] * (1 + z), a) for n, a in lines.items()] + [(um * 1e4, a) for um, a in (extra or {}).items()]
    for obs, amp in feats:
        s = float(instrumental_sigma_A(np.array([obs]))[0])
        flam += amp * np.exp(-0.5 * ((wave_A - obs) / s) ** 2)
    return wave_A / 1e4, flam, np.ones(wave_A.size)


def run(z, lines, phot=None, **kw):
    return li.identify_spectrum(*spectrum(z, lines, **kw), phot=phot)


def test_halpha_complex():
    r = run(1.2, {"Ha": 15.0, "NII6583": 4.0, "NII6548": 4.0 / 2.94, "SII6716": 3.0, "SII6731": 2.3})
    assert r.anchor == "Ha" and r.z == pytest.approx(1.2, abs=0.002)
    assert r.p_best > 0.8 and r.prior_terms == "lines"


def test_oiii_doublet_with_hbeta():
    r = run(2.0, {"OIII5007": 12.0, "OIII4959": 12.0 / 2.98, "Hb": 2.5})
    assert r.anchor == "OIII5007" and r.z == pytest.approx(2.0, abs=0.002) and r.p_best > 0.9


def test_oiii_with_wrong_ratio_is_not_oiii():
    r = run(2.0, {"OIII5007": 12.0, "OIII4959": 12.0})
    assert not (r.anchor == "OIII5007" and abs(r.z - 2.0) < 0.01)


def test_siii_doublet_and_hei():
    r = run(0.6, {"SIII9531": 10.0, "SIII9069": 10.0 / 2.47, "HeI10830": 6.0, "Pad": 1.0})
    assert r.anchor == "SIII9531" and r.z == pytest.approx(0.6, abs=0.002)


def test_paschen_pair():
    """Pabeta with Pagamma at the Case B ratio (0.55) in one band."""

    r = run(0.3, {"Pab": 14.0, "Pag": 14.0 * 0.0904 / 0.163, "HeI10830": 6.0})
    assert r.anchor == "Pab" and r.z == pytest.approx(0.3, abs=0.002)


def test_lone_line_follows_the_photometric_prior():
    """A lone line is Halpha by the anchor prior; a confident photo-z at the [OII] alias moves it there; w = 0 does not.

    At z < 1 Hbeta is blueward of G150, so Halpha can be alone; at higher z a missing
    Hbeta (Case B, with the dust tolerance) argues against Halpha by itself.
    """

    z_ha = 0.9
    z_oii = REST_LINES["Ha"] * (1 + z_ha) / li.template_rest("OII3728") - 1
    zg = np.arange(0.01, 15.0, 0.01)
    pz = np.exp(-0.5 * ((zg - z_oii) / 0.08) ** 2)
    alone = run(z_ha, {"Ha": 12.0})
    assert alone.anchor == "Ha" and alone.anchor_second == "OII3727"
    with_pz = run(z_ha, {"Ha": 12.0}, phot=li.PhotPrior(zgrid=zg, pz=pz, weight=0.5))
    assert with_pz.anchor == "OII3727" and with_pz.z == pytest.approx(z_oii, abs=0.003)
    assert "photz(w=0.5)" in with_pz.prior_terms
    off = run(z_ha, {"Ha": 12.0}, phot=li.PhotPrior(zgrid=zg, pz=pz, weight=0.0))
    assert off.anchor == "Ha"


def test_lyman_alpha_with_a_high_z_photo_z():
    lam = REST_LINES["Lya"] * 9.0
    zg = np.arange(0.01, 15.0, 0.01)
    pz = np.exp(-0.5 * ((zg - 8.0) / 0.15) ** 2)
    r = li.identify_spectrum(*spectrum(0.0, {}, extra={lam / 1e4: 12.0}), phot=li.PhotPrior(zgrid=zg, pz=pz, weight=1.0))
    assert r.anchor == "Lya" and r.z == pytest.approx(8.0, abs=0.003)


def test_lyman_break_term_uses_roman_bands():
    prior = li.PhotPrior(bands={"F087": (20.0, 1.0), "F158": (50.0, 1.0)}, use_break=True)
    lb = prior.log_break(np.array([1.2, 5.0, 7.5]))
    # F087 (0.77-0.98 um) is dark only once Lyalpha(1+z) passes ~0.96 um
    assert lb[0] == 0.0 and lb[1] == 0.0 and lb[2] == pytest.approx(-li.LYMAN_MAX_PENALTY)
    faint = li.PhotPrior(bands={"F087": (1.5, 1.0)}, use_break=True)
    assert faint.log_break(np.array([7.5]))[0] == 0.0
    assert prior.label() == "lines+lyman"


def test_unrelated_peak_is_left_to_nuisance():
    r = run(1.2, {"Ha": 15.0, "NII6583": 3.0}, extra={1.75: 10.0})
    assert r.anchor == "Ha" and r.z == pytest.approx(1.2, abs=0.002)


def test_no_lines_and_robust_credit():
    assert "no_lines" in li.identify_spectrum(*spectrum(1.0, {}, seed=3)).flags
    g = np.array([0.0, 1.0, 4.0, 9.0, 16.0, 100.0])
    c = li.robust_credit(g)
    assert np.allclose(c[:4], np.maximum(g[:4] - li.LINE_THRESHOLD_SIGMA**2, 0.0)) and np.all(np.diff(c) >= 0)


def test_posteriors_normalise():
    r = run(1.2, {"Ha": 12.0})
    p = np.array([m["p"] for m in r.modes])
    assert p.sum() == pytest.approx(1.0, abs=0.02) and r.modes[0]["anchor"] == "Ha"
    assert {m["anchor"] for m in r.modes} >= {"Ha", "OII3727"}


def test_morphological_kernel_and_explains_bits():
    """An extended source with blended [OIII]4959+5007 and Halpha broadened to ~70 A FWHM by the
    source's extent along the dispersion.  With ``morph_fwhm_A`` the kernel is the LSF (+) the morphology, the
    doublet partner keeps its credit (the close-pair reach stays the LSF's), and the [OIII] + Halpha redshift explains
    both strong peaks (``explains`` bits over ``peaks``, strongest first)."""

    from romanxyz.post.lines import morph_fwhm_A

    z, morph = 1.428, 70.0
    wave_A = np.arange(0.95e4, 1.95e4, 10.0)
    rng = np.random.default_rng(3)
    flam = rng.normal(0.0, 1.0, wave_A.size)
    for name, amp in (("OIII5007", 30.0), ("OIII4959", 10.0), ("Ha", 15.0), ("NII6583", 3.0), ("Hb", 3.5)):
        obs = REST_LINES[name] * (1 + z)
        s = np.hypot(float(instrumental_sigma_A(np.array([obs]))[0]), morph / 2.3548)
        flam += amp * np.exp(-0.5 * ((wave_A - obs) / s) ** 2)
    r = li.identify_spectrum(wave_A / 1e4, flam, np.ones(wave_A.size), morph_fwhm_A=morph)
    assert r.z == pytest.approx(z, abs=0.003) and r.anchor == "OIII5007"
    assert r.sigma_px > 2.5 * float(instrumental_sigma_A(np.array([15000.0]))[0]) / 10.0
    assert len(r.peaks) >= 2 and r.peaks[0][1] >= r.peaks[1][1]
    strong = [k for k, (lam, snr) in enumerate(r.peaks) if snr >= 10]
    best = r.modes[0]
    assert all(best["explains"] >> k & 1 for k in strong)
    # helper: a point source adds nothing; NaN in, 0 out; 3 px Gaussian sigma beyond a 2.5 px PSF
    assert morph_fwhm_A(1.0, 2.5) == 0.0 and morph_fwhm_A(np.nan) == 0.0
    assert morph_fwhm_A(3.0, 2.5) == pytest.approx(np.sqrt((2.3548 * 3) ** 2 - 2.5**2) * 10.9)
    # the default (no morphology) kernel is unchanged
    r0 = li.identify_spectrum(*spectrum(1.2, {"Ha": 15.0, "NII6583": 4.0}))
    assert r0.sigma_px == pytest.approx(float(np.median(instrumental_sigma_A(np.arange(0.97e4, 1.92e4, 10.0)))) / 10.0, rel=1e-3)

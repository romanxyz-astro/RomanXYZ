"""Post-processing: workflow tables, the photo-z fit on a toy template grid, and the restricted-weights guard."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from romanxyz.grism.extract1d import COLUMNS
from romanxyz.post import model as pm
from romanxyz.post import photz, workflow
from romanxyz.post.lines import REST_LINES, instrumental_sigma_A
from romanxyz.restricted import RestrictedDataError


def _write_spectrum(path, z, amp=12.0, seed=0):
    wave = np.arange(0.95, 1.95, 0.001)
    rng = np.random.default_rng(seed)
    line = rng.normal(0.0, 1.0, wave.size)
    for name, a in (("Ha", amp), ("NII6583", amp / 4)):
        obs = REST_LINES[name] * (1 + z)
        line += a * np.exp(-0.5 * ((wave * 1e4 - obs) / instrumental_sigma_A(np.array([obs]))[0]) ** 2)
    t = Table({c: np.zeros(wave.size) for c in COLUMNS})
    t["wavelength_um"], t["line_flux_opt"], t["fluxerr_opt"] = wave, line, np.ones(wave.size)
    t["line_flux"], t["fluxerr"] = line, np.ones(wave.size)
    t.write(path, format="ascii.commented_header", overwrite=True)


def test_lineid_step_writes_common_table_and_uses_photz(tmp_path):
    root = tmp_path / "g1"
    (root / "grism" / "extract1d").mkdir(parents=True)
    for sid, z in ((5, 0.9), (6, 1.4)):
        _write_spectrum(root / "grism" / "extract1d" / f"spec_1d_g1_GRISM_ID{sid}_comb.dat", z, seed=sid)
    zg = np.arange(0.01, 12.0, 0.01)
    np.savez(tmp_path / "pz.npz", ids=[5], zgrid=zg, pz=np.exp(-0.5 * ((zg - 0.9) / 0.1) ** 2)[None, :])
    cfg = {"post": {"lineid": {"photz_weight": 0.5}, "photz": {"photz_pz": str(tmp_path / "pz.npz")}}}
    out = workflow.run_post_group(Table({"group_id": ["g1"]}), tmp_path, cfg, step="lineid")
    t = Table.read(out["lineid"], format="ascii.ecsv")
    assert t.colnames[:len(workflow.COMMON_COLUMNS)] == workflow.COMMON_COLUMNS
    row = {int(r["ID"]): r for r in t}
    assert row[5]["z"] == pytest.approx(0.9, abs=0.002) and row[5]["label"] == "Ha" and "photz" in row[5]["prior_terms"]
    assert row[6]["label"] == "Ha" and row[6]["prior_terms"] == "lines"        # no p(z) for ID 6
    assert "RESTRICT" not in t.meta


def test_single_template_photz_on_toy_grid():
    """Two templates with a break; one free amplitude each: the redshift of a noiseless source is recovered."""

    zg = np.arange(0.01, 4.0, 0.01)
    piv = np.array([0.6, 0.87, 1.06, 1.29, 1.58, 1.84])
    tf = np.zeros((zg.size, 2, piv.size))
    for k, brk in enumerate((0.4, 0.37)):                    # rest-frame break (um), red continuum
        tf[:, k, :] = 0.2 + (piv[None, :] > brk * (1 + zg[:, None])) * (1.0 + 0.3 * k)
    setup = {"tempfilt": tf.astype(np.float32), "zgrid": zg, "tef": np.zeros((zg.size, piv.size), np.float32)}
    flux = 3.0 * tf[np.searchsorted(zg, 1.6), 0][None, :]
    r = photz.fit_single_templates(flux, np.full_like(flux, 0.05), setup)
    # a step break between two band pivots is degenerate over 0.87 < 0.4 (1 + z) < 1.06: a flat top
    pz = r["pz"][0].astype(float)
    assert pz[np.searchsorted(zg, 1.6)] == pytest.approx(1.0, abs=1e-2)
    assert 1.17 <= r["z_phot"][0] <= 1.66 and pz[np.searchsorted(zg, 0.8)] < 1e-3


def test_model_weights_must_be_restricted(tmp_path, monkeypatch):
    monkeypatch.delenv("ROMANXYZ_RESTRICTED_ROOT", raising=False)
    with pytest.raises(RestrictedDataError):
        pm.load_model({"weights": str(tmp_path / "w.joblib")}, {})
    root = tmp_path / "restricted"
    root.mkdir(mode=0o700)
    with pytest.raises(RestrictedDataError):
        pm.load_model({"weights": str(tmp_path / "elsewhere.joblib")}, {"restricted_root": str(root)})
    with pytest.raises(FileNotFoundError):
        pm.load_model({"weights": str(root / "missing.joblib")}, {"restricted_root": str(root)})


def test_placeholder_model_round_trip(tmp_path):
    pytest.importorskip("sklearn")
    from sklearn.ensemble import RandomForestRegressor

    rng = np.random.default_rng(0)
    n = pm.features(Table({"wavelength_um": [1.0], "line_flux_opt": [0.0], "fluxerr_opt": [1.0]})).size
    X = rng.normal(size=(60, n))
    y = 1.0 + (X[:, 0] > 0)
    rf = RandomForestRegressor(n_estimators=20, random_state=0).fit(X, y)
    root = tmp_path / "restricted"
    path = pm.RandomForestModel(rf).save(root / "models" / "rf.joblib")
    model = pm.load_model({"weights": str(path)}, {"restricted_root": str(root)})
    out = model.predict(np.r_[5.0, np.zeros(n - 1)])
    assert out["z"] == pytest.approx(2.0, abs=0.1) and 0.0 <= out["p_best"] <= 1.0 and out["z_lo"] <= out["z"] <= out["z_hi"]

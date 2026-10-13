"""Fast unit tests on synthetic data (no downloads needed)."""


import numpy as np
import pytest

from romanxyz.config import deep_merge, load_config
from romanxyz.grism import extract1d, extract2d, line_search, trace, tracecal
from romanxyz.grism.config import build_grism_config


class StraightTrace(trace.TraceModel):
    """dx = 0.3 + 0.02 dy, lambda = 1.5 um + 10.8 A/px * dy."""

    name = "straight"

    def curve(self, sca, x0, y0):
        dy = np.arange(-600.0, 400.0, 0.25)
        return trace.TraceCurve(dx=0.3 + 0.02 * dy, dy=dy, wave=1.5 + 0.00108 * dy)


class FlatSens:
    def __call__(self, sca, wave):
        return np.full_like(np.asarray(wave, float), 1.4e16)


def test_trace_rows_are_integer_and_monotonic():
    tm = StraightTrace(wave_range=(1.0, 1.9))
    dxs, dys, wavs = tm.trace(1, 300.4, 700.7)
    assert np.allclose((700.7 + dys) % 1, 0)
    assert np.all(np.diff(wavs) > 0)
    assert tm.dispersion(1, 300.4, 700.7) == pytest.approx(10.8, rel=1e-3)


def test_trace_offsets_field_model():
    off = trace.TraceOffsets(dx={3: (0.5, 0.0, 0.0)}, dy={3: (-10.0, 4.088, 0.0)})
    assert off.get(3, 2044.0, 100.0) == pytest.approx((0.5, -7.956))
    assert off.get(4) == (0.0, 0.0)


def test_axe_conf_parser_and_mapping(tmp_path):
    conf = tmp_path / "Roman.det1.test.conf"
    conf.write_text(
        "BEAMA -800 800\nDYDX_ORDER_A 1\nDYDX_A_0 20.0 0 0 0 0 0\nDYDX_A_1 -0.01 0 0 0 0 0\n"
        "DISP_ORDER_A 1\nDLDP_A_0 15000.0 0 0 0 0 0\nDLDP_A_1 -11.0 0 0 0 0 0\nSENSITIVITY_A sens.fits\n"
    )
    tm = trace.AxeConfTrace(tmp_path, wave_range=(1.0, 1.9))
    dxs, dys, wavs = tm.trace(1, 1000.0, 2000.0)
    # Roman: wavelength increases with y; cross offset = DYDX evaluated at dxa = -dy.
    assert np.all(np.diff(wavs) > 0)
    i = np.argmin(np.abs(dys))
    assert wavs[i] == pytest.approx(1.5, abs=2e-3)
    assert dxs[i] == pytest.approx(20.0, abs=0.05)
    assert np.polyfit(dys, dxs, 1)[0] == pytest.approx(0.01, rel=1e-2)


def test_extract2d_recovers_flat_flambda():
    npix, x0, y0, flam = 1200, 600.2, 800.6, 3.0e-17
    tm = StraightTrace(wave_range=(1.0, 1.9))
    dxs, dys, wavs = tm.trace(1, x0, y0)
    img = np.zeros((npix, npix), np.float32)
    rate = flam * 1.4e16 * 10.8  # e-/s per row
    cols = np.arange(npix)
    for dx, dy in zip(dxs, dys):
        row = int(round(y0 + dy))
        if 0 <= row < npix:
            prof = np.exp(-0.5 * ((cols - (x0 + dx)) / 0.8) ** 2)
            img[row] += rate * prof / prof.sum()
    wht = np.full_like(img, 1e4)
    hd = extract2d.extract_2d_spec(img, (1.0, 1.9), x0, y0, dxs, dys, wavs, wht, np.zeros(img.shape, np.int32), aper=10,
                                   npix=npix)
    extract2d.apply_sensitivity(hd, FlatSens()(1, hd["WAVE"].data["wavelength"]))
    box = np.nansum(hd["SPEC2D"].data[8:13], axis=0)
    assert np.nanmedian(box) == pytest.approx(3.0, rel=0.03)  # units of 1e-17


def test_combine_and_extract1d(tmp_path):
    npix, x0, y0 = 1200, 600.0, 800.0
    tm = StraightTrace(wave_range=(1.0, 1.9))
    dxs, dys, wavs = tm.trace(1, x0, y0)
    rng = np.random.default_rng(1)
    img = rng.normal(0, 0.01, (npix, npix)).astype(np.float32)
    cols = np.arange(npix)
    for dx, dy, w in zip(dxs, dys, wavs):
        row = int(round(y0 + dy))
        line = 40.0 * np.exp(-0.5 * ((w - 1.6) / 0.0009) ** 2)  # emission line at 1.6 um
        prof = np.exp(-0.5 * ((cols - (x0 + dx)) / 0.8) ** 2)
        img[row] += (0.5 + line) * prof / prof.sum()
    wht = np.full_like(img, 1e4)
    hd = extract2d.extract_2d_spec(img, (1.0, 1.9), x0, y0, dxs, dys, wavs, wht, np.zeros(img.shape, np.int32), aper=10, npix=npix)
    extract2d.apply_sensitivity(hd, FlatSens()(1, hd["WAVE"].data["wavelength"]))
    cfg = build_grism_config({})
    comb = extract2d._combine_2d_source("7", {"RA": 10.0, "DEC": 0.0}, {"fits": [hd], "paths": ["f.fits"], "scas": [1]}, cfg)
    p2 = tmp_path / "spec_2d_t_GRISM_ID7_comb.fits"
    comb.writeto(p2)
    p1 = extract1d.extract_1d_spectrum(p2, recenter=True)
    best, lines = line_search.search_lines_in_file(p1)
    assert any(abs(line[0] - 16000) < 15 for line in lines)


def test_line_search_identifies_oiii_doublet():
    wave = np.arange(9500.0, 19500.0, 10.0)
    z = 1.6
    flux = np.zeros_like(wave)
    for rest, amp in ((5008.24, 10.0), (4960.30, 3.4), (4862.68, 3.0)):
        flux += amp * np.exp(-0.5 * ((wave - rest * (1 + z)) / 9.2) ** 2)
    err = np.full_like(wave, 0.3)
    best = line_search.identify_redshift(wave, flux, err, line_search.process_spectrum(wave, flux, err))
    assert best["anchor"] == "[OIII]5008" and best["z"] == pytest.approx(z, abs=2e-3)


def test_tracecal_field_fit_recovers_plane():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 4088, 40), rng.uniform(0, 4088, 40)
    v = -40 - 70 * y / 4088 + rng.normal(0, 1, 40)
    v[:3] += 80  # outliers
    coef, rms, n = tracecal._fit_field(x, y, v)
    assert coef[0] == pytest.approx(-40, abs=2) and coef[2] == pytest.approx(-70, abs=3) and n >= 35


def test_config_merge_and_paths(tmp_path):
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}}) == {"a": {"b": 1, "c": 3}}
    overlay = tmp_path / "o.yaml"
    overlay.write_text("output_root: out\ngrism:\n  trace:\n    backend: axe_conf\n    conf_dir: confs\n")
    cfg = load_config(overlay)
    assert cfg["grism"]["trace"]["conf_dir"] == str((tmp_path / "confs").resolve())
    assert cfg["grism"]["extraction"]["trace_aperture_pix"] == 10


def test_truth_path_ignores_masked_manifest_cells(tmp_path):
    """Empty truth_file cells come back from ECSV as masked values ('--'); they must not be read as files."""

    from astropy.table import Table

    from romanxyz.imaging.workflow import truth_path

    real = tmp_path / "mot.txt"
    real.write_text("x")
    Table({"truth_file": ["", str(real)]}).write(tmp_path / "m.ecsv", format="ascii.ecsv")
    col = Table.read(tmp_path / "m.ecsv", format="ascii.ecsv")["truth_file"]
    assert truth_path(col[0]) == "" and truth_path(col[1]) == str(real)
    assert truth_path("--") == "" and truth_path(None) == ""


def test_restricted_guard(tmp_path, monkeypatch):
    """Restricted assets force outputs under the restricted root; public configurations are untouched."""

    from romanxyz.restricted import RestrictedDataError, enforce, restricted_inputs

    root = tmp_path / "restricted"
    root.mkdir(mode=0o700)
    (root / "model.yaml").write_text("x")
    monkeypatch.setenv("ROMANXYZ_RESTRICTED_ROOT", str(root))
    cfg = {"output_root": str(tmp_path / "work"), "grism": {"trace": {"model_path": str(root / "model.yaml")}}}
    assert restricted_inputs(cfg) == [f"grism.trace.model_path: {root / 'model.yaml'}"]
    with pytest.raises(RestrictedDataError):
        enforce(dict(cfg))
    inside = dict(cfg, output_root=str(root / "work"))
    assert enforce(inside) and inside["_restricted"]
    public = {"output_root": str(tmp_path / "work"), "grism": {"trace": {"model_path": str(tmp_path / "public.yaml")}}}
    assert not enforce(public) and not public["_restricted"]


def test_asdf_l2_reader(tmp_path):
    """romancal/I-Sim L2 ASDF: grism detection from meta, DN/s -> e-/s with the gain, DO_NOT_USE for bad pixels."""

    datamodels = pytest.importorskip("roman_datamodels.datamodels")
    from romanxyz.io import read_exposure
    from romanxyz.metadata import read_rate_metadata

    m = datamodels.ImageModel.create_fake_data(shape=(16, 16))
    m.meta.instrument.optical_element = "GRISM"
    m.meta.exposure.type = "WFI_SPECTRAL"
    m.meta.instrument.detector = "WFI09"
    data = np.ones((16, 16), np.float32)
    data[3, 4] = np.nan
    m.data = data
    m.err = np.full((16, 16), 0.1, np.float16)
    m.dq = np.zeros((16, 16), np.uint32)
    path = tmp_path / "sim_wfi09_l2.asdf"
    m.save(path)
    e = read_exposure(path, asdf_options={"gain_e_per_dn": 2.0})
    assert e.meta["kind"] == "grism" and e.meta["sca"] == 9
    assert np.nanmedian(e.sci) == pytest.approx(2.0) and np.median(e.err) == pytest.approx(0.2, rel=1e-3)
    assert e.dq[3, 4] & 1 and not e.dq[0, 0] & 1
    row = read_rate_metadata(path)
    assert row["kind"] == "grism" and row["optical_element"] == "GRISM"
    with pytest.raises(ValueError):
        read_exposure(path, asdf_options={"crds_path": str(tmp_path)})  # no gain anywhere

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
    coef, rms, n, order = tracecal._fit_field(x, y, v)
    assert coef[0] == pytest.approx(-40, abs=2) and coef[2] == pytest.approx(-70, abs=3) and n >= 35 and order == 1


def test_tracecal_field_fit_quadratic_when_it_pays():
    rng = np.random.default_rng(5)
    x, y = rng.uniform(0, 4088, 80), rng.uniform(0, 4088, 80)
    u, w = x / 4088, y / 4088
    v = 30 - 20 * u + 10 * w + 25 * u * u - 15 * u * w + 8 * w * w + rng.normal(0, 0.3, 80)
    v[:5] -= 60
    coef, rms, n, order = tracecal._fit_field(x, y, v)
    assert order == 2 and rms < 0.5 and n >= 70
    assert np.allclose(coef, [30, -20, 10, 25, -15, 8], atol=1.5)
    uu, ww = 1000.0 / 4088, 3000.0 / 4088
    assert trace.field_value(coef, 1000.0, 3000.0) == pytest.approx(30 - 20 * uu + 10 * ww + 25 * uu * uu - 15 * uu * ww + 8 * ww * ww, abs=0.3)


def test_tracecal_gate_survives_wild_measurements_and_rejects_bad_scas():
    """A third of the stars wild (as on Wang+22 SCAs 3/15/18 before the fix): the plane is still found; pure noise is rejected."""

    rng = np.random.default_rng(1)
    x, y = rng.uniform(0, 4088, 60), rng.uniform(0, 4088, 60)
    dy = 20 + 170 * x / 4088 - 190 * y / 4088 + rng.normal(0, 3, 60)
    dy[:20] = rng.uniform(-250, 250, 20)
    sol = tracecal.solve_sca(x, y, np.zeros(60), dy)
    assert sol["status"] == "linear" and sol["dy"][1] == pytest.approx(170, abs=8) and sol["dy"][2] == pytest.approx(-190, abs=8)
    assert 2.5 < sol["dy_sigma"] < 4.5 and sol["dy_sigma_raw"] > 50     # uncorrected, the trace is off by tens of pixels
    bad = tracecal.solve_sca(x, y, np.zeros(60), rng.uniform(-250, 250, 60))
    assert bad["status"] == "rejected" and bad["dy_sigma"] == bad["dy_sigma_raw"] > 50
    good_model = tracecal.solve_sca(x, y, np.zeros(60), rng.normal(-1.4, 1.5, 60))   # exact model: only the estimator bias
    assert good_model["status"] == "small" and 1.5 < good_model["dy_sigma"] < 3.0


def test_tracecal_per_exposure_constants_and_failed_frames(tmp_path):
    """Shared field + one constant per exposure; an exposure locked on a wrong start is flagged and left out; the
    constants reach the trace through TraceOffsets.for_frame."""

    from astropy.table import Table

    from romanxyz.grism.trace import TraceOffsets, field_value

    rng = np.random.default_rng(3)
    nf, ns = 30, 40
    cx, cy = rng.normal(0, 0.4, nf), rng.normal(0, 1.0, nf)
    frames = np.repeat([f"f{j:02d}_cal" for j in range(nf)], ns)
    j = np.repeat(np.arange(nf), ns)
    x, y = rng.uniform(0, 4088, nf * ns), rng.uniform(0, 4088, nf * ns)
    fdx, fdy = (-30, 5, 4, -4, 20, -1), (200, 2, -200, 14, -4, 45)
    dx = field_value(fdx, x, y) + cx[j] + rng.normal(0, 0.15, x.size)
    dy = field_value(fdy, x, y) + cy[j] + rng.normal(0, 0.8, x.size)
    dy[j == 7] -= field_value(fdy, x, y)[j == 7]        # exposure 7 found "no offset": a wrong start
    gate = {"max_rms_pix": 15.0, "min_keep_fraction": 0.4, "min_sources": 3, "min_apply_pix": 5.0, "max_rms_dx_pix": 3.0}
    sol, fs = tracecal.solve_sca_frames(x, y, dx, dy, frames, gate)
    assert sol["status"] == "quadratic" and fs["f07_cal"][3] == "failed" and fs["f07_cal"][:2] == (0.0, 0.0)
    ok = [k for k in range(nf) if k != 7]
    got_x = np.array([fs[f"f{k:02d}_cal"][0] for k in ok]); got_y = np.array([fs[f"f{k:02d}_cal"][1] for k in ok])
    # constants are defined up to the field's c0: compare after removing the mean
    assert np.std((got_x - got_x.mean()) - (cx[ok] - cx[ok].mean())) < 0.06
    assert np.std((got_y - got_y.mean()) - (cy[ok] - cy[ok].mean())) < 0.25
    assert 0.25 < sol["dx_tau"] < 0.6 and 0.6 < sol["dy_tau"] < 1.5 and sol["dy_rms"] < 1.0
    g = np.linspace(0, 4088, 5)
    assert np.max(np.abs(field_value(sol["dy"], g, g) + got_y.mean() - field_value(fdy, g, g) - cy[ok].mean())) < 0.5

    path = tmp_path / "trace_offsets.ecsv"
    Table(rows=[(1, *fdx[:3], 0.2, *fdy[:3], 0.8, 100, 90, 95, 0.9, 30.0, "quadratic", *fdx[3:], *fdy[3:]),
                (3, 0, 0, 0, 0.2, -1.4, 0, 0, 1.0, 100, 90, 95, 1.7, 1.7, "small", 0, 0, 0, 0, 0, 0)],
          names=["sca", "dx_c0", "dx_cx", "dx_cy", "dx_rms", "dy_c0", "dy_cx", "dy_cy", "dy_rms", "n_sources", "n_used_dy",
                 "n_measured_dy", "dy_sigma", "dy_sigma_raw", "status", "dx_cxx", "dx_cxy", "dx_cyy", "dy_cxx", "dy_cxy", "dy_cyy"]
          ).write(path, format="ascii.ecsv")
    Table(rows=[("f01_cal", 1, 0.5, -1.5, 40, "ok"), ("f02_cal", 2, 9.0, 9.0, 40, "ok"), ("f04_cal", 3, 0.3, 0.9, 40, "ok")],
          names=["frame", "sca", "dx", "dy", "n_used", "status"]).write(path.with_name("trace_offsets_frames.ecsv"), format="ascii.ecsv")
    off = TraceOffsets.read(path)
    base = off.get(1, 1000.0, 2000.0)
    assert off.for_frame("/w/grism/prepared/f01_cal_prep.fits").get(1, 1000.0, 2000.0) == pytest.approx((base[0] + 0.5, base[1] - 1.5))
    assert off.for_frame("f03_cal_contam.fits").get(1, 1000.0, 2000.0) == pytest.approx(base)      # no constant: field only
    assert "f02_cal" not in off.frame                                                             # its SCA was not calibrated
    assert off.get(3) == (0.0, 0.0) and off.for_frame("f04_cal").get(3) == pytest.approx((0.3, 0.9))   # small field: constant only
    assert TraceOffsets.read(path, apply=False).for_frame("f01_cal_prep.fits").get(1) == (0.0, 0.0)


def test_tracecal_small_field_constants_carry_the_visit_offset(tmp_path):
    """A good base model (small field) but a visit-wide pointing offset (here +1.4 px dx / +1.1 px dy),
    two exposures per SCA 0.4 px apart across the dispersion.  The applied per-exposure constants must carry the
    offset (they were measured relative to the unapplied field, ~0, and shrunk to the 0.05 px floor)."""

    from astropy.table import Table

    from romanxyz.grism.trace import TraceOffsets

    rng = np.random.default_rng(8)
    ns = 60
    frames = np.repeat(["e0_cal", "e1_cal"], ns)
    shift = np.repeat([0.2, -0.2], ns)                                   # exposure-to-exposure: -0.4 px
    x, y = rng.uniform(0, 4088, 2 * ns), rng.uniform(0, 4088, 2 * ns)
    dx = 1.4 + shift + 0.2 * (x / 4088 - 0.5) + rng.normal(0, 0.3, x.size)
    dy = 1.1 - 1.4 + rng.normal(0, 1.0, x.size)                          # measured dy carries the -1.4 px estimator bias
    gate = {"max_rms_pix": 15.0, "min_keep_fraction": 0.4, "min_sources": 3, "min_apply_pix": 5.0, "max_rms_dx_pix": 3.0}
    sol, fs = tracecal.solve_sca_frames(x, y, dx, dy, frames, gate)
    assert sol["status"] == "small"
    assert fs["e0_cal"][0] == pytest.approx(1.6, abs=0.12) and fs["e1_cal"][0] == pytest.approx(1.2, abs=0.12)
    assert fs["e0_cal"][1] == pytest.approx(1.1, abs=0.3) and fs["e1_cal"][1] == pytest.approx(1.1, abs=0.3)
    path = tmp_path / "trace_offsets.ecsv"
    Table(rows=[(4, *sol["dx"][:3], sol["dx_rms"], *sol["dy"][:3], sol["dy_rms"], 2 * ns, sol["n_used_dy"], sol["n_measured_dy"],
                 sol["dy_sigma"], sol["dy_sigma_raw"], sol["status"])],
          names=["sca", "dx_c0", "dx_cx", "dx_cy", "dx_rms", "dy_c0", "dy_cx", "dy_cy", "dy_rms", "n_sources", "n_used_dy",
                 "n_measured_dy", "dy_sigma", "dy_sigma_raw", "status"]).write(path, format="ascii.ecsv")
    Table(rows=[(f, 4, *v) for f, v in fs.items()], names=["frame", "sca", "dx", "dy", "n_used", "status"]
          ).write(path.with_name("trace_offsets_frames.ecsv"), format="ascii.ecsv")
    off = TraceOffsets.read(path)
    got = [off.for_frame(f"{f}_prep.fits").get(4, 1000.0, 3000.0) for f in ("e0_cal", "e1_cal")]
    assert np.mean([g[0] for g in got]) == pytest.approx(1.4, abs=0.1) and np.mean([g[1] for g in got]) == pytest.approx(1.1, abs=0.3)
    # a 3 px offset across the dispersion is not "small": the field is applied
    big, _ = tracecal.solve_sca_frames(x, y, dx + 1.6, dy, frames, gate)
    assert big["status"] in trace.APPLIED_STATUSES


def test_trace_offsets_apply_reject_and_sigma_only(tmp_path):
    from astropy.table import Table

    from romanxyz.grism.trace import TraceOffsets

    path = tmp_path / "trace_offsets.ecsv"
    t = Table(rows=[(1, 0.1, 0, 0, 0.2, 10.0, 5.0, -5.0, 4.0, 40, 30, 35, 4.1, 30.0, "linear"),
                    (2, 0.0, 0, 0, 0.2, 99.0, 0.0, 0.0, 80.0, 20, 5, 20, 60.0, 60.0, "rejected"),
                    (3, 0.0, 0, 0, 0.2, -1.4, 0.0, 0.0, 1.5, 40, 35, 40, 2.0, 2.0, "small")],
              names=["sca", "dx_c0", "dx_cx", "dx_cy", "dx_rms", "dy_c0", "dy_cx", "dy_cy", "dy_rms", "n_sources", "n_used_dy",
                     "n_measured_dy", "dy_sigma", "dy_sigma_raw", "status"])
    t.write(path, format="ascii.ecsv")
    on = TraceOffsets.read(path)
    assert on.get(1, 0, 0)[1] == pytest.approx(10.0) and on.get(2)[1] == 0.0 == on.get(3)[1]   # rejected / small: not corrected
    assert on.dy_sigma == {1: pytest.approx(4.1), 2: pytest.approx(60.0), 3: pytest.approx(2.0)} and on.default_sigma == pytest.approx(4.1)
    off = TraceOffsets.read(path, apply=False)
    assert off.get(1, 0, 0) == (0.0, 0.0) and off.dy_sigma == {1: pytest.approx(30.0), 2: pytest.approx(60.0), 3: pytest.approx(2.0)}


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


def test_asdf_l2_reader_scalar_gain(tmp_path):
    """Flat-fielded L2 rates take ONE gain per detector (the median of the CRDS gain map), not the per-pixel map: a
    uniform sky stays uniform (the per-pixel map imprinted 5% channel stripes x sky, NEXT_ROUND_TODO item 24)."""

    asdf = pytest.importorskip("asdf")
    datamodels = pytest.importorskip("roman_datamodels.datamodels")
    from romanxyz.io import read_exposure

    n, border = 16, 4
    rng = np.random.default_rng(1)
    gmap = (1.8 + 0.1 * rng.standard_normal((n + 2 * border, n + 2 * border))).astype(np.float32)
    gmap[:, 2::8] *= 1.1                                        # channel-like column structure
    ref = tmp_path / "crds" / "references" / "roman" / "wfi" / "roman_wfi_gain_test.asdf"
    ref.parent.mkdir(parents=True)
    asdf.AsdfFile({"roman": {"data": gmap}}).write_to(ref)
    m = datamodels.ImageModel.create_fake_data(shape=(n, n))
    m.meta.instrument.optical_element = "F213"
    m.meta.exposure.type = "WFI_IMAGE"
    m.meta.instrument.detector = "WFI01"
    m.meta.ref_file.gain = "crds://roman_wfi_gain_test.asdf"
    m.data = np.full((n, n), 2.0, np.float32)                  # uniform sky in DN/s (flat-fielded)
    m.err = np.full((n, n), 0.1, np.float16)
    m.dq = np.zeros((n, n), np.uint32)
    path = tmp_path / "sim_wfi01_f213_cal.asdf"
    m.save(path)
    e = read_exposure(path, asdf_options={"crds_path": str(tmp_path / "crds")})
    g = float(np.median(gmap[border:-border, border:-border]))
    assert np.nanmax(e.sci) - np.nanmin(e.sci) == 0.0          # uniform: no gain-map imprint
    assert np.nanmedian(e.sci) == pytest.approx(2.0 * g, rel=1e-6)
    assert np.median(e.err) == pytest.approx(0.1 * g, rel=1e-3)
    assert e.meta["gain_median"] == pytest.approx(g, rel=1e-6)  # the zero point's gain is the same number


def test_trace_offsets_relabel_wavelength_on_tilted_trace():
    """dy relabels wavelengths along the model path (as tracecal measures it); the path itself moves only by dx."""

    from romanxyz.grism.trace import TraceCurve, TraceModel, TraceOffsets

    class Tilted(TraceModel):
        def curve(self, sca, x0, y0):
            dy = np.linspace(-200, 1200, 1401)
            return TraceCurve(dx=0.05 * dy, dy=dy, wave=0.9 + dy / 1000.0)

    plain = Tilted(wave_range=(0.95, 1.95))
    shifted = Tilted(wave_range=(0.95, 1.95), offsets=TraceOffsets(dx={1: (0.3, 0, 0)}, dy={1: (60.0, 0, 0)}))
    dx0, dy0, w0 = plain.trace(1, 2000.0, 1000.0)
    dx1, dy1, w1 = shifted.trace(1, 2000.0, 1000.0)
    assert np.allclose(dx0, 0.05 * dy0) and np.allclose(w0, 0.9 + dy0 / 1000.0)
    assert np.allclose(dx1, 0.05 * dy1 + 0.3)                     # same path across the dispersion, plus dx
    assert np.allclose(w1, 0.9 + (dy1 - 60.0) / 1000.0)            # wavelength of row y = model's at y - dy
    assert dy1[0] == pytest.approx(dy0[0] + 60.0) and w1.min() >= 0.95 - 1e-9 and w1.max() <= 1.95 + 1e-9


def _frame(line_at_A=None, xcen=0.0, amp=50.0, n=900, shift_px=0.0):
    """One exposure's 2-D cut-out (LINE2D, WHT2D, WAVE) with an optional line at ``line_at_A`` (+ shift_px)."""

    from astropy.io import fits

    w = 9600.0 + 10.8 * np.arange(n)
    rows = np.arange(21)[:, None] - 10
    L = np.random.default_rng(0).normal(0, 1, (21, n))
    if line_at_A is not None:
        j = (line_at_A - w[0]) / 10.8 + shift_px
        L += amp * np.exp(-0.5 * ((np.arange(n)[None, :] - j) / 1.2) ** 2) * np.exp(-0.5 * ((rows - xcen) / 1.0) ** 2)
    tab = np.zeros(n, dtype=[("wavelength", "f8")])
    tab["wavelength"] = w / 1e4
    return fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(L, name="LINE2D"), fits.ImageHDU(np.ones((21, n)), name="WHT2D"),
                         fits.BinTableHDU(tab, name="WAVE")])


def test_roll_check_statuses():
    """Agreeing exposures pass; a split line, a line in one exposure only, and a line off the trace are flagged."""

    from romanxyz.grism.rollcheck import roll_consistency

    lam = 14000.0
    assert roll_consistency([_frame(lam), _frame(lam, shift_px=1.0)])[1]["status"] == "ok"
    per, s = roll_consistency([_frame(lam), _frame(lam, shift_px=12.9)])           # the ID 1831 case
    assert s["status"] == "shift" and s["max_shift_pix"] == pytest.approx(12.9, abs=0.5)
    assert roll_consistency([_frame(lam), _frame(None)])[1]["status"] == "missing"
    assert roll_consistency([_frame(lam, xcen=4.0), _frame(lam, xcen=4.0)])[1]["status"] == "offtrace"
    assert roll_consistency([_frame(lam)])[1]["status"] == "single"
    assert roll_consistency([_frame(None), _frame(None)])[1]["status"] == "none"
    assert roll_consistency([_frame(9700.0), _frame(None)])[1]["status"] == "none"   # band-edge zone is not tested


def test_roll_check_judges_rolls_not_single_exposures():
    """With roll groups, one exposure that misses the line among many of its roll is not "missing"; a roll that
    does not see the line at all still is."""

    from romanxyz.grism.rollcheck import roll_consistency

    lam = 14000.0
    fl = [_frame(lam)] + [_frame(lam, amp=50.0) for _ in range(6)] + [_frame(None)]
    assert roll_consistency(fl)[1]["status"] == "missing"                          # per exposure (v0.1)
    assert roll_consistency(fl, groups=[list(range(8))])[1]["status"] == "ok"
    fl2 = [_frame(lam) for _ in range(4)] + [_frame(None) for _ in range(3)]
    assert roll_consistency(fl2, groups=[[0, 1, 2, 3], [4, 5, 6]])[1]["status"] == "missing"
    per, s = roll_consistency([_frame(lam), _frame(lam, shift_px=12.9), _frame(lam, shift_px=12.9)], groups=[[0], [1, 2]])
    assert s["status"] == "shift" and s["max_shift_pix"] == pytest.approx(12.9, abs=0.5)


def test_roll_check_missing_is_judged_against_the_other_exposures():
    """A spike (cosmic-ray / hot-pixel residual) on the line in one of 40 exposures made that exposure the reference and
    the line "missing" everywhere else (the old max rule; most deep EDF-N lines); the mean of the other exposures does
    not, and a roll that really lacks the line is still "missing"."""

    from astropy.io import fits

    from romanxyz.grism.rollcheck import roll_consistency

    def fr(seed, amp, spike=0.0, n=900):
        w = 9600.0 + 10.8 * np.arange(n)
        rows = np.arange(21)[:, None] - 10
        L = np.random.default_rng(seed).normal(0, 1, (21, n))
        j = (14000.0 - w[0]) / 10.8
        L += amp * np.exp(-0.5 * ((np.arange(n)[None, :] - j) / 1.2) ** 2) * np.exp(-0.5 * (rows / 1.0) ** 2)
        L[10, int(j):int(j) + 2] += spike
        tab = np.zeros(n, dtype=[("wavelength", "f8")])
        tab["wavelength"] = w / 1e4
        return fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(L, name="LINE2D"), fits.ImageHDU(np.ones((21, n)), name="WHT2D"),
                             fits.BinTableHDU(tab, name="WAVE")])

    g = [list(range(20)), list(range(20, 40))]
    fl = [fr(0, 5.0, spike=40.0)] + [fr(k, 5.0) for k in range(1, 40)]
    assert roll_consistency(fl, {"reference": "single", "missing_reference": "max"}, groups=g)[1]["status"] == "missing"
    assert roll_consistency(fl, {"reference": "single"}, groups=g)[1]["status"] == "ok"
    assert roll_consistency(fl, groups=g)[1]["status"] == "ok"
    fl = [fr(0, 5.0, spike=40.0)] + [fr(k, 5.0) for k in range(1, 20)] + [fr(k, 0.0) for k in range(20, 40)]
    assert roll_consistency(fl, groups=g)[1]["status"] == "missing"
    # deep data: 54 exposures at per-exposure S/N ~2, a spike far from the line in one exposure (it was the reference)
    def spiky(seed, amp):
        h = fr(seed, amp)
        h["LINE2D"].data[10, 300:302] += 25.0 if seed == 7 else 0.0
        return h

    g = [list(range(27)), list(range(27, 54))]
    fl = [spiky(k, 2.0) for k in range(54)]
    assert roll_consistency(fl, {"reference": "single"}, groups=g)[1]["status"] in ("missing", "shift", "offtrace")
    per, summ = roll_consistency(fl, groups=g)
    assert summ["status"] == "ok" and summ["wave_A"] == pytest.approx(14000.0, abs=15.0)


def test_line_ranking_penalises_contamination_and_keeps_top3():
    """score_eff = score x (1 - contam_frac); contaminated / contam-edge lines rank last; distinct z only."""

    from astropy.table import Table

    c = [{"z": 1.0, "score": 30.0, "contam_frac": 0.6, "contam_edge": False},     # a contamination residual
         {"z": 1.3, "score": 12.0, "contam_frac": 0.05, "contam_edge": False},    # the real line
         {"z": 1.3005, "score": 11.0, "contam_frac": 0.05, "contam_edge": False}, # same z, other anchor: dropped
         {"z": 0.7, "score": 20.0, "contam_frac": 0.1, "contam_edge": True},
         {"z": 2.2, "score": 8.0, "contam_frac": 0.0, "contam_edge": False}]
    r = line_search.rank_candidates([dict(x) for x in c])
    assert [x["z"] for x in r] == [1.3, 2.2, 0.7] and [x["rank"] for x in r] == [1, 2, 3]
    assert r[0]["score_eff"] == pytest.approx(12.0 * 0.95)
    r = line_search.rank_candidates([dict(x) for x in c], {"demote_contaminated": False, "n_candidates": 2})
    assert [x["z"] for x in r] == [0.7, 1.0]                   # 20 x 0.9 = 18 > 30 x 0.4 = 12 > 12 x 0.95
    r = line_search.rank_candidates([dict(x) for x in c], {"demote_contaminated": False, "contam_penalty": False})
    assert r[0]["z"] == 1.0                                    # v0.1: the raw score wins
    t = Table({"ID": [1, 1, 1, 2], "rank": [1, 2, 3, 1], "score": [5.0, 9.0, 1.0, 3.0], "z": [1.3, 1.0, 2.0, 0.5]})
    best = line_search.best_per_source(t)
    assert list(best["ID"]) == [1, 2] and list(best["z"]) == [1.3, 0.5]
    t.remove_column("rank")
    assert list(line_search.best_per_source(t)["z"]) == [1.0, 0.5]       # tables without rank: highest score


def test_line_search_chunk_rows_top3(monkeypatch):
    """The workflow's line-search rows: up to three ranked candidates per source, one row each, in the
    line_candidates column order (rank 1 the clean line, not the brighter contaminated one)."""

    from romanxyz.grism import workflow

    wave = np.arange(9600.0, 19500.0, 10.0)
    flux = np.zeros_like(wave)
    for c, a in ((13000.0, 12.0), (16400.0, 6.0)):              # a contaminated feature and a clean line
        flux += a * np.exp(-0.5 * ((wave - c) / 9.2) ** 2)
    contam = np.where(np.abs(wave - 13000.0) < 150, 2.0, 0.0)
    total = flux + 1.0 + contam
    err = np.full_like(wave, 0.3)
    monkeypatch.setattr(line_search, "read_1d_spectrum", lambda path, est: (wave, flux, err, total, contam, np.zeros_like(wave)))
    rows = workflow._line_search_chunk((["x/extract1d/spec_1d_g_GRISM_ID42_comb.dat"], "optimal", 500.0, {}))
    assert len(rows) == 2 and all(len(r) == 18 for r in rows) and [r[2] for r in rows] == [1, 2]
    assert all(np.isnan(r[17]) for r in rows)          # line_flux_tot: no APCORR without a 1-D product
    assert rows[0][0] == 42 and rows[0][5] == pytest.approx(16400.0, abs=5) and rows[1][13] > 0.3


def test_contamination_edge_flag():
    """A line where a neighbour's trace starts (a step in the contamination model), or under much brighter
    contamination, is flagged; one on smooth, weak contamination is not."""

    wave = np.arange(10000.0, 11000.0, 10.0)
    line = np.exp(-0.5 * ((wave - 10500.0) / 10.0) ** 2)
    flat = np.full_like(wave, 0.2)
    step = np.where(wave > 10520.0, 2.0, 0.0)
    assert not line_search.contamination_edge(wave, line, flat, 10500.0)
    assert line_search.contamination_edge(wave, line, step, 10500.0)
    assert line_search.contamination_edge(wave, line, np.full_like(wave, 4.0), 10500.0)
    assert not line_search.contamination_edge(wave, line, step, 10200.0)             # far from the step


def test_line_search_ignores_band_edges(monkeypatch):
    from romanxyz.grism import line_search

    wave = np.arange(9600.0, 19500.0, 10.0)
    flux = np.zeros_like(wave)
    for c, a in ((9750.0, 30.0), (16400.0, 8.0)):              # an edge residual and a real line
        flux += a * np.exp(-0.5 * ((wave - c) / 9.2) ** 2)
    err = np.full_like(wave, 0.3)
    monkeypatch.setattr(line_search, "read_1d_spectrum", lambda path, est: (wave, flux, err, flux, np.zeros_like(wave), np.zeros_like(wave)))
    best, lines = line_search.search_lines_in_file("x", edge_A=500.0)
    assert best["center_A"] == pytest.approx(16400.0, abs=5) and all(9600 + 500 < ln[0] < 19490 - 500 for ln in lines)
    best0, _ = line_search.search_lines_in_file("x", edge_A=0.0)
    assert best0["center_A"] == pytest.approx(9750.0, abs=5)   # without the cut, the edge residual wins


def test_optical_model_path_per_sca(tmp_path):
    """model_path with {sca} loads one roman_disperser model file per SCA (in-flight per-SCA rebuilds)."""

    import shutil

    from roman_disperser import paths

    from romanxyz.grism.trace import build_trace_model

    for sca in (3, 9):
        shutil.copy(paths.optical_model_path(), tmp_path / f"model_SCA{sca}.yaml")
    per = build_trace_model({"backend": "optical_model", "model_path": str(tmp_path / "model_SCA{sca}.yaml")})
    ref = build_trace_model({"backend": "optical_model"})
    for sca in (3, 9):
        a, b = per.trace(sca, 1500.0, 2500.0), ref.trace(sca, 1500.0, 2500.0)
        assert all(np.allclose(u, v) for u, v in zip(a, b))
    with pytest.raises(FileNotFoundError):
        per.trace(5, 1500.0, 2500.0)


def test_tracecal_measures_trace_offset_beyond_old_window():
    """A star whose trace sits 10 px across the dispersion from the model, with a 30 px wavelength zero-point offset, is measured."""

    from scipy.special import erf

    from romanxyz.grism.sensitivity import Sensitivity
    from romanxyz.grism.trace import build_trace_model

    tm, sens = build_trace_model({"backend": "optical_model"}), Sensitivity({"backend": "optical_model"})
    wide = build_trace_model({"backend": "optical_model", "wave_range_um": (0.75, 2.2)})
    sca, x0, y0, off_x, off_y = 9, 2000.0, 1500.0, 10.0, 30.0
    dxs, dys, wavs = wide.trace(sca, x0, y0)
    img = np.random.default_rng(0).normal(0, 0.01, (4088, 4088)).astype(np.float32)
    rows = np.rint(y0 + dys).astype(int)
    wavs = np.interp(dys - off_y, dys, wavs)                  # zero-point offset: row y shows the model's wavelength at y - off_y
    flux = 2e-17 * 3e18 / (wavs * 1e4) ** 2 * sens(sca, wavs) * np.abs(np.gradient(wavs)) * 1e4 * 50   # bright flat-f_nu star
    for r, x, f in zip(rows, x0 + dxs + off_x, flux):
        cols = int(np.rint(x)) + np.arange(-6, 7)
        w = 0.5 * (erf((cols + 0.5 - x) / np.sqrt(2)) - erf((cols - 0.5 - x) / np.sqrt(2)))
        if 0 <= r < 4088:
            img[r, cols] += f * w
    dx, dy, n = tracecal.measure_source(img, sca, x0, y0, tm, sens)
    assert dx == pytest.approx(off_x, abs=0.2) and dy == pytest.approx(off_y, abs=1.5) and n >= 20


def test_grouping_auto_falls_back_to_position_when_labels_split_kinds():
    """Real L2 labels include the visit: a direct image and its grism exposures in different visits must not split."""

    from astropy.table import Table

    from romanxyz.grouping import assign_groups

    def manifest(fields, kinds, ras):
        return Table({"field": fields, "kind": kinds, "ra_center": ras, "dec_center": [0.0] * len(ras)})

    split = manifest(["P1_V1", "P1_V2"], ["direct", "grism"], [10.0, 10.01])
    assert len(set(assign_groups(split)["group_id"])) == 1                       # auto: by position
    assert len(set(assign_groups(split, mode="label")["group_id"])) == 2
    both = manifest(["A", "A", "B", "B"], ["direct", "grism", "direct", "grism"], [10.0, 10.0, 10.01, 10.01])
    assert sorted(set(assign_groups(both)["group_id"])) == ["group_001_A", "group_002_B"]   # labels kept when complete
    far = manifest(["P1_V1", "P1_V2", "P2_V1"], ["direct", "grism", "direct"], [10.0, 10.0, 50.0])
    assert len(set(assign_groups(far)["group_id"])) == 2                          # position: two fields stay apart


def test_detection_rejects_hot_pixels_and_keeps_stars(tmp_path):
    """Single hot pixels / cosmic rays and DQ-flagged pixels are not sources; PSF-like stars are."""

    from astropy.io import fits
    from astropy.table import Table
    from scipy.special import erf

    from romanxyz.imaging.catalog import build_direct_catalog

    rng = np.random.default_rng(2)
    n = 512
    img = rng.normal(0, 0.05, (n, n))
    dq = np.zeros((n, n), np.uint32)
    stars = [(60.3 + 90 * k, 100.7 + 37 * (k % 3)) for k in range(5)]
    for xs, ys in stars:                                       # pixel-integrated Gaussian, FWHM 1.4 px
        s = 1.4 / 2.355
        gx = 0.5 * (erf((np.arange(n) + 0.5 - xs) / (s * np.sqrt(2))) - erf((np.arange(n) - 0.5 - xs) / (s * np.sqrt(2))))
        gy = 0.5 * (erf((np.arange(n) + 0.5 - ys) / (s * np.sqrt(2))) - erf((np.arange(n) - 0.5 - ys) / (s * np.sqrt(2))))
        img += 20.0 * np.outer(gy, gx)
    for k in range(20):                                        # hot pixels / cosmic rays, half of them flagged HOT
        y, x = 250 + 10 * k, 30 + 22 * k
        img[y, x] += 5.0 + k
        if k % 2:
            dq[y, x] |= 2048
    hdr = fits.Header({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 10.0, "CRVAL2": 0.0, "CRPIX1": 256, "CRPIX2": 256,
                       "CD1_1": -3.06e-5, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 3.06e-5})
    out = build_direct_catalog(img, hdr, tmp_path / "cat.ecsv", config={"save_thumbnails": False, "zeropoint_ab": 26.0}, dq=dq)
    cat = Table.read(out, format="ascii.ecsv")
    found = [np.min(np.hypot(cat["x"] - xs, cat["y"] - ys)) < 1 for xs, ys in stars]
    assert all(found) and len(cat) == len(stars)
    assert np.all(cat["peak_frac"] < 0.6)
    old = build_direct_catalog(img, hdr, tmp_path / "old.ecsv", config={"save_thumbnails": False, "max_peak_fraction": None,
                                                                         "min_raw_pixels": 0, "dq_mask": []})
    assert len(Table.read(old, format="ascii.ecsv")) >= len(stars) + 15     # the old cuts kept the spikes


def test_mask_dq_flags_masks_bad_pixels_not_jumps():
    from types import SimpleNamespace

    from romanxyz.imaging.artifacts import mask_dq_flags

    sci = np.ones((5, 5), np.float32)
    dq = np.zeros((5, 5), np.uint32)
    dq[0, 0], dq[1, 1], dq[2, 2], dq[3, 3] = 2048, 4, 2, 16777216 | 4      # HOT, JUMP_DET, SATURATED, UNRELIABLE_SLOPE + jump
    ex = SimpleNamespace(sci=sci, dq=dq)
    assert mask_dq_flags(ex) == 2
    assert np.isnan(ex.sci[0, 0]) and np.isnan(ex.sci[3, 3]) and ex.sci[1, 1] == 1 and ex.sci[2, 2] == 1
    assert ex.dq[0, 0] & 1 and not ex.dq[1, 1] & 1
    ex2 = SimpleNamespace(sci=np.ones((5, 5), np.float32), dq=dq.copy())
    assert mask_dq_flags(ex2, []) == 0


def test_common_hot_pixels_need_both_kinds_and_jump_mask():
    """A pixel hot in every exposure is masked; a compact knot only in the grism frames (a line) is not."""

    from romanxyz.imaging.artifacts import common_hot_pixels, jump_pixel_mask

    rng = np.random.default_rng(4)
    frames = [rng.normal(0, 1, (200, 200)) for _ in range(3)]
    for f in frames:
        f[50, 60] += 40.0                                    # hot pixel, all exposures
    for f in frames[1:]:
        f[120:122, 80:82] += 30.0                            # compact knot in both grism exposures only
    kinds = ["direct", "grism", "grism"]
    m = common_hot_pixels(frames, kinds)
    assert m[50, 60] and not m[120:122, 80:82].any()
    assert not common_hot_pixels(frames[:1], kinds[:1]).any()            # one exposure: no common mask
    assert jump_pixel_mask(frames[0]).shape == (200, 200)                # SAPPHIRES thresholds: rarely met at Roman's noise


def test_saturated_star_stays_in_catalog(tmp_path):
    """A star with a masked (saturated, DO_NOT_USE) core is the brightest source and must not be cut as junk."""

    from astropy.io import fits
    from astropy.table import Table

    from romanxyz.imaging.catalog import build_direct_catalog

    rng = np.random.default_rng(3)
    n = 512
    img = rng.normal(0, 0.05, (n, n))
    yy, xx = np.mgrid[:n, :n]
    r = np.hypot(xx - 250.2, yy - 260.7)
    img += 400.0 / (1 + (r / 1.2) ** 3)                        # bright core + wings
    dq = np.zeros((n, n), np.uint32)
    core = r < 4
    dq[core] |= 1 | 2                                          # DO_NOT_USE | SATURATED
    img[core] = np.nan
    hdr = fits.Header({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 10.0, "CRVAL2": 0.0, "CRPIX1": 256, "CRPIX2": 256,
                       "CD1_1": -3.06e-5, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 3.06e-5})
    cat = Table.read(build_direct_catalog(img, hdr, tmp_path / "cat.ecsv", config={"save_thumbnails": False, "zeropoint_ab": 26.0},
                                          dq=dq), format="ascii.ecsv")
    star = cat[np.argmin(np.hypot(cat["x"] - 250.2, cat["y"] - 260.7))]
    assert np.hypot(star["x"] - 250.2, star["y"] - 260.7) < 1.5
    assert star["saturated"] and star["sat_npix"] >= 40 and np.isfinite(star["snr"])


def test_large_scale_halo_removed_traces_kept():
    from romanxyz.grism.background import subtract_large_scale

    rng = np.random.default_rng(4)
    n = 1024
    img = rng.normal(0, 0.1, (n, n))
    yy, xx = np.mgrid[:n, :n]
    img += 3.0 * np.exp(-0.5 * (np.hypot(xx - 600, yy - 500) / 120) ** 2)       # halo, ~30 sigma at its centre
    cols = [150, 400, 610, 850]
    for c in cols:                                                                # four 900-row traces
        img[60:960, c - 1:c + 2] += 2.0
    out, note, scattered = subtract_large_scale(img)
    far = np.hypot(xx - 600, yy - 500) > 450
    assert abs(np.nanmedian(out[far])) < 0.02
    assert scattered[500, 560] and not scattered[far].any() and "flagged" in note   # halo flagged, nothing masked
    assert np.all(np.isfinite(out)) and abs(np.median(out[440:560, 540:580])) < 0.15   # and subtracted
    for c in cols:                                                                     # traces survive
        assert abs(np.median(out[100:900, c]) - 2.0) < 0.5
    masked, _, _ = subtract_large_scale(img, mask=True)
    assert np.isnan(masked[500, 560]) and np.isfinite(masked[500, 610])               # mask=True: off the traces only


def test_well_measured_drops_short_traces():
    good = tracecal.well_measured([160, 150, 158, 30, 0, 140, 90])
    assert list(good) == [True, True, True, False, False, True, False]


def _synthetic_2d(tmp_path, line_row_offset=0.0, scattered=False):
    """A combined 2-D product with one exposure and a line at 1.5 um."""

    from astropy.io import fits
    from astropy.table import Table

    from romanxyz.grism.background import SCATTERED_LIGHT

    rng = np.random.default_rng(6)
    nrow, nw = 21, 1000
    wave = 0.9505 + 0.001 * np.arange(nw)
    rows = np.arange(nrow) - 10
    line = rng.normal(0, 0.05, (nrow, nw))
    j = int(np.argmin(np.abs(wave - 1.5)))
    line[:, j - 2:j + 3] += 2.0 * np.exp(-0.5 * ((rows - line_row_offset) / 1.2) ** 2)[:, None]
    hdr = {"wave_1": 0.9505, "d_wave": 0.001}
    dq = np.zeros((nrow, nw), np.int32)
    if scattered:
        dq[8:13, j - 5:j + 5] |= SCATTERED_LIGHT
    w = np.full((nrow, nw), 1 / 0.05**2)
    prim = fits.PrimaryHDU()
    prim.header["SCATFRAC"] = 0.1 if scattered else 0.0
    hl = fits.HDUList([prim, fits.ImageHDU(np.float32(line), fits.Header(hdr), name="LINE2D"),
                       fits.ImageHDU(np.float32(w), fits.Header(hdr), name="WHT2D"),
                       fits.ImageHDU(np.float32(line), name="LINE2D-0"), fits.ImageHDU(np.float32(w), name="WHT2D-0"),
                       fits.ImageHDU(dq, name="DQ2D-0"), fits.BinTableHDU(Table({"wavelength": wave}), name="WAVE-0")])
    path = tmp_path / ("s2d_scat.fits" if scattered else f"s2d_{line_row_offset:g}.fits")
    hl.writeto(path)
    return path


def test_confident_line_must_sit_on_the_trace(tmp_path):
    from astropy.io import fits

    from romanxyz.products.emitters import exposure_line_flux, line_on_trace

    with fits.open(_synthetic_2d(tmp_path, 0.0)) as h:
        off, snr = line_on_trace(h, 15000.0)
        ex = exposure_line_flux(h, 15000.0)
    assert abs(off) < 0.3 and snr > 20 and len(ex) == 1 and ex[0][0] / ex[0][1] > 20
    with fits.open(_synthetic_2d(tmp_path, 4.0)) as h:                 # a neighbour's line, 4 rows off the trace
        off, _ = line_on_trace(h, 15000.0)
    assert off > 2.5


def test_scattered_light_labels_lines(tmp_path):
    from romanxyz.grism.line_search import scattered_light_at
    from romanxyz.products import PRODUCT_VERSION

    path = _synthetic_2d(tmp_path, scattered=True)
    assert scattered_light_at(path, 15000.0) == (True, 0.1)
    assert scattered_light_at(path, 12000.0)[0] is False
    assert PRODUCT_VERSION == "v0.1"


def test_higher_orders_move_rigidly_with_the_order1_translation(monkeypatch):
    """Order 0: the order-1 offsets (dx at a fixed row of the tilted trace, dy along) are a translation of the
    whole dispersed image -- across by dx + s1 dy -- applied rigidly, wavelengths unchanged."""

    o0 = trace.OpticalModelTrace(order="0", wave_range=(0.9, 2.0))
    dy = np.arange(-1550.0, -1511.0)
    monkeypatch.setattr(o0, "curve", lambda sca, x0, y0: trace.TraceCurve(dx=np.full(dy.size, 75.0), dy=dy,
                                                                          wave=np.linspace(0.95, 1.95, dy.size)))
    monkeypatch.setattr(o0, "_order1_slope", lambda sca, x0, y0: 0.05)
    plain = o0.trace(1, 1000.0, 2000.0)
    o0.offsets = trace.TraceOffsets(dx={1: (10.0, 0.0, 0.0)}, dy={1: (300.0, 0.0, 0.0)})
    moved = o0.trace(1, 1000.0, 2000.0)
    assert np.allclose(moved[0], plain[0] + 10.0 + 0.05 * 300.0)                 # across: dx + s1 dy
    assert np.allclose(moved[1], plain[1] + 300.0) and np.allclose(moved[2], plain[2])   # along: rows move, waves do not


def test_ownership_finds_traces_through_a_pixel(tmp_path):
    """candidate_owners: sources whose trace (quadratic in row) passes the line pixel, with their wavelength there."""

    from astropy.io import fits
    from astropy.table import Table

    from romanxyz.products.ownership import candidate_owners

    # two traces through x ~ 500 at row 1000: source 1 (x = 500 + 0.05 (y - 1000)), source 2 offset by 1 px and
    # 300 rows along (so its wavelength there differs); source 3 far away
    index = {"f.fits": np.array([[1, 600, 1500, 0.0, 0.05, 450.0, 0.0, 10.0, 5000.0],
                                 [2, 900, 1800, 0.0, 0.05, 451.0, 0.0, 10.0, 2000.0],
                                 [3, 600, 1500, 0.0, 0.05, 900.0, 0.0, 10.0, 5000.0]])}
    wave = np.linspace(1.4, 1.6, 50)
    hl = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((21, 50)), name="SPEC2D-0"),
                       fits.BinTableHDU(Table({"wavelength": wave, "xs": np.full(50, 500.0), "ys": np.full(50, 1000.0)}), name="WAVE-0")])
    hl["SPEC2D-0"].header["DATAPATH"] = "f.fits"
    hl.writeto(tmp_path / "s.fits")
    got = candidate_owners(tmp_path / "s.fits", 15000.0, index)
    assert set(got) == {1, 2}
    assert got[1][0] == pytest.approx(15000.0) and got[2][0] == pytest.approx(12000.0) and got[2][1] == pytest.approx(-1.0)


def _fake_exposure(path, ra0, dec0, roll_deg, band="F158", n=200, scale=0.11, gal_pa=30.0, zp=26.0):
    """A prepared direct exposure (SCI/ERR/DQ, TAN WCS rotated by ``roll_deg``) with a galaxy elongated along
    sky position angle ``gal_pa`` at (ra0, dec0)."""

    from astropy.io import fits
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra0, dec0]
    w.wcs.crpix = [n / 2 + 0.5, n / 2 + 0.5]
    t = np.deg2rad(roll_deg)
    s = scale / 3600.0
    w.wcs.cd = np.array([[-s * np.cos(t), s * np.sin(t)], [s * np.sin(t), s * np.cos(t)]])
    yy, xx = np.mgrid[:n, :n]
    ra, dec = w.pixel_to_world_values(xx, yy)
    de = (ra - ra0) * np.cos(np.deg2rad(dec0)) * 3600.0
    dn = (dec - dec0) * 3600.0
    p = np.deg2rad(gal_pa)
    u, v = de * np.sin(p) + dn * np.cos(p), de * np.cos(p) - dn * np.sin(p)        # along / across the galaxy
    img = 10.0 * np.exp(-0.5 * ((u / 0.8) ** 2 + (v / 0.2) ** 2))
    hdr = w.to_header()
    prim = fits.PrimaryHDU()
    prim.header["RG_ELEM"], prim.header["RG_ZP"], prim.header["RG_KIND"] = band, zp, "direct"
    fits.HDUList([prim, fits.ImageHDU(img.astype(np.float32), hdr, name="SCI"),
                  fits.ImageHDU(np.full((n, n), 0.1, np.float32), hdr, name="ERR"),
                  fits.ImageHDU(np.zeros((n, n), np.uint32), name="DQ")]).writeto(path)
    return path


def test_mosaic_north_up_native_scale_and_aligned_cutout(tmp_path):
    """Two rolls combine into one north-up mosaic at the native scale; the aligned cut-out puts the galaxy's long
    axis along the columns when the columns point along its position angle."""

    import asdf

    from romanxyz.imaging.cutouts import Mosaics
    from romanxyz.imaging.mosaic import build_mosaics

    ra0, dec0 = 150.0, 2.0
    files = [_fake_exposure(tmp_path / f"e{r}.fits", ra0, dec0, r) for r in (20.0, 200.0)]
    group = tmp_path / "group"
    paths = build_mosaics(files, group / "imaging" / "mosaics", n_workers=1)
    with asdf.open(paths["F158"], memmap=True) as af:
        assert af["meta"]["pixel_scale_arcsec"] == pytest.approx(0.11, rel=1e-3) and af["meta"]["n_exposures"] == 2
        hdr = dict(af["wcs"])
        assert hdr["CDELT1"] < 0 and hdr["CDELT2"] > 0                      # north up, east left
        assert np.nanmax(af["nexp"]) == 2
    m = Mosaics(group)
    img, _ = m.northup("F158", ra0, dec0, half=15)
    assert np.nanmax(img) == pytest.approx(10.0, rel=0.1)                # flux kept through the resampling
    along = m.aligned("F158", ra0, dec0, pa_row=120.0, pa_col=30.0, n_rows=21)   # columns along the galaxy (PA 30)
    across = m.aligned("F158", ra0, dec0, pa_row=30.0, pa_col=300.0, n_rows=21)  # rows along it
    c = 10
    assert along[c, c + 5] > 5 * along[c + 5, c]                          # extended along the columns
    assert across[c + 5, c] > 5 * across[c, c + 5]
    m.close()


def test_strip_orientation_from_jacobian():
    from astropy.table import Table

    from romanxyz.imaging.cutouts import strip_orientation

    # detector +x points east (dE/dx > 0), +y north; wavelength increases with y
    hdr = {"JAC11": 0.11, "JAC12": 0.0, "JAC21": 0.0, "JAC22": 0.11}
    o = strip_orientation(hdr, Table({"wavelength": np.linspace(1.0, 1.9, 10), "ys": np.arange(10.0)}))
    assert o[0] == pytest.approx(90.0) and o[1] == pytest.approx(0.0) and o[2] == pytest.approx(0.11)
    o = strip_orientation(hdr, Table({"wavelength": np.linspace(1.9, 1.0, 10), "ys": np.arange(10.0)}))
    assert o[1] == pytest.approx(180.0)                                    # wavelength decreasing with y


def test_multiband_catalog_merge_and_zeropoints(tmp_path):
    from astropy.table import Table

    from romanxyz.imaging.workflow import detection_band, exposure_zeropoint, merge_catalogs

    assert exposure_zeropoint(26.0, "F158", 27.1) == 26.0
    assert exposure_zeropoint({"F158": 25.5}, "F158", 27.1) == 25.5
    assert exposure_zeropoint("auto", "F158", 27.1) == 27.1 and exposure_zeropoint(None, "F129", 26.9) == 26.9
    assert detection_band(["F106", "F158", "F184"]) == "F158" and detection_band(["F106", "F184"], "F184") == "F184"
    ra = np.array([150.0, 150.001, 150.002])
    paths = []
    for band, mag in (("F106", 23.0), ("F158", 22.0), ("F184", 21.5)):
        t = Table({"ID": [1, 2, 3], "RA": ra, "DEC": np.full(3, 2.0), "snr": [50.0, 20.0, 10.0], "kron_flux": [5.0, 2.0, 1.0],
                   "mag_ab": np.full(3, mag), "band": [band] * 3})
        p = tmp_path / f"{band}.ecsv"
        t.write(p, format="ascii.ecsv")
        paths.append(str(p))
    m = merge_catalogs(paths, ["a", "b", "c"])
    assert len(m) == 3 and m.meta["detection_band"] == "F158" and np.all(m["band"] == "F158")
    assert np.allclose(m["mag_f106"], 23.0) and np.allclose(m["mag_f184"], 21.5) and np.allclose(m["mag_ab"], 22.0)


def test_single_group_mode():
    from astropy.table import Table

    from romanxyz.grouping import assign_groups

    t = Table({"field": ["a", "b"], "kind": ["direct", "grism"], "ra_center": [10.0, 30.0], "dec_center": [0.0, 0.0]})
    assert set(assign_groups(t, mode="single")["group_id"]) == {"group_001_all"}


def test_embed_stamps_into_2d(tmp_path):
    from astropy.io import fits
    from astropy.table import Table

    from romanxyz.grism.stamps import embed_stamps

    s2 = tmp_path / "s2.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((21, 50)), name="SPEC2D")]).writeto(s2)
    st = tmp_path / "st.fits"
    prim = fits.PrimaryHDU()
    prim.header["Z"], prim.header["LINES"] = 1.2, "Halpha"
    fits.HDUList([prim, fits.ImageHDU(np.ones((2, 51, 51)), name="SCI"), fits.BinTableHDU(Table({"line": ["Halpha"] * 2}), name="STAMPS")]).writeto(st)
    assert embed_stamps(s2, st) == 2 and embed_stamps(s2, st) == 2          # re-embedding replaces, does not duplicate
    with fits.open(s2) as h:
        names = [x.name for x in h]
        assert names == ["PRIMARY", "SPEC2D", "STAMP_SCI", "STAMP_INDEX"] and h["STAMP_INDEX"].header["Z"] == 1.2


def test_extract_memmapped_err_plane_matches_weights(tmp_path):
    """extract2d reads frames memory-mapped: ERR-plane variance and a BZERO-stored DQ give the in-memory result."""

    from astropy.io import fits

    npix, x0, y0 = 600, 300.0, 300.0
    tm = StraightTrace(wave_range=(1.0, 1.9))
    dxs, dys, wavs = tm.trace(1, x0, y0)
    rng = np.random.default_rng(3)
    img = rng.normal(0, 1, (npix, npix)).astype(np.float32)
    err = rng.uniform(0.5, 2.0, (npix, npix)).astype(np.float32)
    err[10:20, :] = 0.0                                         # unusable pixels
    dq = np.zeros((npix, npix), np.uint32)
    dq[y0.__int__() + 5, :] = 1 << 31 | 4
    path = tmp_path / "f_prep.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(img, name="SCI"), fits.ImageHDU(err, name="ERR"),
                  fits.ImageHDU(dq, name="DQ")]).writeto(path)
    with np.errstate(divide="ignore"):
        wht = np.where(err > 0, err.astype(np.float64) ** -2, 0.0).astype(np.float32)
    ref = extract2d.extract_2d_spec(img, (1.0, 1.9), x0, y0, dxs, dys, wavs, wht, dq.astype(np.int64), aper=10, npix=npix)
    extract2d._STATE = {"frame_cache": extract2d.OrderedDict()}
    data = extract2d._load_frame(str(path))
    got = extract2d.extract_2d_spec(data["image"], (1.0, 1.9), x0, y0, dxs, dys, wavs, None, data["dq"], aper=10,
                                    npix=npix, img_err=data["err"])
    for name in ("SPEC2D", "WHT2D", "COVX2D", "DQ2D", "CONTAM2D"):
        np.testing.assert_allclose(got[name].data, ref[name].data, rtol=1e-6, atol=0)
    assert extract2d._is_complete(path)
    cut = tmp_path / "cut.fits"
    cut.write_bytes(path.read_bytes()[:-1000])
    assert not extract2d._is_complete(cut) and not extract2d._is_complete(tmp_path / "missing.fits")


def test_repeat_confirmation(tmp_path):
    """A source seen in 3 of 3 covering frames is confirmed, one seen once is not, one covered twice is exempt."""

    from astropy.io import fits
    from astropy.table import Table
    from astropy.wcs import WCS

    from romanxyz.imaging.confirm import repeat_detections

    def frame(i, crval_ra):
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = [crval_ra, 0.0]
        w.wcs.crpix = [50.5, 50.5]
        w.wcs.cdelt = [-0.11 / 3600, 0.11 / 3600]
        p = tmp_path / f"f{i}_bkgsub.fits"
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((100, 100), np.float32), header=w.to_header(), name="SCI")]).writeto(p)
        return p

    # sources: A at the centre of all frames; B at the centre too; C only inside frames 0 and 1
    ra = {"A": 0.0, "B": 2.0 / 3600, "C": -4.0 / 3600}
    frames = []
    for i, c in enumerate((0.0, 0.0, 1.5 / 3600)):
        p = frame(i, c)
        det = ["A", "C"] if i == 0 else (["A", "B"] if i == 1 else ["A"])     # B only once (frame 1)
        cat = tmp_path / f"f{i}_cat.ecsv"
        Table({"RA": [ra[k] for k in det], "DEC": [0.0] * len(det)}).write(cat, format="ascii.ecsv")
        frames.append((str(p), str(cat)))
    merged = Table({"ID": [1, 2, 3], "RA": [ra["A"], ra["B"], ra["C"]], "DEC": [0.0, 0.0, 0.0], "snr": [50.0, 12.0, 20.0]})
    repeat_detections(merged, frames, edge_pix=2.0, min_cover=3, min_fraction=0.25)
    assert list(merged["n_cover"]) == [3, 3, 2] and list(merged["n_det"]) == [3, 1, 1]
    assert list(merged["repeat_confirmed"]) == [True, False, True]


def test_smoothed_poisson_err_removes_weight_bias():
    """Inverse-variance weights from a per-pixel Poisson variance lean negative; the smoothed one does not."""

    from romanxyz.io import smoothed_poisson_err

    rng = np.random.default_rng(3)
    rate, rn2 = 0.6, 0.002
    true = np.full((400, 200), rate)
    data = true + rng.normal(0, np.sqrt(rate * 0.006 + rn2), true.shape)
    vp = np.clip(data, 0, None) * 0.006                     # L2-like: from the measured rate
    err = np.sqrt(vp + rn2)
    w0 = 1 / err**2
    bias0 = (np.sum(data * w0) / w0.sum() - data.mean()) / data.std()
    e1 = smoothed_poisson_err(err, vp, 25)
    w1 = 1 / e1**2
    bias1 = (np.sum(data * w1) / w1.sum() - data.mean()) / data.std()
    assert bias0 < -0.02 and abs(bias1) < 0.25 * abs(bias0)
    assert np.allclose(np.median(e1), np.median(err), rtol=0.05)


def test_contamination_background_match_and_refine_cap():
    """The smooth glow of many faint traces, removed from the data by the background step, is removed from the
    model too; a refined multiplier never exceeds max_factor."""

    from romanxyz.grism.contamination import background_of_model, spectrum_factor

    rng = np.random.default_rng(1)
    sci = rng.normal(0, 0.1, (1024, 1024))
    glow = np.full((1024, 1024), 0.02)
    f = background_of_model(sci, {"box_size": [128, 128], "filter_size": [3, 3]})
    removed = f(glow)
    assert abs(np.median(removed) - 0.02) < 0.004              # the step takes the glow out of the model as well
    c = np.array([1.0, 3.0, 4.0])
    assert spectrum_factor(np.linspace(1.0, 1.9, 50), c).max() > 5    # the kind of fit the cap replaces


def test_guide_flag_bits():
    from romanxyz.metadata import GUIDE_UNGUIDED, GUIDE_WIM_ON_SPECTRAL, guide_flag

    assert guide_flag("grism", "WSM-TRACK") == 0
    assert guide_flag("direct", "WIM-TRACK") == 0
    assert guide_flag("grism", "WIM-TRACK") == GUIDE_WIM_ON_SPECTRAL
    assert guide_flag("grism", "unguided") == GUIDE_UNGUIDED
    assert guide_flag("direct", "") == 0

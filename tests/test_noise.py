"""Noise propagation checked against Monte Carlo realisations of synthetic frames."""

import numpy as np
import pytest

from romanxyz.grism import extract1d, extract2d, trace
from romanxyz.grism.config import build_grism_config

NPIX = 400
X0, Y0 = 200.37, 220.0
SENS = 1.4e16


class TiltedTrace(trace.TraceModel):
    """dx = 0.3 + 0.031 dy (sweeps the sub-pixel phase), lambda = 1.5 um + 10.8 A/px * dy."""

    name = "tilted"

    def curve(self, sca, x0, y0):
        dy = np.arange(-150.0, 150.0, 0.25)
        return trace.TraceCurve(dx=0.3 + 0.031 * dy, dy=dy, wave=1.5 + 0.00108 * dy)


def _frame(rng, model=None, sigma=1.0, x0=X0, y0=Y0):
    img = rng.normal(0.0, sigma, (NPIX, NPIX))
    if model is not None:
        img = img + model
    wht = np.full_like(img, sigma ** -2)
    tm = TiltedTrace(wave_range=(1.36, 1.64))
    dxs, dys, wavs = tm.trace(1, x0, y0)
    hd = extract2d.extract_2d_spec(img, (1.36, 1.64), x0, y0, dxs, dys, wavs, wht, np.zeros(img.shape, np.int32),
                                   aper=6, npix=NPIX)
    extract2d.apply_sensitivity(hd, np.full(len(hd["WAVE"].data), SENS))
    return hd


def _gaussian_source(sigma_x=2.0, flam=5.0e-17, x0=X0, y0=Y0):
    """Noise-free count-rate image of a flat-f_lambda source with Gaussian cross-dispersion profile."""

    tm = TiltedTrace(wave_range=(1.3, 1.7))
    dxs, dys, _ = tm.trace(1, x0, y0)
    img = np.zeros((NPIX, NPIX))
    cols = np.arange(NPIX)
    rate = flam * SENS * 10.8
    for dx, dy in zip(dxs, dys):
        prof = np.exp(-0.5 * ((cols - (x0 + dx)) / sigma_x) ** 2)
        img[int(round(y0 + dy))] += rate * prof / prof.sum()
    return img


@pytest.fixture(scope="module")
def frames_mc():
    rng = np.random.default_rng(42)
    return [_frame(rng) for _ in range(400)]


def test_frame_variance_and_covariance_match_monte_carlo(frames_mc):
    spec = np.array([h["SPEC2D"].data for h in frames_mc])
    var_pred = 1.0 / frames_mc[0]["WHT2D"].data
    cov_pred = frames_mc[0]["COVX2D"].data[:-1]
    var_emp = spec.var(axis=0)
    cov_emp = np.mean((spec[:, :-1] - spec[:, :-1].mean(0)) * (spec[:, 1:] - spec[:, 1:].mean(0)), axis=0)
    assert np.median(var_emp / var_pred) == pytest.approx(1.0, abs=0.03)
    # covariance varies with sub-pixel phase; compare aggregated over pixels
    assert cov_emp.sum() / cov_pred.sum() == pytest.approx(1.0, abs=0.05)
    frac = frames_mc[0]["WAVE"].data["frac"]
    assert frac.min() < 0.1 and frac.max() > 0.9  # the tilt sweeps the whole sub-pixel range


def test_coadd_variance_and_wavelength_covariance(frames_mc):
    cfg = build_grism_config({"extraction": {"wavelength_min_um": 1.38, "wavelength_max_um": 1.62}})
    combos = []
    for k in range(0, 400, 2):
        frames = {"fits": frames_mc[k:k + 2], "paths": ["a.fits", "b.fits"], "scas": [1, 1]}
        combos.append(extract2d._combine_2d_source("1", {"RA": 0.0, "DEC": 0.0}, frames, cfg))
    spec = np.array([c["SPEC2D"].data for c in combos])
    var_pred = 1.0 / combos[0]["WHT2D"].data
    inner = np.s_[:, 5:-5]
    assert np.median(spec.var(axis=0)[inner] / var_pred[inner]) == pytest.approx(1.0, abs=0.05)
    covl_pred = combos[0]["COVL2D"].data[:, 5:-6]
    covl_emp = np.mean((spec[:, :, 5:-6] - spec[:, :, 5:-6].mean(0)) * (spec[:, :, 6:-5] - spec[:, :, 6:-5].mean(0)), axis=0)
    assert covl_emp.sum() / covl_pred.sum() == pytest.approx(1.0, abs=0.1)


def test_1d_errors_match_monte_carlo(tmp_path):
    rng = np.random.default_rng(7)
    model = _gaussian_source()
    cfg = build_grism_config({"extraction": {"wavelength_min_um": 1.38, "wavelength_max_um": 1.62}})
    flux, flux_opt, err, err_opt = [], [], None, None
    for k in range(150):
        frames = {"fits": [_frame(rng, model)], "paths": ["a.fits"], "scas": [1]}
        comb = extract2d._combine_2d_source("1", {"RA": 0.0, "DEC": 0.0}, frames, cfg)
        p2 = tmp_path / f"spec_2d_t_GRISM_ID{k}_comb.fits"
        comb.writeto(p2)
        t = extract1d.read_1d_spectrum(extract1d.extract_1d_spectrum(p2, recenter=False, min_valid_pixels=50))
        flux.append(np.asarray(t["flux"]))
        flux_opt.append(np.asarray(t["flux_opt"]))
        err, err_opt = np.asarray(t["fluxerr"]), np.asarray(t["fluxerr_opt"])
    flux, flux_opt = np.array(flux), np.array(flux_opt)
    sl = slice(10, -10)
    assert np.nanmedian(np.nanstd(flux, 0)[sl] / err[sl]) == pytest.approx(1.0, abs=0.08)
    assert np.nanmedian(np.nanstd(flux_opt, 0)[sl] / err_opt[sl]) == pytest.approx(1.0, abs=0.08)
    # optimal extraction recovers the total flux (5e-17 => 5.0) at no worse S/N than the boxcar
    # (theory for a sigma = 2 px Gaussian: +6%; the profile is estimated from the noisy data here)
    snr_box = np.nanmean(flux, 0)[sl] / err[sl]
    snr_opt = np.nanmean(flux_opt, 0)[sl] / err_opt[sl]
    assert np.nanmedian(snr_opt / snr_box) > 0.98
    assert np.nanmedian(np.nanmean(flux_opt, 0)[sl]) == pytest.approx(5.0, rel=0.03)


def test_boxcar_misses_wings_optimal_does_not(tmp_path):
    rng = np.random.default_rng(3)
    model = _gaussian_source(sigma_x=2.2)
    cfg = build_grism_config({"extraction": {"wavelength_min_um": 1.38, "wavelength_max_um": 1.62}})
    frames = {"fits": [_frame(rng, model, sigma=0.05)], "paths": ["a.fits"], "scas": [1]}
    comb = extract2d._combine_2d_source("1", {"RA": 0.0, "DEC": 0.0}, frames, cfg)
    comb.writeto(tmp_path / "spec_2d_t_GRISM_ID1_comb.fits")
    t = extract1d.read_1d_spectrum(extract1d.extract_1d_spectrum(tmp_path / "spec_2d_t_GRISM_ID1_comb.fits", min_valid_pixels=50))
    box = np.nanmedian(t["flux"])
    opt = np.nanmedian(t["flux_opt"])
    expected_box = 5.0 * 0.74  # +-2.5 px of a sigma=2.2 px Gaussian holds ~74% of the flux
    assert box == pytest.approx(expected_box, rel=0.06)
    assert opt == pytest.approx(5.0, rel=0.02)


def test_wavelength_error_columns():
    rng = np.random.default_rng(0)
    hd = _frame(rng)
    extract2d._add_wavelength_errors(hd, sigma_trace_pix=0.5, sigma_pos_pix=0.2)
    w = hd["WAVE"].data
    dldy = np.abs(np.gradient(w["wavelength"]))
    assert np.allclose(w["wave_err_sys"], 0.5 * dldy)
    assert np.allclose(w["wave_err_pos"], 0.2 * dldy)
    assert hd["WAVE"].header["SIGDYSYS"] == 0.5


def test_position_sigma():
    s = extract2d.position_sigma_pix({"flux_radius": 1.1774, "snr": 10.0})
    assert s == pytest.approx(np.sqrt(2) / 10.0, rel=1e-6)
    assert extract2d.position_sigma_pix({"flux_radius": 1.1774, "snr": 10.0}, floor_pix=0.3) == pytest.approx(np.hypot(0.1414, 0.3), rel=1e-3)


def test_own_contamination_model_cancels():
    """A lone source's frame-level contamination model is removed exactly from its own CONTAM2D."""

    from romanxyz.grism import contamination

    row = {"kron_flux": 50.0, "a": 0.6, "b": 0.6, "theta": 0.0}
    mag = -2.5 * np.log10(row["kron_flux"]) + 26.435
    tm = TiltedTrace(wave_range=(1.36, 1.64))
    sens = lambda sca, w: np.full(np.shape(w), SENS)  # noqa: E731
    model = np.zeros((NPIX, NPIX))
    contamination.deposit(model, *contamination.source_trace_counts(tm, sens, 1, X0, Y0, mag),
                          sigma=float(contamination.cross_sigma(0.6, 0.6, 0.0)))
    dxs, dys, wavs = tm.trace(1, X0, Y0)
    hd = extract2d.extract_2d_spec(np.zeros_like(model), (1.36, 1.64), X0, Y0, dxs, dys, wavs, np.ones_like(model),
                                   np.zeros(model.shape, np.int32), aper=6, npix=NPIX, img_contam=model)
    wl = hd["WAVE"].data["wavelength"]
    own = extract2d._own_model(row, hd["WAVE"].data, hd["CONTAM2D"].data.shape[0], np.full(len(wl), SENS))
    resid = hd["CONTAM2D"].data - own.T
    assert np.abs(resid[:, 2:-2]).max() < 1e-4 * hd["CONTAM2D"].data.max()


def test_continuum_filter_follows_sensitivity_edge():
    """A flat-f_lambda source seen through a sharp sensitivity cut-on leaves no residual 'line' in LINE2D."""

    tm = TiltedTrace(wave_range=(1.36, 1.64))
    dxs, dys, wavs = tm.trace(1, X0, Y0)
    sens_of = lambda w: SENS * 0.5 * (1 + np.tanh((w - 1.42) / 0.006)) * (1.3 - (w - 1.5))  # noqa: E731
    img = np.zeros((NPIX, NPIX))
    cols = np.arange(NPIX)
    for dx, dy, w in zip(dxs, dys, wavs):
        prof = np.exp(-0.5 * ((cols - (X0 + dx)) / 1.5) ** 2)
        img[int(round(Y0 + dy))] += 5.0e-17 * sens_of(w) * 10.8 * prof / prof.sum()
    hd = extract2d.extract_2d_spec(img, (1.36, 1.64), X0, Y0, dxs, dys, wavs, np.ones_like(img), np.zeros(img.shape, np.int32),
                                   aper=6, npix=NPIX, filter_continuum=False)
    extract2d.apply_sensitivity(hd, sens_of(hd["WAVE"].data["wavelength"]), continuum={})
    # summed over the aperture (single rows oscillate with the sub-pixel phase of the tilted trace)
    spec, line = np.nansum(hd["SPEC2D"].data, axis=0), np.nansum(hd["LINE2D"].data, axis=0)
    ok = np.isfinite(hd["SPEC2D"].data).all(axis=0)
    assert np.median(spec[ok]) == pytest.approx(5.0, rel=0.02)
    assert np.max(np.abs(line[ok])) < 0.01 * np.median(spec[ok])


def test_optimal_robust_to_oversubtracted_contamination(tmp_path):
    """A contamination model that predicts a neighbour where there is none does not bias the optimal flux."""

    rng = np.random.default_rng(5)
    cfg = build_grism_config({"extraction": {"wavelength_min_um": 1.38, "wavelength_max_um": 1.62}})
    hd = _frame(rng, _gaussian_source(sigma_x=1.2), sigma=0.05)
    fake = np.zeros_like(hd["SPEC2D"].data)
    fake[11] = 0.5 * np.nanmedian(hd["SPEC2D"].data[6])  # a 'neighbour' 5 rows off the trace centre
    hd["CONTAM2D"].data = fake.astype(np.float32)
    comb = extract2d._combine_2d_source("1", {"RA": 0.0, "DEC": 0.0}, {"fits": [hd], "paths": ["a.fits"], "scas": [1]}, cfg)
    comb.writeto(tmp_path / "spec_2d_t_GRISM_ID1_comb.fits")
    t = extract1d.read_1d_spectrum(extract1d.extract_1d_spectrum(tmp_path / "spec_2d_t_GRISM_ID1_comb.fits", min_valid_pixels=50))
    assert np.nanmedian(t["flux_opt"]) == pytest.approx(5.0, rel=0.03)


def test_contamination_model_includes_extra_orders():
    """An extra (order-0-like) trace is deposited at its own offset, in addition to order 1."""

    from astropy.wcs import WCS
    from astropy.table import Table

    from romanxyz.grism import contamination

    class Knot(trace.TraceModel):
        def curve(self, sca, x0, y0):
            dy = np.arange(-120.0, -100.0, 0.25)
            return trace.TraceCurve(dx=np.full(dy.size, 40.0), dy=dy, wave=1.0 + 0.05 * (dy + 120.0))

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crpix, w.wcs.crval, w.wcs.cdelt = [200.5, 200.5], [10.0, 0.0], [-0.11 / 3600, 0.11 / 3600]
    ra, dec = w.pixel_to_world_values(150.0, 250.0)
    cat = Table({"RA": [ra], "DEC": [dec], "kron_flux": [100.0], "a": [0.6], "b": [0.6], "theta": [0.0]})
    sens = lambda sca, wl: np.full(np.shape(wl), SENS)  # noqa: E731
    order1 = TiltedTrace(wave_range=(1.36, 1.64))
    knot = Knot(wave_range=(0.9, 2.0))
    only1 = contamination.build_contamination_model(w.to_header(), 1, cat, order1, sens, shape=(NPIX, NPIX))
    both = contamination.build_contamination_model(w.to_header(), 1, cat, order1, sens, shape=(NPIX, NPIX), extra_orders=[(knot, sens)])
    extra = both - only1
    rows, cols = np.nonzero(extra > 0)
    assert 130 <= rows.min() and rows.max() <= 150 and np.all(np.abs(cols - 190) <= 4)
    assert extra.sum() > 0 and np.allclose(both[extra == 0], only1[extra == 0])


def test_per_roll_coadds():
    """Frames are coadded per roll angle as well as together; each roll coadd uses only its own frames."""

    rng = np.random.default_rng(11)
    cfg = build_grism_config({"extraction": {"wavelength_min_um": 1.38, "wavelength_max_um": 1.62}})
    fl = [_frame(rng) for _ in range(3)]
    meta = [{"roll": 0.1}, {"roll": 359.8}, {"roll": 170.0}]
    frames = {"fits": fl, "paths": ["a", "b", "c"], "scas": [1, 1, 1], "meta": meta}
    # a compact source (r50 below extended_min_flux_radius): coadd + light per-exposure planes; at two roll angles
    # only the per-roll planes the per-line roll rule reads (rollcheck.ROLL_PLANES)
    small = extract2d._combine_2d_source("1", {"RA": 0.0, "DEC": 0.0, "flux_radius": 1.2}, frames, cfg)
    names = {h.name for h in small}
    assert small[0].header["EXTENDED"] is False and "SPEC2D-0" not in names
    assert {n for n in names if "-ROLL" in n} == {f"{p}-ROLL{r}" for p in ("SPEC2D", "WHT2D", "LINE2D", "CONTAM2D") for r in (0, 1)}
    one_roll = {**frames, "meta": [{"roll": 0.1}, {"roll": 359.8}, {"roll": 0.5}]}
    assert not any("-ROLL" in h.name for h in extract2d._combine_2d_source("1", {"RA": 0.0, "DEC": 0.0, "flux_radius": 1.2},
                                                                           one_roll, cfg))
    assert {"LINE2D-0", "WHT2D-0", "DQ2D-0", "WAVE-0"} <= names and "CONTAM2D-0" not in names
    assert extract2d.frame_header(small, 0)["DATAPATH"] == "a" and extract2d.frame_indices(small) == [0, 1, 2]
    comb = extract2d._combine_2d_source("1", {"RA": 0.0, "DEC": 0.0, "flux_radius": 3.0}, frames, cfg)
    assert comb[0].header["EXTENDED"] is True and extract2d.frame_header(comb, 2) is comb["WAVE-2"].header
    assert comb["SPEC2D-2"].header["DATAPATH"] == comb["WAVE-2"].header["DATAPATH"] == "c"
    assert comb[0].header["N_ROLL"] == 2
    assert comb["SPEC2D-ROLL0"].header["FRAMES"] == "0,1" and comb["SPEC2D-ROLL1"].header["FRAMES"] == "2"
    w_all, w0, w1 = (np.median(comb[e].data[:, 10:-10]) for e in ("WHT2D", "WHT2D-ROLL0", "WHT2D-ROLL1"))
    assert w0 == pytest.approx(2 * w1, rel=0.05) and w_all == pytest.approx(w0 + w1, rel=0.05)
    assert list(comb["STATS"].data["roll_index"]) == [0, 0, 1]
    assert extract2d.roll_groups([0.0, np.nan, 5.0, 0.3, np.nan]) == [[0, 3], [1, 4], [2]]


def test_sky_orientation_of_rotated_wcs():
    """PA of the dispersion direction equals the roll of a rotated WCS; the Jacobian matches the CD matrix."""

    from astropy.wcs import WCS

    for roll in (0.0, 30.0, 170.0):
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval, w.wcs.crpix = [10.0, 0.0], [2044.5, 2044.5]
        t = np.deg2rad(roll)
        w.wcs.cd = (0.11 / 3600) * np.array([[-np.cos(t), np.sin(t)], [np.sin(t), np.cos(t)]])
        o = extract2d.sky_orientation(w.to_header(), 2000.0, 2100.0)
        assert o["pa_disp"] == pytest.approx(roll % 360.0, abs=1e-3)
        assert np.allclose(o["jacobian"], np.ravel(w.wcs.cd * 3600), atol=2e-5)


def test_contamination_error_map():
    """The model error adds the sources' terms in quadrature: sqrt(sum (eps_i m_i)^2), eps^2 = (dF/F)^2 + sed^2."""

    from astropy.table import Table
    from astropy.wcs import WCS

    from romanxyz.grism import contamination

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crpix, w.wcs.crval, w.wcs.cdelt = [200.5, 200.5], [10.0, 0.0], [-0.11 / 3600, 0.11 / 3600]
    ra, dec = w.pixel_to_world_values([200.0, 201.0], [220.0, 240.0])  # two neighbours whose traces overlap
    cat = Table({"RA": ra, "DEC": dec, "kron_flux": [50.0, 20.0], "kron_fluxerr": [5.0, 4.0],
                 "a": [0.6, 0.6], "b": [0.6, 0.6], "theta": [0.0, 0.0]})
    tm = TiltedTrace(wave_range=(1.36, 1.64))
    sens = lambda sca, wl: np.full(np.shape(wl), SENS)  # noqa: E731
    kw = dict(shape=(NPIX, NPIX), sed_uncertainty=0.2)
    total, err = contamination.build_contamination_model(w.to_header(), 1, cat, tm, sens, with_error=True, **kw)
    m1 = contamination.build_contamination_model(w.to_header(), 1, cat[:1], tm, sens, **kw)
    m2 = contamination.build_contamination_model(w.to_header(), 1, cat[1:], tm, sens, **kw)
    assert np.allclose(total, m1 + m2, rtol=1e-5, atol=1e-6)
    expected = np.sqrt((0.1**2 + 0.2**2) * m1.astype(float) ** 2 + (0.2**2 + 0.2**2) * m2.astype(float) ** 2)
    assert np.allclose(err, expected, rtol=1e-4, atol=1e-6)
    assert np.sum((m1 > 0) & (m2 > 0)) > 50  # the test does exercise overlapping pixels


def _old_layout(comb):
    """A copy of a 2-D product in the v0.1 layout: per-exposure planes interleaved after the per-roll coadds, the
    exposure metadata on SPEC2D-k only, no NFRAMEHD / HDUORDER."""

    from astropy.io import fits

    names = [h.name for h in comb]
    per = [n for n in names if n.split("-")[-1].isdigit() and "ROLL" not in n]
    rest = [n for n in names if n not in per]
    order = rest + sorted(per, key=lambda n: (int(n.split("-")[-1]), extract2d.FRAME_EXTENSIONS.index(n.split("-")[0])
                                             if n.split("-")[0] in extract2d.FRAME_EXTENSIONS else 5.5))
    out = fits.HDUList([comb[n].copy() for n in order])
    for key in ("NFRAMEHD", "HDUORDER"):
        del out[0].header[key]
    for h in out:
        if h.name.startswith("WAVE-"):
            for key in ("X0", "Y0", "SCA", "DATAPATH", "ROLL", "PA_DISP", "JAC11", "JAC12", "JAC21", "JAC22"):
                h.header.remove(key, ignore_missing=True)
    return out


def test_rolls_by_dispersion_direction_and_meta_first_layout(tmp_path):
    """One roll seen through different SCAs (per-SCA roll offsets, same PA_DISP) is one roll; WAVE-k (with the
    exposure metadata) and DQ2D-k precede the per-exposure planes, so lazy readers stop before those; v0.1-layout
    products read the same."""


    from astropy.io import fits
    from scipy.spatial import cKDTree

    from romanxyz.grism.line_search import order0_hits, scattered_light_flags
    from romanxyz.products.emitters import exposure_line_flux

    rng = np.random.default_rng(12)
    cfg = build_grism_config({"extraction": {"wavelength_min_um": 1.38, "wavelength_max_um": 1.62}})
    meta = [{"roll": 10.0, "pa_disp": 30.2}, {"roll": 11.4, "pa_disp": 31.6}, {"roll": 9.3, "pa_disp": 30.9},
            {"roll": 3.0, "pa_disp": 23.5}]
    frames = {"fits": [_frame(rng) for _ in meta], "paths": ["a", "b", "c", "d"], "scas": [1, 2, 3, 1], "meta": meta}
    comb = extract2d._combine_2d_source("1", {"RA": 0.0, "DEC": 0.0, "flux_radius": 3.0}, frames, cfg)
    assert len(extract2d.roll_groups([m["roll"] for m in meta], 0.5)) == 4          # the v0.1 grouping: 4 fake rolls
    assert comb[0].header["N_ROLL"] == 2 and list(comb["STATS"].data["roll_index"]) == [0, 0, 0, 1]
    assert comb["SPEC2D-ROLL0"].header["FRAMES"] == "0,1,2" and comb["SPEC2D-ROLL1"].header["FRAMES"] == "3"
    names = [h.name for h in comb]
    planes = [i for i, n in enumerate(names) if n.split("-")[-1].isdigit() and not n.startswith(("WAVE-", "DQ2D-"))]
    last_small = max(names.index(f"{p}-{k}") for p in ("WAVE", "DQ2D") for k in range(4))
    assert last_small < min(planes) and last_small < names.index("SPEC2D-ROLL0") and names.index("STATS") < names.index("WAVE-0")
    new, old = tmp_path / "new.fits", tmp_path / "old.fits"
    comb.writeto(new)
    _old_layout(comb).writeto(old)
    with fits.open(new, memmap=True, lazy_load_hdus=True) as h:
        assert extract2d.frame_count(h) == 4 and extract2d.frame_indices(h) == [0, 1, 2, 3]
        assert [extract2d.frame_header(h, k)["DATAPATH"] for k in range(4)] == ["a", "b", "c", "d"]
        assert extract2d.frame_header(h, 1)["PA_DISP"] == pytest.approx(31.6)
        for k in range(4):
            extract2d.frame_hdu(h, "DQ2D", k)
        assert list.__len__(h) == last_small + 1             # nothing beyond the last DQ2D-k was read
    with fits.open(old, memmap=True, lazy_load_hdus=True) as h:
        assert extract2d.frame_count(h) == 4 and extract2d.frame_header(h, 2) is h["SPEC2D-2"].header
    w = np.asarray(comb["WAVE-0"].data["wavelength"], float) * 1e4
    lam = float(w[len(w) // 2])
    j = len(w) // 2
    trees = {"b": (cKDTree([[float(comb["WAVE-1"].data["xs"][j]), float(comb["WAVE-1"].data["ys"][j])]]), np.array([7]))}
    from romanxyz.post import emitters as sel

    res = {}
    for name, path in (("new", new), ("old", old)):
        with fits.open(path, memmap=True, lazy_load_hdus=True) as h:
            ex = exposure_line_flux(h, lam)
        res[name] = (scattered_light_flags(path, [lam, 5000.0]), order0_hits(path, [lam, 5000.0], trees, 1), ex,
                     sel.exposure_snr(path, lam))
    assert res["new"][1] == [True, False] and len(res["new"][2]) == 4 and len(res["new"][3]) == 4
    assert res["new"][0] == res["old"][0] and res["new"][1] == res["old"][1]
    assert np.allclose(res["new"][2], res["old"][2]) and np.allclose(res["new"][3], res["old"][3])


def test_roll_groups_on_the_circle():
    """Single linkage on the circle: order-independent, across 0/360, NaNs together."""

    assert extract2d.roll_groups([359.5, 0.5, 1.4, 7.0]) == [[0, 1, 2], [3]]
    assert extract2d.roll_groups([7.0, 1.4, 359.5, 0.5]) == [[0], [1, 2, 3]]
    assert extract2d.roll_groups([10.0, 13.0, np.nan, 10.5], 2.0) == [[0, 3], [1], [2]]
    assert extract2d.dispersion_angles([{"roll": 1.0, "pa_disp": 5.0}, {"roll": 2.0}]) == [1.0, 2.0]   # no PA_DISP: rolls


def test_frame_cache_is_bounded(monkeypatch):
    """The per-worker frame LRU keeps at most frame_cache_max frames open (closing the evicted ones), while the
    header + WCS of a re-opened frame come from the separate metadata cache."""

    from collections import OrderedDict

    from astropy.io import fits

    closed, opened = [], []

    class F:
        def __init__(self, p):
            self.p = p

        def close(self):
            closed.append(self.p)

    def fake_open(path, contam):
        opened.append(path)
        return {"header": fits.Header(), "image": None}, [F(path)]

    monkeypatch.setattr(extract2d, "_open_frame_planes", fake_open)
    monkeypatch.setattr(extract2d, "_STATE", {"frame_cache": OrderedDict(), "frame_meta": OrderedDict(), "frame_cache_max": 3})
    for p in ["a", "b", "c", "c", "d", "e", "a"]:
        extract2d._load_frame(p)
    assert list(extract2d._STATE["frame_cache"]) == ["d", "e", "a"] and closed == ["a", "b", "c"]
    assert opened == ["a", "b", "c", "d", "e", "a"] and set(extract2d._STATE["frame_meta"]) == {"a", "b", "c", "d", "e"}
    assert "_wcs" in extract2d._STATE["frame_cache"]["a"][0]


def test_plane_cache_keeps_contamination_spectra(tmp_path):
    """The plane cache stores the contamination-spectra table as arrays; read back memory-mapped, they give the same
    entries as the ECSV."""

    from astropy.io import fits
    from astropy.table import Table

    prep = tmp_path / "x_prep.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.ones((8, 8), np.float32), name="SCI"),
                  fits.ImageHDU(np.ones((8, 8), np.float32), name="ERR"),
                  fits.ImageHDU(np.zeros((8, 8), np.uint32), name="DQ")]).writeto(prep)
    Table({"ID": [5, 2, 9], "morph": [True, False, True], "refined": [True, False, False], "eps2": [0.1, 0.2, 0.3],
           "c0": [1.0, 0.0, 0.0], "c1": [0.5, 0.0, 0.0]}).write(tmp_path / "x_contam_spectra.ecsv", format="ascii.ecsv")
    assert extract2d._build_plane_cache({"path": str(prep), "cache_dir": str(tmp_path / "cache"), "line": False}) == "built"
    a = extract2d._ContamSpectra(tmp_path / "x_contam_spectra.ecsv")
    b = extract2d._ContamSpectra.from_cache(tmp_path / "cache" / "x_prep")
    for sid in (5, 2, 9, 4):
        ra, rb = a.get(sid), b.get(sid)
        assert (ra is None and rb is None) or (ra[0] == rb[0] and ra[2] == rb[2] and np.array_equal(ra[1], rb[1])
                                               if ra[1] is not None else rb[1] is None)
    assert b.get(5)[1].tolist() == [1.0, 0.5] and isinstance(b.ids, np.memmap)

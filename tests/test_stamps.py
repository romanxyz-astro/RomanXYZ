"""Kinematic stamps: geometry, planes and the standalone reader, on a synthetic rotated frame."""

import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from romanxyz.grism import contamination, trace
from romanxyz.grism import stamps as stampmod

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "romanxyz"))
from stamp_reader import read_stamps  # noqa: E402

NPIX, SENS, ROLL = 600, 1.4e16, 30.0
X0, Y0 = 300.3, 320.6
Z = 1.5 / 0.656461 - 1.0          # Halpha at 1.5 um, mid-trace
ROW = {"ID": 7, "RA": 0.0, "DEC": 0.0, "kron_flux": 2000.0, "kron_fluxerr": 100.0, "a": 0.7, "b": 0.7, "theta": 0.0}


class TiltedTrace(trace.TraceModel):
    """dx = 0.3 + 0.031 dy, lambda = 1.5 um + 10.8 A/px * dy (the same for every source position)."""

    name = "tilted"

    def curve(self, sca, x0, y0):
        dy = np.arange(-250.0, 250.0, 0.25)
        return trace.TraceCurve(dx=0.3 + 0.031 * dy, dy=dy, wave=1.5 + 0.00108 * dy)


def _sens(sca, wave):
    return np.full(np.shape(wave), SENS)


def _wcs():
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix = [10.0, 0.0], [NPIX / 2 + 0.5, NPIX / 2 + 0.5]
    t = np.deg2rad(ROLL)
    w.wcs.cd = (0.11 / 3600) * np.array([[-np.cos(t), np.sin(t)], [np.sin(t), np.cos(t)]])
    return w


@pytest.fixture(scope="module")
def product(tmp_path_factory):
    """One prepared frame: the target (continuum + a compact line), a neighbour, noise; contamination file; stamp product."""

    tmp = tmp_path_factory.mktemp("stamps")
    rng = np.random.default_rng(5)
    w = _wcs()
    ra, dec = w.pixel_to_world_values([X0, X0 + 6.0], [Y0, Y0 + 40.0])
    row = {**ROW, "RA": float(ra[0]), "DEC": float(dec[0])}
    cat = Table(rows=[row, {**ROW, "ID": 8, "RA": float(ra[1]), "DEC": float(dec[1]), "kron_flux": 3000.0}])
    tm = TiltedTrace(wave_range=(1.3, 1.7))
    total, err = contamination.build_contamination_model(w.to_header(), 1, cat, tm, _sens, shape=(NPIX, NPIX), with_error=True,
                                                         sed_uncertainty=0.2)
    neighbour, n_err = contamination.build_contamination_model(w.to_header(), 1, cat[1:], tm, _sens, shape=(NPIX, NPIX),
                                                               with_error=True, sed_uncertainty=0.2)
    # the scene: both sources' flat-f_nu traces (exactly the model) + a compact line of the target at 1.5 um
    yl, xl = int(round(Y0)), X0 + 0.3
    line = np.zeros((NPIX, NPIX))
    yy, xx = np.mgrid[:NPIX, :NPIX]
    line += 30.0 * np.exp(-0.5 * (((xx - xl) / 1.2) ** 2 + ((yy - yl) / 1.2) ** 2))
    sigma = 0.1
    sci = total + line + rng.normal(0.0, sigma, (NPIX, NPIX))
    header = w.to_header()
    hdus = [fits.PrimaryHDU(), fits.ImageHDU(sci.astype(np.float32), header=header, name="SCI"),
            fits.ImageHDU(np.full((NPIX, NPIX), sigma, np.float32), header=header, name="ERR"),
            fits.ImageHDU(np.zeros((NPIX, NPIX), np.uint32), name="DQ")]
    prep = tmp / "frame_prep.fits"
    fits.HDUList(hdus).writeto(prep)
    fits.HDUList([fits.PrimaryHDU(total), fits.ImageHDU(err, name="ERR")]).writeto(tmp / "frame_contam.fits")
    stampmod._CACHE[("models", "test")] = (tm, _sens)
    orig = stampmod._models
    stampmod._models = lambda t, s: stampmod._CACHE[("models", "test")]
    try:
        frames = [{"grism_file": str(prep), "x0": X0, "y0": Y0, "sca": 1, "roll": ROLL}]
        cfg = {"lines": ["Halpha", "[OIII]5008"], "psf": False, "trace_cfg": {}, "sens_cfg": {}, "sed_uncertainty": 0.2}
        res = stampmod.make_stamps("7", Z, row, frames, cfg)
    finally:
        stampmod._models = orig
    path = stampmod.write_stamp_product(tmp / "stamps_test_ID7.fits", "7", Z, row, res["stamps"], cfg)
    return {"path": path, "sci": sci, "neighbour": neighbour, "n_err": n_err, "line": line, "own": total - neighbour, "wcs": w,
            "stamps": res["stamps"]}


def test_stamp_is_detector_cutout_centred_on_line(product):
    p = read_stamps(product["path"])
    assert p.lines == ["Halpha"]                       # [OIII] at z=1.285 falls off the 1.3-1.7 um trace
    st = p.stamps[0]
    m = st.meta
    assert m["xline"] == pytest.approx(X0 + 0.3) and m["yline"] == pytest.approx(Y0)
    assert m["x_orig"] == round(m["xline"]) - 25 and m["y_orig"] == round(m["yline"]) - 25
    det = product["sci"][m["y_orig"]:m["y_orig"] + 51, m["x_orig"]:m["x_orig"] + 51]
    assert np.array_equal(st.sci, det.astype(np.float32))
    assert m["dydlam"] == pytest.approx(1 / 10.8, rel=1e-6) and m["dxdlam"] == pytest.approx(0.031 / 10.8, rel=1e-6)
    tr = st.trace
    assert np.allclose(tr["wavelength"], 1.5 + 0.00108 * (tr["y"] - Y0))


def test_sky_to_pixel_mapping_is_inverse_wcs(product):
    """M (T = 1 here) maps a sky offset to the pixel offset the WCS gives, with the right handedness at a 30 deg roll."""

    st = read_stamps(product["path"]).stamps[0]
    w = product["wcs"]
    ra0, dec0 = w.pixel_to_world_values(X0, Y0)
    for xi, eta in ((0.5, 0.0), (0.0, 0.5), (-0.3, 0.4)):
        ra = ra0 + xi / 3600 / np.cos(np.deg2rad(dec0))
        dec = dec0 + eta / 3600
        x, y = w.world_to_pixel_values(ra, dec)
        px, py = st.predict_pixel(xi, eta)
        assert px[0] + st.meta["x_orig"] == pytest.approx(float(x) + 0.3, abs=2e-3)   # + trace dx at the line
        assert py[0] + st.meta["y_orig"] == pytest.approx(float(y), abs=2e-3)
    assert st.meta["pa_disp"] == pytest.approx(ROLL, abs=1e-3)


def test_contamination_planes_hold_neighbours_only(product):
    st = read_stamps(product["path"]).stamps[0]
    m = st.meta
    sl = np.s_[m["y_orig"]:m["y_orig"] + 51, m["x_orig"]:m["x_orig"] + 51]
    nb, ne = product["neighbour"][sl], product["n_err"][sl]
    assert nb.max() > 0.05                                         # the neighbour crosses the stamp
    assert np.allclose(st.contam, nb, atol=1e-4 * product["own"][sl].max())
    assert np.allclose(st.contam_err, ne, atol=2e-3 * ne.max())


def test_continuum_and_combinations(product):
    st = read_stamps(product["path"]).stamps[0]
    m = st.meta
    sl = np.s_[m["y_orig"]:m["y_orig"] + 51, m["x_orig"]:m["x_orig"] + 51]
    own = product["own"][sl]
    core = own > 0.3 * own.max()
    assert np.median(st.cont[core] / own[core]) == pytest.approx(1.0, abs=0.05)
    # the neighbour is modelled exactly here, so its systematic error is left out of the pull
    data, var, mask = st.combined(decontaminate=True, subtract_continuum=True, contam_in_variance=False)
    resid = data - product["line"][sl]
    assert abs(np.median(resid[core])) < 0.1 and np.std(resid / np.sqrt(var)) == pytest.approx(1.0, abs=0.1)
    _, var_all, _ = st.combined()
    assert np.allclose(var_all, st.var + st.contam_err ** 2 + np.nan_to_num(st.cont_var))
    d2, v2, _ = st.combined(decontaminate=False, subtract_continuum=False)
    assert np.allclose(d2, st.sci) and np.allclose(v2, st.var)
    di, _, mi = st.combined(indexing="ij")
    assert np.array_equal(di, data.T) and st.image_pars()["shape"] == (51, 51) and mi.all()


def test_reader_sanitises_masked_pixels(product, tmp_path):
    stamps = [dict(s, planes=dict(s["planes"])) for s in product["stamps"]]
    dq = stamps[0]["planes"]["DQ"].copy()
    dq[3, 4] = 1
    stamps[0]["planes"]["DQ"] = dq
    path = stampmod.write_stamp_product(tmp_path / "stamps.fits", "7", Z, ROW, stamps, {"_restricted": True})
    p = read_stamps(path)
    data, var, mask = p.stamps[0].combined()
    assert not mask[3, 4] and data[3, 4] == 0.0 and var[3, 4] == 1.0 and mask.sum() == mask.size - 1
    assert p.header["RESTRICT"] is True and p.header["N_STAMP"] == 1
    assert p.quicklook[0]["sci"].shape == (51, 51) and p.select(roll_index=0)


def test_targets_from_line_search(tmp_path):
    t = Table({"ID": [1, 1, 2, 3], "z": [1.0, 2.0, 0.5, 0.7], "score": [1.0, 3.0, 2.0, 5.0], "clean": [True, True, True, False]})
    t.write(tmp_path / "c.ecsv", format="ascii.ecsv")
    assert stampmod.stamp_targets(None, tmp_path / "c.ecsv") == {1: 2.0, 2: 0.5}
    # top-n tables: the rank-1 candidate, if clean (a clean rank 2 does not replace an unclean rank 1)
    t["rank"] = [1, 2, 1, 1]
    t["clean"] = [True, True, False, True]
    t.write(tmp_path / "r.ecsv", format="ascii.ecsv")
    assert stampmod.stamp_targets(None, tmp_path / "r.ecsv") == {1: 1.0, 3: 0.7}


def test_psf_resampling_is_centred_and_odd():
    yy, xx = np.mgrid[:40, :40]
    psf = np.exp(-0.5 * (((xx - 19.5) / 3.0) ** 2 + ((yy - 19.5) / 2.0) ** 2))     # even grid, centre between samples
    out = stampmod.resample_psf(psf, os_in=4, os_out=5, size_pix=7)
    n = out.shape[0]
    assert n == 35 and out.sum() == pytest.approx(1.0)
    y, x = np.mgrid[:n, :n]
    assert (out * x).sum() == pytest.approx((n - 1) / 2, abs=1e-3) and (out * y).sum() == pytest.approx((n - 1) / 2, abs=1e-3)
    sx = np.sqrt((out * (x - (n - 1) / 2) ** 2).sum()) / 5 * 4
    assert sx == pytest.approx(3.0, rel=0.01)                                         # width preserved in native px

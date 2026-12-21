"""In-flight sensitivity sets by exposure epoch, the (1 + p(x, y)) position term, and the exposure MJD in prepared frames."""

from __future__ import annotations

import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from romanxyz.grism import sensitivity as S


def _set(path, value):
    path.mkdir(parents=True)
    cols = [fits.Column(name="WAVELENGTH", format="D", array=np.array([9000.0, 20000.0])),
            fits.Column(name="SENSITIVITY", format="D", array=np.array([value, value]))]
    fits.BinTableHDU.from_columns(cols).writeto(path / "SCA1_o1.fits")
    (path / "sensitivity_map.yaml").write_text("SCA1:\n  '1': SCA1_o1.fits\n")
    return str(path)


def test_epoch_sets_by_mjd_header_and_table(tmp_path):
    nov, dec = _set(tmp_path / "nov08", 1.0), _set(tmp_path / "dec01", 2.0)
    cfg = {"directory": nov, "epochs": [{"directory": nov, "mjd_min": None, "mjd_max": 61364.0},
                                        {"directory": dec, "mjd_min": 61364.0, "mjd_max": None}]}
    s = S.Sensitivity(cfg)
    assert s.directory_for_mjd(61343.4) == nov and s.directory_for_mjd(61364.0) == dec and s.directory_for_mjd(np.nan) == nov
    assert s.for_mjd(61370)(1, [1.5])[0] == pytest.approx(2.0) and s.for_mjd(61340)(1, [1.5])[0] == pytest.approx(1.0)
    assert s.for_mjd(61370) is s.for_mjd(61380)                      # one instance per set
    # prepared frame with RG_MJD
    f = tmp_path / "r0104201001001001001_0001_wfi01_grism_cal_prep.fits"
    h = fits.PrimaryHDU()
    h.header["RG_MJD"] = 61375.2
    h.writeto(f)
    assert s.for_frame(str(f))(1, [1.5])[0] == pytest.approx(2.0)
    assert s.for_frame("x.fits", header={"RG_MJD": 61340.0})(1, [1.5])[0] == pytest.approx(1.0)
    # older prepared frames: the visit-dates table, keyed by the exposure id
    tab = tmp_path / "dates.json"
    tab.write_text(json.dumps({"01042": [[61374.9, "2026-11-30T21:00", "r0104201002001001001"]]}))
    s2 = S.Sensitivity({**cfg, "mjd_table": str(tab)})
    assert s2.for_frame("/x/r0104201002001001001_0003_wfi01_grism_cal_prep.fits")(1, [1.5])[0] == pytest.approx(2.0)
    S.EPOCH_FALLBACKS.clear()
    assert s2.for_frame("/x/r0999901002001001001_0003_wfi01_grism_cal_prep.fits")(1, [1.5])[0] == pytest.approx(1.0)
    assert "r0999901002001001001" in S.EPOCH_FALLBACKS                    # no MJD: default set, counted
    et = tmp_path / "dates.ecsv"
    Table({"exposure": ["r0104201002001001001_0001"], "mjd": [61300.0]}).write(et, format="ascii.ecsv")
    assert S.frame_mjd("r0104201002001001001_0001_wfi01.fits", None, str(et)) == pytest.approx(61300.0)
    # no epochs: unchanged behaviour
    s0 = S.Sensitivity({"directory": nov})
    assert s0.for_frame(str(f)) is s0 and S.bind_frame(lambda sca, w: w, "a") is not None


def test_position_term(tmp_path):
    d = _set(tmp_path / "set", 1.0)
    pt = tmp_path / "pos.ecsv"
    Table({"sca": [1], "gx": [0.02], "gy": [-0.01]}).write(pt, format="ascii.ecsv")
    s = S.Sensitivity({"directory": d, "position_term": str(pt)})
    assert s(1, [1.5])[0] == pytest.approx(1.0)                                 # no position given: no term
    assert s(1, [1.5], x=2044.0, y=[2044.0])[0] == pytest.approx(1.0)           # centre
    assert s(1, [1.5, 1.6], x=4088.0, y=[0.0, 4088.0]) == pytest.approx([np.exp(0.02 + 0.01), np.exp(0.02 - 0.01)])
    assert S.Sensitivity({"directory": d, "position_term": str(pt)}).position_factor(5, 0, 0) == 1.0   # SCA not in table
    # the contamination model and the extraction pass the trace rows: the term follows the trace
    from romanxyz.grism.contamination import _sens

    assert _sens(s, 1, np.array([1.5]), 4088.0, np.array([2044.0]))[0] == pytest.approx(np.exp(0.02))
    assert _sens(lambda sca, w: np.ones_like(w), 1, np.array([1.5]), 0.0, np.array([0.0]))[0] == 1.0


def test_prepared_frames_carry_the_exposure_mjd(tmp_path):
    from astropy.time import Time

    from romanxyz import io

    class E:
        start_time = Time("2026-11-30T21:00:00", scale="utc")

    assert io._start_mjd(E) == pytest.approx(Time("2026-11-30T21:00:00").mjd)
    assert np.isnan(io._start_mjd(object()))
    exp = io.Exposure(sci=np.zeros((4, 4), np.float32), err=np.ones((4, 4), np.float32), dq=np.zeros((4, 4), np.uint32),
                      header=fits.Header(), meta={"kind": "grism", "sca": 1, "mjd": 61374.875}, path=None)
    out = io.write_exposure(exp, tmp_path / "f_prep.fits")
    assert fits.getheader(out, 0)["RG_MJD"] == pytest.approx(61374.875)
    exp.meta["mjd"] = np.nan
    assert "RG_MJD" not in fits.getheader(io.write_exposure(exp, tmp_path / "g_prep.fits"), 0)
    assert io.read_exposure(out, kind="grism").meta["mjd"] == pytest.approx(61374.875)

"""The adopted redshift (post/zbest.py), the line-ID modes table, and the line search's low-z anchors."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from romanxyz.grism import line_search as ls
from romanxyz.post import workflow
from romanxyz.post import zbest as ZB
from romanxyz.post.lines import REST_LINES, instrumental_sigma_A


def _modes(rows):
    """Modes of one source from (z, anchor, ln_data, ln_prior) tuples."""

    z, a, d, p = zip(*rows)
    return {"z": np.array(z, float), "anchor": np.array(a), "ln_data": np.array(d, float), "ln_prior": np.array(p, float),
            "ln_break": np.zeros(len(z)), "n_lines": np.ones(len(z), int)}


def test_line_at_reidentifies_the_line():
    """A bright nearby galaxy: the line at 1.2123 um, read as Halpha at z = 0.847 by the line search, is HeI 10830 at z = 0.119."""

    assert ZB.line_at(12123.0, 0.847) == "Halpha"
    assert ZB.line_at(12123.0, 0.119) == "HeI10833"
    assert ZB.line_at(12123.0, 0.5) == ""


def test_adopt_priors_and_fallbacks():
    zg = np.arange(0.01, 6.0, 0.01)
    low = (zg, np.exp(-0.5 * ((zg - 0.12) / 0.05) ** 2))
    m = _modes([(0.847, "Ha", 100.0, 0.0), (0.119, "SIII9531", 101.5, np.log(0.05))])   # data alone: Halpha
    lsrow = {"z": 0.847, "anchor": "Halpha", "center_A": 12123.0, "contam_frac": 0.0, "clean": True}
    r = ZB.adopt(m, lsrow)
    assert r["z_best"] == pytest.approx(0.847) and r["z_best_src"] == "lineid" and r["z_lineid"] == pytest.approx(0.847)
    r = ZB.adopt(m, lsrow, pz=low, w_pz=1.0)                                                  # photo-z at low z flips it
    assert r["z_best"] == pytest.approx(0.119) and r["anchor_best"] == "SIII9531" and 0.5 < r["p_best"] <= 1
    assert r["z_second"] == pytest.approx(0.847)
    # the magnitude-size prior: bright, large galaxies of the field are at z ~ 0.1, faint compact ones at z ~ 1
    rng = np.random.default_rng(0)
    pz, mag, r50 = {}, {}, {}
    for i in range(400):
        bright = i < 200
        zc = 0.1 if bright else 1.0
        pz[i] = (zg, np.exp(-0.5 * ((zg - zc - rng.normal(0, 0.03)) / 0.05) ** 2))
        mag[i], r50[i] = (18.5, 8.0) if bright else (23.5, 2.0)
    msp = ZB.MagSizePrior.build(pz, mag, r50)
    assert msp.ln_p(18.5, 8.0, 0.1)[0] > msp.ln_p(18.5, 8.0, 0.85)[0] + 2
    assert msp.ln_p(23.5, 2.0, 1.0)[0] > msp.ln_p(23.5, 2.0, 0.1)[0] + 2
    assert ZB.adopt(m, lsrow, ms=(msp, 18.5, 8.0), w_ms=1.0)["z_best"] == pytest.approx(0.119)
    assert ZB.adopt(m, lsrow, ms=(msp, 23.5, 2.0), w_ms=1.0)["z_best"] == pytest.approx(0.847)
    # line_bonus = inf: a line ID that does not explain the line-search line falls back to the line search
    m2 = _modes([(0.719, "Ha", 100.0, 0.0)])
    l2 = {"z": 1.257, "anchor": "Halpha", "center_A": 6564.61 * 2.257, "contam_frac": 0.1, "clean": True}
    assert ZB.adopt(m2, l2)["z_best"] == pytest.approx(0.719)
    r = ZB.adopt(m2, l2, line_bonus=np.inf)
    assert r["z_best"] == pytest.approx(1.257) and r["z_best_src"] == "line_search"
    # require: a strong clean line-search line the best mode leaves unexplained -> the line-search z
    assert ZB.require_line({"snr": 64.0, "contam_frac": 0.1, "contam_edge": False, "line_ontrace": True})
    assert not ZB.require_line({"snr": 64.0, "contam_frac": 0.5}) and not ZB.require_line({"snr": 8.0, "contam_frac": 0.0})
    r = ZB.adopt(m2, {**l2, "require": True})
    assert r["z_best"] == pytest.approx(1.257) and r["z_best_src"] == "ls_required"
    m3 = _modes([(0.719, "Ha", 100.0, 0.0), (1.2575, "Ha", 99.0, 0.0)])                     # the explaining mode wins
    assert ZB.adopt(m3, {**l2, "require": True}, ls_bonus=2.0)["z_best"] == pytest.approx(1.2575)
    # no line-ID modes: the line-search z; nothing at all: NaN
    assert ZB.adopt(None, l2)["z_best_src"] == "line_search" and np.isnan(ZB.adopt(None, None)["z_best"])


def test_required_peaks_rule():
    """Every strong, clean, on-trace line-ID peak must be explained (an extended source: [OIII] at 1.216 um,
    Halpha at 1.598 um; the line ID read the 1.216 um line as Halpha and left Halpha to a nuisance line).  The rule
    picks the best mode that explains them all -- whatever its lines (a low-z [SIII] mode is as eligible) -- and
    keeps p_best as the posterior over all modes."""

    pk = [[12160.0, 42.7, 0.17, False, True], [15984.0, 24.7, 0.01, False, True], [16362.0, 5.8, 0.01, False, None]]
    assert ZB.required_peaks(pk, 10.0) == 0b11 and ZB.required_peaks(pk, 30.0) == 0b01 and ZB.required_peaks(pk, 0) == 0
    import json
    assert ZB.required_peaks(json.dumps(pk), 10.0) == 0b11
    bad = [[12160.0, 42.7, 0.5, False, True], [15984.0, 24.7, 0.01, True, True], [16000.0, 20.0, 0.01, False, False],
           [16100.0, 20.0, 0.01, False, None]]                 # contaminated, contamination edge, off trace, unmeasured
    assert ZB.required_peaks(bad, 10.0) == 0 and ZB.required_peaks("[]", 10.0) == 0
    m = _modes([(0.8528, "Ha", 100.0, 0.0), (2.262, "OII3727", 99.0, np.log(0.2)), (1.428, "OIII5007", 96.0, 0.0),
                (0.2755, "SIII9531", 90.0, np.log(0.05))])
    m["explains"] = np.array([0b001, 0b001, 0b111, 0b011])
    lsrow = {"z": 1.4278, "anchor": "[OIII]5008", "center_A": 12159.0, "contam_frac": 0.17, "clean": True}
    r0 = ZB.adopt(m, lsrow)
    assert r0["z_best"] == pytest.approx(0.8528) and r0["n_req_peaks"] == 0 and r0["req_peaks_ok"]
    r = ZB.adopt(m, lsrow, req_mask=0b11)
    assert r["z_best"] == pytest.approx(1.428) and r["z_best_src"] == "lineid" and r["req_peaks_ok"]
    assert r["n_req_peaks"] == 2 and r["dln_req"] == pytest.approx(4.0)
    assert r["p_best"] < 0.05 and r["z_second"] == pytest.approx(0.8528)      # no confidence added
    assert ZB.adopt(m, lsrow, req_mask=0b11, req_dln=3.0)["z_best"] == pytest.approx(0.8528)   # too unlikely
    m["explains"] = np.array([0b001, 0b001, 0b001, 0b011])                    # a low-z mode explains both: it wins
    assert ZB.adopt(m, lsrow, req_mask=0b11)["z_best"] == pytest.approx(0.2755)
    m["explains"] = np.array([0b001, 0b001, 0b001, 0b001])                    # none does: unchanged, flagged
    r = ZB.adopt(m, lsrow, req_mask=0b11)
    assert r["z_best"] == pytest.approx(0.8528) and not r["req_peaks_ok"]
    del m["explains"]                                                          # old modes table: rule inactive
    assert ZB.adopt(m, lsrow, req_mask=0b11)["z_best"] == pytest.approx(0.8528)


def test_source_width_along_the_dispersion():
    from astropy.io import fits

    y, x = np.mgrid[-10:11, -10:11]
    img = np.exp(-0.5 * ((x / 3.0) ** 2 + (y / 1.2) ** 2))          # 3 px along the dispersion, 1.2 across
    h = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.stack([img, img]), name="ALIGN_F146")])
    assert ls.source_width(h) == pytest.approx(3.0, rel=0.02)
    assert ls.source_profile(h)[1] == pytest.approx(1.2, rel=0.02)
    assert np.isnan(ls.source_width(fits.HDUList([fits.PrimaryHDU()])))


def test_apply_zbest_relabels_and_keeps_the_line_search_z():
    t = Table({"ID": [1, 2, 3], "z": [0.847, 1.2, 1.5], "anchor": ["Halpha", "Halpha", "Halpha"],
               "center_A": [12123.0, 6564.61 * 2.2, 6564.61 * 2.5]})
    zb = {1: {"z_best": 0.119, "z_best_src": "lineid", "z_grade": "A", "p_best": 0.99, "p_cal": 0.9, "anchor_best": "SIII9531",
              "z_lineid": 0.119},
          2: {"z_best": 1.2, "z_best_src": "line_search", "z_grade": "C", "p_best": np.nan, "p_cal": np.nan, "anchor_best": "Halpha",
              "z_lineid": np.nan}}
    zb[1]["artifact_flag"] = 4
    ZB.apply_zbest(t, zb)
    assert list(t["artifact_flag"]) == [4, 0, 0]
    assert list(t["z_ls"]) == [0.847, 1.2, 1.5] and list(t["anchor_ls"]) == ["Halpha"] * 3
    assert t["z"][0] == pytest.approx(0.119) and t["anchor"][0] == "HeI10833" and t["z_best_src"][0] == "lineid"
    assert bool(t["z_conflict"][0]) and not t["z_conflict"][1] and t["z_best_src"][2] == "line_search"
    assert t["z_grade"][0] == "A" and t["z_grade"][1] == "C"
    ZB.apply_zbest(t, {})                                    # already applied: unchanged
    assert t["z"][0] == pytest.approx(0.119)
    t2 = Table({"ID": [1], "z": [0.847], "anchor": ["Halpha"], "center_A": [12123.0]})
    ZB.apply_zbest(t2, None, warn=lambda *_: None)
    assert t2["z"][0] == pytest.approx(0.847) and t2["z_best_src"][0] == "line_search"


def test_isotonic_calibration_is_monotone():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 500)
    y = rng.uniform(0, 1, 500) < 0.5 * p + 0.2
    c = ZB.fit_isotonic(p, y)
    assert np.all(np.diff(c["p_cal"]) >= -1e-12) and c["p_cal"][0] < c["p_cal"][-1]
    assert ZB.calibrate([0.0, 1.0], c)[1] == pytest.approx(c["p_cal"][-1]) and np.isnan(ZB.calibrate([0.5], None)[0])


def _write_lowz_spectrum(path, z=0.119, seed=0):
    from romanxyz.grism.extract1d import COLUMNS

    wave = np.arange(0.95, 1.95, 0.001)
    rng = np.random.default_rng(seed)
    line = rng.normal(0.0, 1.0, wave.size)
    for name, a in (("HeI10830", 40.0), ("SIII9531", 30.0), ("SIII9069", 12.0), ("Pab", 20.0), ("FeII12570", 8.0)):
        obs = REST_LINES[name] * (1 + z)
        line += a * np.exp(-0.5 * ((wave * 1e4 - obs) / instrumental_sigma_A(np.array([obs]))[0]) ** 2)
    t = Table({c: np.zeros(wave.size) for c in COLUMNS})
    t["wavelength_um"], t["line_flux_opt"], t["fluxerr_opt"] = wave, line, np.ones(wave.size)
    t["line_flux"], t["fluxerr"] = line, np.ones(wave.size)
    t.write(path, format="ascii.commented_header", overwrite=True)


def test_post_lineid_modes_and_zbest_step(tmp_path):
    """run-post-group --step lineid writes the modes table; --step zbest adopts z from it, the line-search z where the
    line ID has nothing, and labels the line-search line at z_best."""

    root = tmp_path / "g1"
    (root / "grism" / "extract1d").mkdir(parents=True)
    _write_lowz_spectrum(root / "grism" / "extract1d" / "spec_1d_g1_GRISM_ID7_comb.dat")
    (root / "grism" / "line_search").mkdir(parents=True)
    Table({"ID": [7, 8], "rank": [1, 1], "z": [0.12 * 0 + 10833.2 * 1.119 / 6564.61 - 1, 1.3], "anchor": ["Halpha", "Halpha"],
           "center_A": [10833.2 * 1.119, 6564.61 * 2.3], "contam_frac": [0.0, 0.1], "clean": [True, True], "snr": [40.0, 8.0],
           "score": [40.0, 8.0]}).write(root / "grism/line_search/line_candidates.ecsv", format="ascii.ecsv")
    (root / "imaging" / "catalogs").mkdir(parents=True)
    Table({"ID": [7, 8], "mag_ab": [18.5, 23.0], "flux_radius": [10.0, 2.0]}).write(
        root / "imaging/catalogs/direct_catalog.ecsv", format="ascii.ecsv")
    cfg = {"post": {"dir": "post_test", "lineid": {"photz_weight": 0.0, "lyman_break": False}}}
    out = workflow.run_post_group(Table({"group_id": ["g1"]}), tmp_path, cfg, step="lineid")
    assert out["lineid"].endswith("post_test/redshifts_lineid.ecsv")
    m = Table.read(out["lineid_modes"], format="ascii.ecsv")
    assert tuple(m.colnames) == workflow.MODE_COLUMNS and set(m["ID"]) == {7}
    li = Table.read(out["lineid"], format="ascii.ecsv")
    import json
    pk = json.loads(str(li["peaks"][0]))
    assert len(pk) >= 3 and all(len(p) == 5 for p in pk) and pk[0][4] is None      # no 2-D product: on-trace unmeasured
    assert li["morph_fwhm_A"][0] == 0.0 and np.all(np.asarray(m["explains"]) >= 0)
    base = np.asarray(m["ln_data"]) + np.asarray(m["ln_prior"]) + np.asarray(m["ln_break"])
    assert float(m["z"][np.argmax(base)]) == pytest.approx(float(li["z"][0]), abs=1e-6)       # same best mode
    out = workflow.run_post_group(Table({"group_id": ["g1"]}), tmp_path, cfg, step="zbest")
    t = {int(r["ID"]): r for r in Table.read(out["zbest"], format="ascii.ecsv")}
    assert t[7]["z_best"] == pytest.approx(0.119, abs=0.003) and t[7]["z_best_src"] == "lineid"
    assert t[7]["line_best"] == "HeI10833" and bool(t[7]["z_conflict"])
    assert t[8]["z_best"] == pytest.approx(1.3) and t[8]["z_best_src"] == "line_search" and t[8]["z_grade"] == "C"
    assert t[7]["n_req_peaks"] == 0 and bool(t[7]["req_peaks_ok"])           # require_peaks_snr off by default
    with pytest.raises(ValueError):
        workflow.run_post_group(Table({"group_id": ["g1"]}), tmp_path, {"post": {"dir": "post_test", "lineid": {
            "morph_width": "bogus"}}}, step="lineid")


def test_line_search_lowz_pattern_and_lone_line():
    """A [SIII] / HeI / Pabeta pattern is a low-z anchor, not Halpha; a lone line stays Halpha."""

    wave = np.arange(9600.0, 19500.0, 10.0)
    z = 0.119
    flux = np.zeros_like(wave)
    for rest, a in ((10833.2, 12.0), (9533.2, 8.0), (9071.1, 3.5), (12821.6, 5.0), (12570.24, 2.5)):
        flux += a * np.exp(-0.5 * ((wave - rest * (1 + z)) / 9.2) ** 2)
    err = np.full_like(wave, 0.3)
    h = ls.redshift_hypotheses(wave, flux, err, ls.process_spectrum(wave, flux, err))
    assert h[0]["anchor"] in ls.LOWZ_ANCHORS and h[0]["z"] == pytest.approx(z, abs=2e-3)
    rng = np.random.default_rng(1)
    lone = 12.0 * np.exp(-0.5 * ((wave - 12000.0) / 9.2) ** 2) + rng.normal(0, 0.3, wave.size)
    h = ls.redshift_hypotheses(wave, lone, err, ls.process_spectrum(wave, lone, err))
    assert h[0]["anchor"] == "Halpha" and not any(x["anchor"] in ls.LOWZ_ANCHORS for x in h)


def _zb_table():
    """A redshifts_best-like table: 1 clean A, 2 conflict, 3 single-line [OII] z 3.4, 4 order-0, 5 two exposures,
    6 a two-line [OII] z 3.4 (kept), 7 line-search fallback."""

    return Table({"ID": [1, 2, 3, 4, 5, 6, 7], "z_best": [1.2, 1.3, 3.4, 1.1, 1.5, 3.4, 1.0],
                  "z_best_src": ["lineid"] * 6 + ["line_search"], "anchor_best": ["Ha", "Ha", "OII3727", "Ha", "OIII5007", "OII3727", "Ha"],
                  "n_lines_best": [2, 1, 1, 1, 2, 2, 0], "z_conflict": [False, True, False, False, False, False, False],
                  "p_best": [0.9999] * 6 + [np.nan], "contam_frac": [0.05] * 7})


def test_grade_demotions():
    t = _zb_table()
    order0, nexp = {4: ["order0"], 6: ["order0_nearby"]}, {1: 30, 2: 30, 3: 30, 4: 30, 5: 2, 6: 30}
    fl = ZB.grade_flags(t, {}, order0, nexp)
    assert list(fl) == ["", "conflict", "oii_highz", "order0", "few_exp", "order0_nearby", ""]      # nearby: recorded only
    ZB.assign_grades(t, {}, None, "none", order0, nexp, fl)
    assert list(t["z_grade_raw"]) == ["A"] * 6 + ["C"]
    assert list(t["z_grade"]) == ["A", "C", "C", "C", "B", "A", "C"]
    assert list(t["n_exp"]) == [30, 30, 30, 30, 2, 30, -1] and t["calibration_source"][0] == "none"
    # switches: no conflict demotion, [OII] rule off, 2 exposures enough
    t2 = _zb_table()
    fl2 = ZB.grade_flags(t2, {"demote_conflict": False, "demote_oii_zmin": None, "min_exp_A": 2}, order0, nexp)
    assert list(fl2) == ["", "", "", "order0", "", "order0_nearby", ""]
    # no flags / no exposure table: nothing demoted but the conflict and the [OII] rule
    assert list(ZB.grade_flags(_zb_table())) == ["", "conflict", "oii_highz", "", "", "", ""]
    # a transferred map with transfer_max_grade B: no grade A
    t3 = _zb_table()
    ZB.assign_grades(t3, {"transfer_max_grade": "B"}, {"p": [0.5, 1.0], "p_cal": [0.5, 0.95]}, "transfer:edfn.json", order0, nexp)
    assert list(t3["z_grade"]) == ["B", "C", "C", "C", "B", "B", "C"] and "transfer" in t3["grade_flags"][0]


def test_grade_inputs_read_order0_columns_and_exposures(tmp_path):
    (tmp_path / "grism" / "line_search").mkdir(parents=True)
    (tmp_path / "grism" / "extract2d").mkdir(parents=True)
    Table({"ID": [1, 1, 2, 3], "rank": [1, 2, 1, 1], "score": [9.0, 5.0, 8.0, 7.0], "order0": [False, True, True, False],
           "order0_nearby": [False, False, False, True]}).write(tmp_path / "grism/line_search/line_candidates.ecsv", format="ascii.ecsv")
    Table({"ID": [1, 2], "n_frames": [28, 2]}).write(tmp_path / "grism/extract2d/roll_check.ecsv", format="ascii.ecsv")
    order0, nexp = ZB.grade_inputs(tmp_path)
    assert order0 == {2: ["order0"], 3: ["order0_nearby"]} and nexp == {1: 28, 2: 2}   # rank-1 rows only
    order0, _ = ZB.grade_inputs(tmp_path, {"flag_columns": []})
    assert order0 == {2: ["order0"]}
    o, n = ZB.grade_inputs(tmp_path / "missing")                            # tolerated: nothing flagged
    assert o == {} and n is None


def test_field_calibration_and_references(tmp_path):
    rng = np.random.default_rng(3)
    n = 400
    p = np.r_[np.full(n // 2, 0.99), np.full(n // 2, 0.99999)]
    zt = rng.uniform(0.8, 2.0, n)
    good = np.r_[rng.uniform(size=n // 2) < 0.3, rng.uniform(size=n // 2) < 0.9]   # 30% / 90% right
    zb = np.where(good, zt, zt + 0.3)
    t = Table({"ID": np.arange(n), "z_best": zb, "z_best_src": ["lineid"] * n, "anchor_best": ["Ha"] * n,
               "n_lines_best": np.ones(n, int), "z_conflict": np.zeros(n, bool), "p_best": p, "contam_frac": np.zeros(n)})
    # an ID-keyed reference file and a positional one (with a selection), matched to a catalogue
    Table({"ID": np.arange(n), "z_ref": zt}).write(tmp_path / "ref.ecsv", format="ascii.ecsv")
    cat = Table({"ID": np.arange(n), "RA": 150 + np.arange(n) * 1e-3, "DEC": np.full(n, 2.0)})
    Table({"ra": cat["RA"] + 2e-5, "dec": cat["DEC"], "zz": zt, "prob": np.where(np.arange(n) % 2, 0.999, 0.5)}).write(
        tmp_path / "pos.fits")
    r = ZB.match_references([{"path": str(tmp_path / "pos.fits"), "name": "SPE", "z_col": "zz", "ra_col": "ra", "dec_col": "dec",
                              "where": {"prob": [0.99, 1.0]}, "purity": 0.8}], cat)
    assert len(r) == n // 2 and set(r["ref"]) == {"SPE"} and np.all(np.asarray(r["ID"]) % 2 == 1)
    refs = ZB.match_references([{"path": str(tmp_path / "ref.ecsv"), "name": "NIRSpec"}])
    cal, src = ZB.field_calibration(t, refs, {"calib_min_ref": 100})
    assert src == "field:NIRSpec(400)" and cal["n_ref"] == 400
    pc = ZB.calibrate([0.99, 0.99999], cal)
    assert 0.2 < pc[0] < 0.42 and 0.83 < pc[1] < 0.97
    ZB.assign_grades(t, {}, cal, src)
    assert set(t["z_grade"][:n // 2]) == {"C"} and set(t["z_grade"][n // 2:]) == {"A"}
    # purity < 1: an agreement counts 1/purity (capped at 1)
    cal8, _ = ZB.field_calibration(t, r, {"calib_min_ref": 100})
    assert ZB.calibrate([0.99999], cal8)[0] == pytest.approx(min(1.0, np.mean(good[n // 2:][1::2]) / 0.8), abs=1e-9)
    # too few references: the transfer map, else none; demoted sources are not used for the fit
    tr = {"p": [0.0, 1.0], "p_cal": [0.0, 0.9]}
    assert ZB.field_calibration(t, refs[:50], {"calib_min_ref": 100}, transfer=tr, transfer_name="edfn.json") == (tr, "transfer:edfn.json")
    assert ZB.field_calibration(t, refs[:50], {"calib_min_ref": 100}) == (None, "none")
    t["z_conflict"] = np.arange(n) < 350
    assert ZB.field_calibration(t, refs, {"calib_min_ref": 100})[1] == "none"


def test_regrade_existing_products(tmp_path):
    root = tmp_path / "g"
    (root / "post").mkdir(parents=True)
    (root / "grism" / "extract2d").mkdir(parents=True)
    t = _zb_table()
    t["z_grade"], t["p_cal"] = "A", 0.9
    t.write(root / "post/redshifts_best.ecsv", format="ascii.ecsv")
    Table({"ID": [1, 5], "n_frames": [30, 1]}).write(root / "grism/extract2d/roll_check.ecsv", format="ascii.ecsv")
    Table({"ID": [1, 2, 3, 4, 5, 6], "z_ref": [1.2, 1.0, 1.0, 1.1, 1.5, 3.4]}).write(tmp_path / "ref.ecsv", format="ascii.ecsv")
    out = ZB.regrade(root, root / "post", {"calib_refs": [{"path": str(tmp_path / "ref.ecsv"), "name": "R"}], "calib_min_ref": 3},
                     out=tmp_path / "out/redshifts_best.ecsv")
    r = Table.read(out, format="ascii.ecsv")
    assert list(r["z_grade_prev"]) == ["A"] * 7 and r["calibration_source"][0] == "field:R(4)"
    assert list(r["z_grade"]) == ["A", "C", "C", "A", "B", "A", "C"]          # no line candidates: no order-0 flag
    assert (tmp_path / "out/calib_zbest_field.json").exists()
    assert ZB.regrade(root, root / "post", {}, out=tmp_path / "o2.ecsv").exists()     # re-gradable; no refs: 'none'


def test_broad_line_equivalent_width(tmp_path):
    """A broad line (FWHM 150 A, EW 200 A): the 5-bin EW over a continuum 50-150 A away measures its core over its own
    wings; the EW over +-1.5 FWHM over the continuum 2.5-4 FWHM away recovers it."""

    from romanxyz.grism.extract1d import COLUMNS
    from romanxyz.products.emitters import equivalent_width

    wave = np.arange(1.0, 1.9, 0.001)                         # um, 10 A bins
    sig = 150.0 / 2.3548
    line = 200.0 / (np.sqrt(2 * np.pi) * sig) * np.exp(-0.5 * ((wave * 1e4 - 15000.0) / sig) ** 2)
    g = tmp_path / "grism" / "extract1d"
    g.mkdir(parents=True)
    t = Table({c: np.zeros(wave.size) for c in COLUMNS})
    t["wavelength_um"], t["fluxerr"], t["fluxerr_opt"] = wave, np.ones(wave.size), np.ones(wave.size)
    t["line_flux"] = t["line_flux_opt"] = line
    t["flux"] = t["flux_opt"] = 1.0 + line
    t.write(g / "s.dat", format="ascii.commented_header", overwrite=True)
    r = {"file": "s.dat", "center_A": 15000.0, "fwhm_A": 150.0}
    assert equivalent_width(tmp_path, r) < 0.5 * 200.0
    assert equivalent_width(tmp_path, r, n_fwhm=1.5) == pytest.approx(200.0 * 0.9973, rel=0.03)

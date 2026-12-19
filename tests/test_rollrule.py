"""The per-line roll rule (grism/rollcheck.py): per-roll line fluxes, their agreement, and the per-roll contamination."""

import numpy as np


def _multiroll_2d(tmp_path, amps=(2.0, 2.0, 2.0), covered=(True, True, True), contam=(0.0, 0.0, 0.0), name="s2d.fits"):
    """A 2-D product with one -ROLL<r> coadd per entry of ``amps``: a line at 1.5 um of that amplitude, a flat
    continuum of 1, and a contamination model of ``contam`` (a share of the continuum); a roll that is not
    ``covered`` has no weight near the line."""

    from astropy.io import fits

    rng = np.random.default_rng(3)
    nrow, nw = 21, 1000
    wave = 0.9505 + 0.001 * np.arange(nw)
    rows = np.arange(nrow) - 10
    j = int(np.argmin(np.abs(wave - 1.5)))
    hdr = fits.Header({"wave_1": 0.9505, "d_wave": 0.001})
    prof = np.exp(-0.5 * (rows / 1.2) ** 2)[:, None]
    prim = fits.PrimaryHDU()
    prim.header["N_ROLL"] = len(amps)
    hdus = [prim]
    for r, (a, cov, c) in enumerate(zip(amps, covered, contam)):
        line = rng.normal(0, 0.05, (nrow, nw))
        line[:, j - 2:j + 3] += a * prof
        w = np.full((nrow, nw), 1 / 0.05**2)
        if not cov:
            w[:, j - 40:j + 41] = 0.0
            line[:, j - 40:j + 41] = np.nan
        model = c / max(1 - c, 1e-3) * prof * np.ones((1, nw))
        spec = line + prof + model                                        # SPEC2D holds the neighbours' light
        hdus += [fits.ImageHDU(np.float32(line), hdr, name=f"LINE2D-ROLL{r}"),
                 fits.ImageHDU(np.float32(w), hdr, name=f"WHT2D-ROLL{r}"),
                 fits.ImageHDU(np.float32(spec), hdr, name=f"SPEC2D-ROLL{r}"),
                 fits.ImageHDU(np.float32(model), hdr, name=f"CONTAM2D-ROLL{r}")]
    path = tmp_path / name
    fits.HDUList(hdus).writeto(path)
    return path


def test_agreeing_rolls_pass_and_a_one_roll_feature_fails(tmp_path):
    from romanxyz.grism.rollcheck import roll_line_flags

    real = roll_line_flags(_multiroll_2d(tmp_path, name="real.fits"), [{"center_A": 15000.0}])[0]
    assert real["n_roll"] == 3 and real["roll_n_line"] == 3 and real["roll_consistent"]
    fake = roll_line_flags(_multiroll_2d(tmp_path, amps=(2.0, 0.0, 0.0), name="fake.fits"), [{"center_A": 15000.0}])[0]
    assert fake["roll_n_line"] == 3 and not fake["roll_consistent"] and fake["roll_chi2"] > 100


def test_flux_floor_absorbs_calibration_differences(tmp_path):
    from romanxyz.grism.rollcheck import roll_line_rule

    fl = [(100.0, 1.0, 0.0), (105.0, 1.0, 0.0), (95.0, 1.0, 0.0)]           # 5 % apart, 1 % errors
    assert not roll_line_rule(fl, flux_floor=0.0)[0]
    assert roll_line_rule(fl, flux_floor=0.1)[0]


def test_a_line_one_roll_covers_passes_untested(tmp_path):
    from romanxyz.grism.rollcheck import roll_line_flags, roll_line_rule

    d = roll_line_flags(_multiroll_2d(tmp_path, covered=(True, False, False)), [{"center_A": 15000.0}])[0]
    assert d["roll_n_line"] == 1 and d["roll_consistent"] and np.isnan(d["roll_chi2"])
    ok, n, c2 = roll_line_rule([])
    assert ok and n == 0 and np.isnan(c2)


def test_contamination_is_judged_in_the_cleanest_covering_roll(tmp_path):
    from romanxyz.grism.rollcheck import roll_line_flags

    d = roll_line_flags(_multiroll_2d(tmp_path, contam=(0.6, 0.1, 0.6)), [{"center_A": 15000.0}])[0]
    assert abs(d["roll_contam_frac"] - 0.1) < 0.03
    d = roll_line_flags(_multiroll_2d(tmp_path, covered=(True, False, True), contam=(0.6, 0.1, 0.6), name="c.fits"),
                        [{"center_A": 15000.0}])[0]
    assert abs(d["roll_contam_frac"] - 0.6) < 0.03                              # the clean roll does not cover the line


def test_unreadable_product_is_not_tested(tmp_path):
    from romanxyz.grism.rollcheck import roll_line_flags

    d = roll_line_flags(tmp_path / "missing.fits", [{"center_A": 15000.0}])[0]
    assert d["n_roll"] == 0 and d["roll_consistent"]

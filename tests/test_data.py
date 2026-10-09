"""Checks against the downloaded Wang et al. 2022 test set (skipped when absent)."""

from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).resolve().parents[2] / "test_data" / "wang2022a"
SCA = DATA / "FOV0" / "roll_0" / "dither_0x_0y" / "SCA7"
pytestmark = [pytest.mark.data, pytest.mark.skipif(not SCA.exists(), reason="Wang et al. 2022 test data not downloaded")]


def test_truth_wcs_fit_is_subpixel():
    from romanxyz.io import read_exposure, read_mot, truth_catalog_path, valid_sky

    path = next(SCA.glob("*_slitless_final.fits"))
    exp = read_exposure(path)
    mot = read_mot(truth_catalog_path(path))
    ok = valid_sky(np.asarray(mot["RA"], float), np.asarray(mot["DEC"], float))
    ok &= (mot["x"] > 0) & (mot["x"] < 4088) & (mot["y"] > 0) & (mot["y"] < 4088)
    x, y = exp.wcs.world_to_pixel_values(mot["RA"][ok], mot["DEC"][ok])
    assert np.std(x - mot["x"][ok]) < 0.05 and np.std(y - mot["y"][ok]) < 0.05


def test_axe_trace_matches_bright_star():
    """A bright star's trace centre sits on the aXe model to < 0.3 px (SCA1, ID 197387, m=13.5)."""

    from astropy.io import fits

    from romanxyz.grism.trace import AxeConfTrace
    from romanxyz.io import read_mot

    sca1 = DATA / "FOV0" / "roll_0" / "dither_0x_0y" / "SCA1"
    grism = fits.getdata(next(sca1.glob("*_slitless_final.fits")), "SCI")
    mot = read_mot(next(sca1.glob("MOT*.txt")))
    star = mot[mot["NUMBER"] == 197387][0]
    tm = AxeConfTrace(DATA / "configuration", wave_range=(1.2, 1.7))
    dxs, dys, _ = tm.trace(1, star["x"], star["y"])
    offsets = []
    for dx, dy in zip(dxs[::20], dys[::20]):
        row, xc = int(round(star["y"] + dy)), star["x"] + dx
        cols = np.arange(int(xc) - 4, int(xc) + 5)
        v = np.clip(grism[row, cols] - 0.6, 0, None)
        offsets.append(np.sum(cols * v) / v.sum() - xc)
    assert abs(np.median(offsets)) < 0.3

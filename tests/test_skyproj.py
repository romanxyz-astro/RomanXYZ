"""Sky -> detector projection guard (romanxyz.skyproj): a far-off source on an outer-SCA SIP WCS.

The header is the in-flight WCS of an EDF-N SCA13 grism frame (r0101201002001001001_0001_wfi13, romancal 1.2.0;
forward SIP order 5, inverse order 3).  A catalogue source 0.6 deg away projects through the inverse SIP onto the
detector (x, y ~ 3983, 4236) although its true position is ~20,000 px off; unguarded, it was extracted there.
"""

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from romanxyz.skyproj import project_to_frame, sky_sep_arcsec

HEADER = {
    'NAXIS1': 4088,
    'NAXIS2': 4088,
    'CRPIX1': 2044.5,
    'CRPIX2': 2044.5,
    'CD1_1': 3.0171296955955e-05,
    'CD1_2': 3.8822522309392e-06,
    'CD2_1': 4.4378216420661e-06,
    'CD2_2': -2.9839382676698e-05,
    'CTYPE1': 'RA---TAN-SIP',
    'CTYPE2': 'DEC--TAN-SIP',
    'CRVAL1': 268.17904603772,
    'CRVAL2': 65.2228548272,
    'A_ORDER': 5,
    'B_ORDER': 5,
    'A_0_2': 2.99640961895854e-07,
    'A_0_3': -3.5277627865057e-11,
    'A_0_4': -3.2101729096003e-16,
    'A_0_5': 4.73321073306294e-18,
    'A_1_1': 1.20687242243103e-06,
    'A_1_2': -3.2972319078976e-11,
    'A_1_3': -1.7450172134545e-16,
    'A_1_4': 1.85951232558508e-19,
    'A_2_0': 8.86192897457598e-07,
    'A_2_1': -1.4580497016772e-12,
    'A_2_2': 1.60108603091137e-15,
    'A_2_3': 1.49736859693245e-18,
    'A_3_0': -5.944730980679e-11,
    'A_3_1': 7.98890056689176e-16,
    'A_3_2': -7.2031166709313e-19,
    'A_4_0': -2.6812523527048e-15,
    'A_4_1': 2.94025432795829e-19,
    'A_5_0': 4.37226447618497e-18,
    'B_0_2': 1.79148833871511e-06,
    'B_0_3': -6.2735014847214e-11,
    'B_0_4': 7.78296759403458e-15,
    'B_0_5': 3.26862729269812e-18,
    'B_1_1': 5.64061441301928e-07,
    'B_1_2': -5.916492617449e-12,
    'B_1_3': -3.393920415964e-15,
    'B_1_4': 5.26550732034596e-19,
    'B_2_0': 6.35958443647894e-07,
    'B_2_1': -4.693591758819e-11,
    'B_2_2': -3.4418433207766e-15,
    'B_2_3': -6.3299687948893e-19,
    'B_3_0': 1.19050623449056e-12,
    'B_3_1': 1.14043580653459e-15,
    'B_3_2': 2.12117495253354e-18,
    'B_4_0': -3.0147674466768e-15,
    'B_4_1': 2.14668945595824e-18,
    'B_5_0': -1.2013609698179e-18,
    'AP_ORDER': 3,
    'BP_ORDER': 3,
    'AP_0_1': 2.83952588249226e-05,
    'AP_0_2': -3.0177259050948e-07,
    'AP_0_3': 1.12872349638155e-11,
    'AP_1_0': 1.77503021039865e-05,
    'AP_1_1': -1.210275110296e-06,
    'AP_1_2': 3.87419190315145e-11,
    'AP_2_0': -8.7958072691768e-07,
    'AP_2_1': 5.90526804628531e-13,
    'AP_3_0': 4.13705109488136e-11,
    'BP_0_1': 1.62318987849428e-05,
    'BP_0_2': -1.8179569434137e-06,
    'BP_0_3': 5.44363740502146e-11,
    'BP_1_0': 3.6593797571335e-06,
    'BP_1_1': -5.5903543107877e-07,
    'BP_1_2': 2.36863538081974e-12,
    'BP_2_0': -6.1988466013082e-07,
    'BP_2_1': 4.50736923906329e-11,
    'BP_3_0': 3.00659808603913e-12
}
FAR = (269.71221665491015, 65.50095127530993)       # true position ~0.6 deg from the frame centre
NPIX = 4088


def _wcs():
    h = fits.Header()
    h["NAXIS"], h["NAXIS1"], h["NAXIS2"] = 2, NPIX, NPIX
    for k, v in HEADER.items():
        h[k] = v
    return h, WCS(h)


def test_plain_projection_diverges():
    """The bug: the plain inverse lands on the detector, and the round trip is ~2400 arcsec off."""
    _, w = _wcs()
    x, y = (float(v) for v in w.world_to_pixel_values(*FAR))
    assert -200 < x < NPIX + 200 and -1100 < y < NPIX + 1100
    r, d = w.pixel_to_world_values(x, y)
    assert sky_sep_arcsec(r, d, *FAR) > 1000


def test_guard_rejects_far_and_keeps_near():
    _, w = _wcs()
    # on-detector and just-off-detector positions are unchanged
    px = np.array([10.0, 2044.0, 4000.0, 2044.0, 300.0])
    py = np.array([10.0, 2044.0, 4070.0, -900.0, 4088.0 + 900.0])
    ra, dec = w.pixel_to_world_values(px, py)
    x, y = project_to_frame(w, np.r_[ra, FAR[0]], np.r_[dec, FAR[1]], shape=(NPIX, NPIX))
    np.testing.assert_allclose(x[:-1], px, atol=1e-3)
    np.testing.assert_allclose(y[:-1], py, atol=1e-3)
    assert np.isnan(x[-1]) and np.isnan(y[-1])
    # the round-trip test alone also catches it (no pre-cut)
    x2, y2 = project_to_frame(w, *FAR, shape=(NPIX, NPIX), margin_pix=1e6)
    assert np.isnan(x2) and np.isnan(y2)
    # scalars stay scalars
    xs, ys = project_to_frame(w, float(ra[1]), float(dec[1]), shape=(NPIX, NPIX))
    assert np.ndim(xs) == 0 and abs(float(xs) - 2044.0) < 1e-3


class _FlatTrace:
    """Minimal trace model for build_grism_source_list: a 900-px trace along y."""

    def trace_extent(self, sca, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return x, y - 600.0, x, y + 300.0


def test_source_list_drops_far_source(tmp_path):
    from romanxyz.grism.source_lists import build_grism_source_list

    h, w = _wcs()
    ra, dec = w.pixel_to_world_values(np.array([1000.0, 3000.0]), np.array([1500.0, 2500.0]))
    cat = Table({"ID": [1, 2, 3], "RA": np.r_[ra, FAR[0]], "DEC": np.r_[dec, FAR[1]]})
    out = Table.read(build_grism_source_list(h, 13, cat, _FlatTrace(), tmp_path / "s.ecsv"), format="ascii.ecsv")
    assert sorted(out["ID"]) == [1, 2]
    np.testing.assert_allclose(np.sort(np.asarray(out["x0"])), [1000.0, 3000.0], atol=1e-3)

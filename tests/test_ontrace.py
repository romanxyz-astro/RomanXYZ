"""Line-trace alignment (line_search.line_trace_alignment / line_ontrace / add_trace_alignment) on synthetic 2-D
products: a real line sits on its source's trace with the source's cross-dispersion profile; a neighbour's line is
offset, a hot pixel narrower, a contamination residual wider."""

from __future__ import annotations

import numpy as np
import pytest

from romanxyz.grism import line_search as ls

NROW, NW = 21, 1000
WAVE_UM = 0.9505 + 0.001 * np.arange(NW)


def _product(tmp_path, dy=0.0, sigma=1.2, src_sigma=1.2, amp=2.0, align=True, name="s2d.fits"):
    """A combined 2-D product (LINE2D, WHT2D, ALIGN_F146) with a line at 1.5 um, ``sigma`` rows wide, ``dy`` off."""

    from astropy.io import fits

    rng = np.random.default_rng(3)
    rows = np.arange(NROW) - NROW // 2
    line = rng.normal(0, 0.05, (NROW, NW))
    j = int(np.argmin(np.abs(WAVE_UM - 1.5)))
    line[:, j - 2:j + 3] += amp * np.exp(-0.5 * ((rows - dy) / sigma) ** 2)[:, None]
    hdr = fits.Header({"wave_1": 0.9505, "d_wave": 0.001})
    hl = [fits.PrimaryHDU(), fits.ImageHDU(np.float32(line), hdr, name="LINE2D"),
          fits.ImageHDU(np.float32(np.full((NROW, NW), 1 / 0.05 ** 2)), hdr, name="WHT2D")]
    if align:
        img = np.exp(-0.5 * (rows[:, None] / src_sigma) ** 2 - 0.5 * (rows[None, :] / src_sigma) ** 2)
        hl.append(fits.ImageHDU(np.float32(np.repeat(img[None], 3, axis=0)), name="ALIGN_F146"))
    path = tmp_path / name
    fits.HDUList(hl).writeto(path)
    return path


def _measure(path, fwhm_A=50.0):
    return ls.line_trace_flags(path, [{"center_A": 15000.0, "fwhm_A": fwhm_A}])[0]


def test_line_on_the_trace_with_the_source_profile(tmp_path):
    m = _measure(_product(tmp_path))
    assert abs(m["line_dy_pix"]) < 0.1 and m["line_width_ratio"] == pytest.approx(1.0, abs=0.1) and m["line_snr2d"] > 20
    assert m["src_sigma_pix"] == pytest.approx(1.2, abs=0.05)
    assert ls.line_ontrace(m["line_dy_pix"], m["line_width_ratio"], m["line_snr2d"]) is True


@pytest.mark.parametrize("kw, why", [({"dy": 4.0}, "a neighbour's line, 4 rows off"),
                                     ({"sigma": 0.2}, "a hot pixel: one row"),
                                     ({"sigma": 4.5}, "a contamination residual: wider than the source"),
                                     ({"amp": 0.0}, "nothing in the 2-D spectrum")])
def test_line_off_the_trace(tmp_path, kw, why):
    m = _measure(_product(tmp_path, **kw))
    assert ls.line_ontrace(m["line_dy_pix"], m["line_width_ratio"], m["line_snr2d"]) is False, why


def test_offset_is_measured_from_the_source_not_the_strip_centre(tmp_path):
    """Without a direct image the strip centre is the reference and the width is not tested."""

    m = _measure(_product(tmp_path, dy=0.6, align=False))
    assert m["line_dy_pix"] == pytest.approx(0.6, abs=0.1) and np.isnan(m["line_width_ratio"])
    assert ls.line_ontrace(m["line_dy_pix"], m["line_width_ratio"], m["line_snr2d"]) is True


def test_add_trace_alignment_and_ontrace_mask(tmp_path):
    from astropy.table import Table

    d2 = tmp_path / "extract2d"
    d2.mkdir()
    _product(d2, name="spec_2d_g_GRISM_ID1_comb.fits")
    _product(d2, dy=4.0, name="spec_2d_g_GRISM_ID2_comb.fits")
    t = Table({"ID": [1, 1, 2], "file": ["spec_1d_g_GRISM_ID1_comb.dat"] * 2 + ["spec_1d_g_GRISM_ID2_comb.dat"],
               "center_A": [15000.0, 12000.0, 15000.0], "fwhm_A": [50.0, 50.0, 50.0]})
    with pytest.raises(KeyError):
        ls.ontrace_mask(t)
    assert ls.ontrace_mask(t, require=False).all()
    ls.add_trace_alignment(t, d2)
    assert set(ls.TRACE_COLUMNS) <= set(t.colnames)
    assert list(ls.ontrace_mask(t)) == [True, False, False]          # the line; no line at 1.2 um; off the trace
    assert ls.line_ontrace(t["line_dy_pix"], t["line_width_ratio"], t["line_snr2d"], {"max_dy_pix": 10.0})[2]


def test_offset_allowance_grows_with_the_source(tmp_path):
    """An extended galaxy's line regions may sit off its centre: 2 rows off is on the trace of a source 5 px wide."""

    small = _measure(_product(tmp_path, dy=2.0, sigma=1.2, src_sigma=1.2, name="small.fits"))
    big = _measure(_product(tmp_path, dy=2.0, sigma=4.5, src_sigma=5.0, name="big.fits"))
    args = lambda m: (m["line_dy_pix"], m["line_width_ratio"], m["line_snr2d"], None, m["src_sigma_pix"])  # noqa: E731
    assert ls.line_ontrace(*args(small)) is False and ls.line_ontrace(*args(big)) is True

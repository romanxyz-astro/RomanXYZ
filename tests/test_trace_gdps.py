"""The ``gdps`` trace backend (official in-flight optical model, optional dependency).

GDPS places a source from its sky position and the exposure's WFI_CEN pointing; the backend must be bound to a
grism exposure.  The regression data are EDF-N commissioning stars (tests/data/gdps_edfn_*): their sky positions,
the exposures' L2 pointing keywords and frame WCS, and the observed trace position at 1.5 um.
"""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

gdps = pytest.importorskip("roman_gdps_optical_model")

from romanxyz.grism.trace import GDPS_DEFAULT_MODEL, GdpsTrace, build_trace_model, gdps_pointing  # noqa: E402

DATA = Path(__file__).parent / "data"
KEYS = {"RG_V1RA": "ra_v1", "RG_V1DEC": "dec_v1", "RG_V3PA": "pa_v3", "RG_TAPER": "target_aperture", "RG_TRA": "target_ra",
        "RG_TDEC": "target_dec", "RG_PAAP": "pa_aperture", "RG_VASC": "va_scale", "RG_CALV": "calver"}


@pytest.fixture(scope="module")
def stars():
    return Table.read(DATA / "gdps_edfn_stars.ecsv", format="ascii.ecsv")


@pytest.fixture(scope="module")
def reference():
    from importlib.resources import files

    m = gdps.RomanOpticalModel(config_file=str(files("roman_gdps_optical_model") / "config" / GDPS_DEFAULT_MODEL))
    m.wl_grid = np.linspace(0.95, 1.95, 21)
    return m


def pointing_header(row) -> fits.Header:
    return fits.Header({k: (row[c] if isinstance(row[c], str) else float(row[c])) for k, c in KEYS.items()})


def prepared_frame(tmp_path, row) -> Path:
    """A prepared grism frame (header only) of the star's exposure: RG_* pointing keywords + the frame's SCI WCS."""

    sci = fits.Header.fromtextfile(DATA / f"gdps_edfn_{row['exposure']}_wfi{int(row['sca']):02d}_sci.hdr")
    primary = fits.PrimaryHDU(header=pointing_header(row))
    primary.header["RG_SCA"] = int(row["sca"])
    d = tmp_path / "grism" / "prepared"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{row['exposure']}_wfi{int(row['sca']):02d}_grism_cal_prep.fits"
    fits.HDUList([primary, fits.ImageHDU(np.zeros((2, 2), np.float32), header=sci, name="SCI")]).writeto(path, overwrite=True)
    return path


def test_gdps_sky_path_matches_observed_stars(stars, reference):
    """Sky position + exposure pointing puts the model trace within the measured offsets of the observed stars
    (both pointing branches: WFI01_FULL via the V1 keywords, WFI_CEN via the target keywords); the pixel path
    (GDPS convert_sca_to_fpa of the L2 pixel) is off by tens to hundreds of px."""

    tm = GdpsTrace()
    pix_off = []
    for r in stars:
        sca = int(r["sca"])
        xs, ys = tm.sky_curves(sca, r["ra"], r["dec"], gdps_pointing(pointing_header(r)), wave=[1.5])
        assert abs(xs[0, 0] - r["obs_x_1p5"]) < 1.0 and abs(ys[0, 0] - r["obs_y_1p5"]) < 4.0
        fx, fy = reference.coords.convert_sca_to_fpa(r["x0"], r["y0"], sca)
        t = reference._get_beam_trace(xref_fpa=fx, yref_fpa=fy, sca=sca, width=1, order="1")
        px = np.interp(1.5, reference.wl_grid, t["trace_sca_x"][0])
        py = np.interp(1.5, reference.wl_grid, t["trace_sca_y"][0])
        pix_off.append(np.hypot(px - r["obs_x_1p5"], py - r["obs_y_1p5"]))
    assert np.median(pix_off) > 50.0


def test_gdps_bound_frame_on_real_wcs(stars, tmp_path):
    """for_frame (prepared frame or a per-frame product such as the source list) binds the pointing and the WCS:
    trace() of the star's (x0, y0) lands on the observed trace; rows are integers, wavelength runs along +y."""

    for r in stars:
        if not (DATA / f"gdps_edfn_{r['exposure']}_wfi{int(r['sca']):02d}_sci.hdr").exists():
            continue
        prep = prepared_frame(tmp_path, r)
        srclist = tmp_path / "grism" / "source_lists" / prep.name.replace("_prep.fits", "_sources.ecsv")
        for path in (prep, srclist):
            tm = build_trace_model({"backend": "gdps"}).for_frame(path)
            dxs, dys, wavs = tm.trace(int(r["sca"]), float(r["x0"]), float(r["y0"]))
            np.testing.assert_allclose(r["y0"] + dys, np.round(r["y0"] + dys), atol=1e-9)
            assert np.all(np.diff(wavs) > 0)
            x15 = r["x0"] + np.interp(1.5, wavs, dxs)
            y15 = r["y0"] + np.interp(1.5, wavs, dys)
            assert abs(x15 - r["obs_x_1p5"]) < 1.0 and abs(y15 - r["obs_y_1p5"]) < 4.0
            xb, yb, xr, yr = tm.trace_extent(int(r["sca"]), [r["x0"]], [r["y0"]])
            assert abs(yb[0] - (r["y0"] + dys[0])) < 1.0 and abs(yr[0] - (r["y0"] + dys[-1])) < 1.0


def test_gdps_reproduces_beam_trace(stars, reference, tmp_path):
    """The vectorised evaluation equals GDPS calculate_fpa_pos + _get_beam_trace for orders 1 and 0."""

    r = [s for s in stars if (DATA / f"gdps_edfn_{s['exposure']}_wfi{int(s['sca']):02d}_sci.hdr").exists()][0]
    prep = prepared_frame(tmp_path, r)
    pt = gdps_pointing(fits.getheader(prep, 0))
    sca = int(r["sca"])
    for order in ("1", "0"):
        tm = build_trace_model({"backend": "gdps", "order": order}).for_frame(prep)
        xs, ys = tm.curves(sca, [r["x0"]], [r["y0"]], wave=reference.wl_grid)
        fx, fy = reference.coords.calculate_fpa_pos(ra=r["ra"], dec=r["dec"], pointing_ra=pt["ra"], pointing_dec=pt["dec"],
                                                    pointing_pa=pt["pa"], va_scale_factor=pt["k"])
        t = reference._get_beam_trace(xref_fpa=fx, yref_fpa=fy, sca=sca, width=1, order=order)
        np.testing.assert_allclose(xs[0], t["trace_sca_x"][0], atol=1e-3)
        np.testing.assert_allclose(ys[0], t["trace_sca_y"][0], atol=1e-3)


def test_gdps_unbound_raises():
    tm = build_trace_model({"backend": "gdps"})
    with pytest.raises(RuntimeError, match="for_frame"):
        tm.trace(9, 2044.0, 2044.0)
    with pytest.raises(KeyError, match="RG_V1RA"):
        gdps_pointing(fits.Header({"RG_TAPER": "WFI01_FULL", "RG_VASC": 1.0}))

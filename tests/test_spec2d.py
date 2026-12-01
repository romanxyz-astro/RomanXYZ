"""2-D product format v2 (romanxyz.grism.spec2d): lossless split, readers that serve both formats, prune."""


import numpy as np
import pytest
from astropy.io import fits
from scipy.spatial import cKDTree

from romanxyz.grism import extract2d, spec2d
from romanxyz.grism.background import SCATTERED_LIGHT
from romanxyz.grism.config import build_grism_config
from romanxyz.grism.line_search import order0_hits, scattered_light_flags
from romanxyz.products.emitters import exposure_line_flux

from test_noise import _frame


def _product(flux_radius):
    rng = np.random.default_rng(3)
    cfg = build_grism_config({"extraction": {"wavelength_min_um": 1.38, "wavelength_max_um": 1.62}})
    meta = [{"roll": 10.0, "pa_disp": 30.2}, {"roll": 11.4, "pa_disp": 31.6}, {"roll": 3.0, "pa_disp": 23.5}]
    frames = {"fits": [_frame(rng) for _ in meta], "paths": ["a", "b", "c"], "scas": [1, 2, 1], "meta": meta}
    for f in frames["fits"]:                       # a scattered-light pixel on the trace of every exposure
        f["DQ2D"].data[6, 40] |= SCATTERED_LIGHT
    return extract2d._combine_2d_source("1", {"RA": 0.0, "DEC": 0.0, "flux_radius": flux_radius}, frames, cfg)


def _cards(h):
    return [(c.keyword, repr(c.value), c.comment) for c in h.cards if not spec2d._STRUCTURAL.match(c.keyword)]


@pytest.mark.parametrize("flux_radius", [3.0, 0.5])            # extended (all planes) and compact
def test_v2_round_trip_and_readers(tmp_path, flux_radius):
    comb = _product(flux_radius)
    v1, v2 = tmp_path / "spec_2d_g_ID1_comb.fits", tmp_path / "v2" / "spec_2d_g_ID1_comb.fits"
    v2.parent.mkdir()
    spec2d.write_2d_product(comb, v1, version=1)
    spec2d.write_2d_product(comb, v2)
    side = spec2d.sidecar_path(v2)
    assert side.exists() and not spec2d.sidecar_path(v1).exists()
    with fits.open(v2) as h:
        assert h[0].header["PRODVER"] == 2 and not any(spec2d.EXPOSURE_HDU.match(x.name) for x in h)

    back, ref = spec2d.to_v1(v2), fits.open(v1)                # lossless: every extension and card of the v1 file
    assert [x.name for x in back] == [x.name for x in ref]
    for a, b in zip(ref, back):
        assert _cards(a.header) == _cards(b.header), a.name
        if isinstance(a, fits.BinTableHDU):
            assert all(np.array_equal(np.asarray(a.data[c]), np.asarray(b.data[c])) for c in a.columns.names
                       if np.asarray(a.data[c]).dtype.kind != "f")
            assert all(np.array_equal(a.data[c], b.data[c], equal_nan=True) for c in a.columns.names
                       if np.asarray(a.data[c]).dtype.kind == "f")
        elif a.data is not None:
            assert np.array_equal(a.data, b.data, equal_nan=True) and a.data.dtype.kind == b.data.dtype.kind, a.name

    # the readers give the same on both formats, from a plain fits.open and from open_2d
    w = np.asarray(comb["WAVE-0"].data["wavelength"], float) * 1e4
    j = len(w) // 2
    trees = {"b": (cKDTree([[float(comb["WAVE-1"].data["xs"][j]), float(comb["WAVE-1"].data["ys"][j])]]), np.array([7]))}
    from romanxyz.post import emitters as sel

    res = {}
    for name, path in (("v1", v1), ("v2", v2)):
        with fits.open(path, memmap=True, lazy_load_hdus=True) as h:
            assert extract2d.frame_count(h) == 3
            assert [extract2d.frame_header(h, k)["DATAPATH"] for k in range(3)] == ["a", "b", "c"]
            ex = exposure_line_flux(h, float(w[j]))
            dq = [np.asarray(extract2d.frame_hdu(h, "DQ2D", k).data) for k in range(3)]
            spec_k = extract2d.frame_hdu(h, "SPEC2D", 1)
        with spec2d.open_2d(path) as h:
            assert ("LINE2D-2" in h) and ("WAVE-7" not in h)
            assert ("SPEC2D-0" in h) == (flux_radius > 1.8) == (spec_k is not None)
            line = np.asarray(h["LINE2D-2"].data)
        res[name] = (scattered_light_flags(path, [float(w[40]), 5000.0]), order0_hits(path, [float(w[j]), 5000.0], trees, 1),
                     ex, sel.exposure_snr(path, float(w[j])), dq, line)
    assert res["v1"][0] == res["v2"][0] and res["v2"][0][0] == [True, False]
    assert res["v1"][1] == res["v2"][1] == [True, False]
    assert np.allclose(res["v1"][2], res["v2"][2]) and np.allclose(res["v1"][3], res["v2"][3], equal_nan=True)
    assert all(np.array_equal(a, b) for a, b in zip(res["v1"][4], res["v2"][4]))
    assert np.array_equal(res["v1"][5], res["v2"][5], equal_nan=True)

    # convert_to_v2 of the v1 file = the v2 written directly
    assert spec2d.convert_to_v2(v1) and not spec2d.convert_to_v2(v1)
    with fits.open(spec2d.sidecar_path(v1)) as a, fits.open(side) as b:
        assert [x.name for x in a] == [x.name for x in b]
        assert all(np.array_equal(x.data, y.data, equal_nan=True) for x, y in zip(a[1:], b[1:]))

    # prune = delete the sidecar; the trace (WAVE-k: wavelength, xs, ys) stays readable
    assert extract2d.prune_exposure_planes(v2) > 0 and not side.exists()
    assert extract2d.prune_exposure_planes(v2) == 0
    with fits.open(v2) as h:
        assert h[0].header["PRUNED"] and extract2d.frame_count(h) == 0
        assert extract2d.frame_hdu(h, "LINE2D", 0) is None
        assert np.array_equal(extract2d.frame_hdu(h, "WAVE", 0).data["wavelength"], comb["WAVE-0"].data["wavelength"])
        assert extract2d.frame_header(h, 0)["DATAPATH"] == "a"
        assert not any(x.name.startswith("ALIGN_") for x in h)

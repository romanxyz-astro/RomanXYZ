"""Deep multi-band detection catalogue (imaging/deepcat.py), zero-point terms (imaging/zpterms.py) and the mosaic
zero-point normalisation (next round, NEXT_ROUND_TODO items 12-14, 17, 28)."""

import asdf
import numpy as np
import pytest
from astropy.table import Table

from romanxyz.imaging import deepcat, zpterms

ZP = 26.0
SIG = 1.0                                  # Gaussian PSF sigma (px)
NOISE = 0.01                               # e-/s per pixel


def _header(n):
    return {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 268.786, "CRVAL2": 65.345, "CRPIX1": n / 2, "CRPIX2": n / 2,
            "CDELT1": -0.1075 / 3600, "CDELT2": 0.1075 / 3600, "CUNIT1": "deg", "CUNIT2": "deg", "NAXIS1": n, "NAXIS2": n}


def _sources():
    rng = np.random.default_rng(1)
    stars = [(x, y, 400.0) for x in (90, 230, 370, 510) for y in (90, 230, 370, 510)]          # bright, isolated
    faint = [(160 + 7 * k, 160 + 140 * (k % 3), 4.0) for k in range(6)]
    pair = [(300.0, 300.0, 40.0), (304.5, 300.0, 20.0)]                                     # close pair
    jit = rng.uniform(-0.4, 0.4, (len(stars) + len(faint) + len(pair), 2))
    out = [(x + j[0], y + j[1], f) for (x, y, f), j in zip(stars + faint + pair, jit)]
    return out


def _image(n, srcs, scale, rng):
    yy, xx = np.mgrid[:n, :n]
    img = np.zeros((n, n))
    for x, y, f in srcs:
        img += scale * f / (2 * np.pi * SIG ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * SIG ** 2))
    return (img + rng.normal(0, NOISE, img.shape)).astype(np.float32)


def _write_mosaic(path, data, band, zp=ZP, cover=None):
    n = data.shape[0]
    w = np.full(data.shape, 1.0 / NOISE ** 2, np.float32)
    if cover is not None:
        w[~cover] = 0
        data = np.where(cover, data, np.nan).astype(np.float32)
    asdf.AsdfFile({"data": data, "weight": w, "nexp": (w > 0).astype(np.uint16), "wcs": _header(n),
                   "meta": {"band": band, "zeropoint_ab": zp}}).write_to(path)


@pytest.fixture(scope="module")
def deep(tmp_path_factory):
    d = tmp_path_factory.mktemp("deep")
    rng = np.random.default_rng(7)
    n = 600
    srcs = _sources()
    mos = d / "mosaics"
    mos.mkdir()
    _write_mosaic(mos / "F146_mosaic.asdf", _image(n, srcs, 1.0, rng), "F146")
    _write_mosaic(mos / "F158_mosaic.asdf", _image(n, srcs, 1.2, rng), "F158")
    half = np.zeros((n, n), bool)
    half[:, : n // 2] = True
    _write_mosaic(mos / "F158_extra_mosaic.asdf", _image(n, srcs, 1.2, rng), "F158", cover=half)
    _write_mosaic(mos / "F106_mosaic.asdf", _image(n, srcs, 0.8, rng), "F106")
    old = Table({"ID": [11, 12, 12900], "RA": [0.0, 0.0, 0.0], "DEC": [0.0, 0.0, 0.0], "artifact_flag": [0, 1, 0]})
    from astropy.io import fits
    from astropy.wcs import WCS

    w = WCS(fits.Header(_header(n)))
    for k, (x, y) in enumerate([(300.0, 300.4), (90.3, 90.1), (370.0, 370.0)]):
        old["RA"][k], old["DEC"][k] = w.all_pix2world(x, y, 0)
    old.write(d / "old.ecsv", format="ascii.ecsv")
    cfg = {"tile": 300, "margin": 64, "weight_smooth": 16, "background_box": 64, "detect_background_box": 32,
           "crossmatch": {"catalog": str(d / "old.ecsv"), "tag": "v1201", "prefix": "COMT2", "radius_arcsec": 0.5},
           "aliases": {"LRD1": 12900}, "random_radii": [1, 2, 3, 4, 6, 8, 12], "n_random": 300}
    res = deepcat.build_deep_catalog([mos], d / "catalogs", cfg, n_workers=1)
    t = Table.read(res["catalog"], format="ascii.ecsv")
    return {"dir": d, "res": res, "t": t, "srcs": srcs, "wcs": w}


def test_deep_catalog_detects_and_measures(deep):
    t, srcs = deep["t"], deep["srcs"]
    xy = np.c_[np.asarray(t["x"]), np.asarray(t["y"])]
    for x, y, f in srcs:
        d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
        assert d.min() < (0.15 if f >= 40 else 0.6), (x, y, f)
    # no spurious sources at S/N >= 5 (pure Gaussian noise elsewhere)
    snr = np.asarray(t["snr_stack"], float)
    assert np.sum(snr >= 5) <= len(srcs) + 1
    # totals: stars (flux 400 e-/s x band scale) in uJy at zp 26
    to_ujy = 10 ** (-0.4 * (ZP - 23.9))
    st = [np.argmin(np.hypot(xy[:, 0] - x, xy[:, 1] - y)) for x, y, f in srcs if f == 400]
    for band, s in (("F146", 1.0), ("F158", 1.2), ("F106", 0.8)):
        true = 400 * s * to_ujy
        assert np.median(np.asarray(t[f"f_ap_{band}"])[st]) == pytest.approx(true, rel=0.02)
        assert np.median(np.asarray(t[f"f_tot_{band}"])[st]) == pytest.approx(true, rel=0.03)
    # aperture correction of a sigma = 1 px Gaussian from r = 3 px: 1 / (1 - exp(-4.5))
    assert deep["res"]["apcor"]["F146"] == pytest.approx(1 / (1 - np.exp(-4.5)), rel=0.01)
    # errors from random apertures: stars' S/N in F146 ~ 400 / (NOISE sqrt(pi 9) ...): within a factor 1.5 of white noise
    e = np.median(np.asarray(t["e_ap_F146"])[st]) / to_ujy / deep["res"]["apcor"]["F146"]
    assert e == pytest.approx(NOISE * np.sqrt(np.pi * 9), rel=0.35)
    # F158 = F158 + F158_extra on the left half: the left half is deeper
    left = np.asarray(t["x"]) < 280
    eb = np.asarray(t["e_ap_F158"])
    assert np.median(eb[left]) < 0.85 * np.median(eb[~left])


def test_deep_catalog_interface_and_ids(deep):
    t, d = deep["t"], deep["dir"]
    for c in ("ID", "RA", "DEC", "mag_ab", "kron_flux", "kron_fluxerr", "a", "b", "theta", "flux_radius", "x", "y", "snr",
              "repeat_confirmed", "saturated", "sat_npix", "mag_f158_ap", "snr_f158_ap", "flux_f106_ap", "name", "deep_flag",
              "single_band", "snr_stack", "theta_sky", "f_tot_F158", "id_v1201", "alias"):
        assert c in t.colnames, c
    assert t.meta["xy_frame"] == "mosaic"
    assert np.all(np.diff(np.asarray(t["ID"])) > 0)
    assert str(t["name"][0]).startswith("RomanXYZ-J269p65-")
    # kron_flux / mag_ab: total F146 flux at the F146 zero point
    k = np.isfinite(np.asarray(t["kron_flux"])) & (np.asarray(t["kron_flux"]) > 0)
    zp = np.asarray(t["mag_ab"])[k] + 2.5 * np.log10(np.asarray(t["kron_flux"])[k])
    assert np.allclose(zp, ZP, atol=1e-4)
    assert set(np.asarray(t["band"])[k]) <= {"F146"}
    # crossmatch + alias: the old 12900 sat on the star at (370, 370)
    xm = Table.read(d / "catalogs" / "id_crossmatch_v1201.ecsv", format="ascii.ecsv")
    new = int(xm["ID"][xm["ID_v1201"] == 12900][0])
    row = t[np.asarray(t["ID"]) == new][0]
    assert np.hypot(row["x"] - 370, row["y"] - 370) < 0.6
    al = Table.read(d / "catalogs" / "aliases.ecsv", format="ascii.ecsv")
    assert al["alias"][0] == "RomanXYZ-J269p65-LRD1" and int(al["ID"][0]) == new
    assert row["alias"] == "RomanXYZ-J269p65-LRD1"
    # direct_catalog + thumbnails (grism interface) and the segmentation map
    dc = Table.read(d / "catalogs" / "direct_catalog.ecsv", format="ascii.ecsv")
    assert len(dc) == len(t)
    from romanxyz.grism.contamination import load_thumbnails

    th = load_thumbnails(d / "catalogs" / "direct_catalog_thumbs.npz")
    assert new in th and th[new]["img"].sum() > 0
    assert np.allclose(th[new]["jac"], [-0.1075, 0, 0, 0.1075], atol=2e-3)
    with asdf.open(d / "catalogs" / "deep_segmentation.asdf") as af:
        seg = np.array(af["seg"])
    assert seg[int(round(row["y"])), int(round(row["x"]))] == new
    assert set(np.unique(seg)) - {0} <= set(np.asarray(t["ID"]).tolist())


def test_close_pair_deblended(deep):
    t = deep["t"]
    xy = np.c_[np.asarray(t["x"]), np.asarray(t["y"])]
    near = np.hypot(xy[:, 0] - 302, xy[:, 1] - 300) < 5
    assert near.sum() == 2


def test_field_tag_and_ids():
    assert deepcat.field_tag(268.786, 65.345) == "J269p65"
    assert deepcat.field_tag(229.2, 39.0) == "J229p39"
    assert deepcat.field_tag(264.1, 73.1) == "J264p73"
    assert deepcat.field_tag(150.1, -2.3) == "J150m02"
    assert deepcat.public_names([5], "RomanXYZ", "J269p65") == ["RomanXYZ-J269p65-5"]
    ra = np.array([10.0, 10.001, 10.002])
    dec = np.array([1.0, 0.999, 1.001])
    ids = deepcat.assign_ids(ra, dec)
    assert list(ids) == [2, 1, 3]                                   # Dec order
    prev = Table({"ID": [7, 40], "RA": [10.001, 10.002], "DEC": [0.999, 1.001]})
    ids2 = deepcat.assign_ids(np.r_[ra, 10.003], np.r_[dec, 1.002], prev)
    assert ids2[1] == 7 and ids2[2] == 40 and set(ids2[[0, 3]]) == {41, 42}


def test_c_of_r_pins():
    cog = {"radii": [1.5, 2.0, 3.0, 5.0, 10.0, 30.0], "g": [0.6, 0.8, 1.0, 1.1, 1.15, 1.2], "apcor": 1.2}
    c = deepcat.c_of_r(cog, np.array([3.0, 30.0, 60.0, 5.0]), 30.0)
    assert c[0] == pytest.approx(1.2) and c[1] == pytest.approx(1.0) and c[2] == 1.0 and c[3] == pytest.approx(1.2 / 1.1)


def test_detection_image_ivar_and_weights():
    d = {"A": np.full((4, 4), 2.0, np.float32), "B": np.full((4, 4), 4.0, np.float32)}
    w = {"A": np.full((4, 4), 1.0, np.float32), "B": np.full((4, 4), 3.0, np.float32)}
    det, noise, meas, _ = deepcat.detection_image(d, w, ["A", "B"], {})
    assert np.allclose(det, (2 + 12) / 4) and np.allclose(noise, 0.5)
    det, noise, _, _ = deepcat.detection_image(d, w, ["A", "B"], {"B": 0.0})
    assert np.allclose(det, 2.0) and np.allclose(noise, 1.0)
    ww = np.ones((40, 40), np.float32)
    ww[5:8, 5:8] = 0
    ww[20:, 20:] = 4
    sm = deepcat.smooth_weight(ww, 10)
    assert np.all(sm[5:8, 5:8] == 0) and np.all(sm[ww > 0] > 0)
    assert np.all(deepcat.smooth_weight(ww, 10, fill=True)[5:8, 5:8] > 0)
    ww[:, 30:] = 0
    assert np.all(deepcat.smooth_weight(ww, 10, fill=True, hole_max_area=50)[:, 30:] == 0)


def test_zp_terms_recovered():
    rng = np.random.default_rng(3)
    true_e = {"01033_01_003": 0.14, "01033_02_004": 0.10, "01033_04_005": 0.0}
    true_s = {s: rng.normal(0, 0.03) for s in range(1, 19)}
    mean_s = np.mean(list(true_s.values()))
    rows = []
    for src in range(400):
        m0 = rng.uniform(18, 21)
        for ep in true_e:
            for _ in range(2):
                s = int(rng.integers(1, 19))
                rows.append((str(src), "F146", ep, s, m0 + true_e[ep] + true_s[s] + rng.normal(0, 0.01), 0.01))
    meas = Table(rows=rows, names=["source", "band", "epoch", "sca", "mag", "mag_err"])
    t = zpterms.solve_zp_terms(meas, reference={"F146": "01033_04_005"})
    get = {(r["kind"], r["key"]): r["dz"] for r in t}
    # epochs: relative to the reference; the SCA mean is absorbed in the anchor
    assert get[("epoch", "01033_01_003")] == pytest.approx(0.14, abs=0.006)
    assert get[("epoch", "01033_02_004")] == pytest.approx(0.10, abs=0.006)
    for s, v in true_s.items():
        assert get[("sca", f"SCA{s:02d}")] == pytest.approx(v - mean_s, abs=0.008)


def test_exposure_keys_and_scales():
    k = zpterms.exposure_keys("r0103301003001001001_0001_wfi07_f146_cal_bkgsub.fits")
    assert k == {"program": "01033", "epoch": "01033_01_003", "visit": "01033_01_003_001_001_001", "sca": 7, "band": "F146"}
    from romanxyz.imaging.mosaic import exposure_scales

    files = ["r0103301003001001001_0001_wfi07_f146_cal_bkgsub.fits", "r0103304005001001001_0001_wfi08_f146_cal_bkgsub.fits"]
    s, zref, _ = exposure_scales(files, [27.80, 27.84], "F146", None)
    assert np.all(s == 1.0) and zref == pytest.approx(27.82)
    s, zref, _ = exposure_scales(files, [27.80, 27.84], "F146", {"normalise": True})
    assert s[0] == pytest.approx(10 ** (0.4 * 0.02)) and s[1] == pytest.approx(10 ** (-0.4 * 0.02))
    terms = Table(rows=[("F146", "epoch", "01033_01_003", 0.14, 0.0, 10, 5)],
                  names=["band", "kind", "key", "dz", "dz_err", "n", "n_src"])
    s, zref, dz = exposure_scales(files, [27.80, 27.84], "F146", {"normalise": True, "terms": terms, "reference": {"F146": 27.80}})
    assert dz[0] == pytest.approx(0.14) and s[0] == pytest.approx(10 ** (0.4 * 0.14))   # faint epoch brightened


def test_tracecal_star_like_mosaic_frame():
    from romanxyz.grism.tracecal import _star_like

    t = Table({"kron_flux": [10.0], "a": [1.0], "b": [0.9], "x": [20000.0], "y": [15000.0]})
    assert not _star_like(t[0])
    t.meta["xy_frame"] = "mosaic"
    assert _star_like(t[0])


def test_hot_mode_halo_neighbour(tmp_path):
    """A compact neighbour inside a bright star's extended halo: the cold pass keeps it in the star's segment, the hot
    pass recovers it; a point-symmetric pair of halo bumps (ring structure) is rejected by the mirror test."""
    n = 400
    yy, xx = np.mgrid[:n, :n]
    rng = np.random.default_rng(11)
    cx = cy = 200.0
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    img = 2e4 / (2 * np.pi) * np.exp(-r2 / 2) + 3.0 * np.exp(-np.sqrt(r2) / 25.0)          # core + broad halo
    nb = (230.0, 214.0)
    img += 6.0 / (2 * np.pi) * np.exp(-((xx - nb[0]) ** 2 + (yy - nb[1]) ** 2) / 2)
    for sgn in (1, -1):                                                                       # symmetric halo bumps
        img += 6.0 / (2 * np.pi) * np.exp(-((xx - cx - sgn * 20) ** 2 + (yy - cy + sgn * 28) ** 2) / 2)
    img = (img + rng.normal(0, NOISE, img.shape)).astype(np.float32)
    mos = tmp_path / "m"
    mos.mkdir()
    _write_mosaic(mos / "F146_mosaic.asdf", img, "F146")
    _write_mosaic(mos / "F158_mosaic.asdf", (img + rng.normal(0, NOISE, img.shape)).astype(np.float32), "F158")
    base = {"tile": 400, "margin": 0, "weight_smooth": 16, "background_box": 0, "detect_background_box": 0,
            "random_radii": [1, 2, 3, 4], "n_random": 200, "save_detection": False, "replace_direct": False, "cog_min_stars": 0}
    found = {}
    for hot in (0, 16):
        t = Table.read(deepcat.build_deep_catalog([mos], tmp_path / f"c{hot}", {**base, "hot_box": hot})["catalog"],
                       format="ascii.ecsv")
        d = np.hypot(np.asarray(t["x"]) - nb[0], np.asarray(t["y"]) - nb[1])
        found[hot] = (d.min() < 1.0, t)
    assert found[16][0]
    t = found[16][1]
    hot = np.asarray(t["hot_mode"], bool)
    assert hot.any()
    for sgn in (1, -1):
        d = np.hypot(np.asarray(t["x"]) - cx - sgn * 20, np.asarray(t["y"]) - cy + sgn * 28)
        assert not np.any(hot & (d < 2))

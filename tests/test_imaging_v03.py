"""v0.3 direct-imaging fixes: grown source mask + polynomial background, detector-fixed
dot / string / streak maps from detector stacks, catalogue artifact flags, clipped mosaic combine."""

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from romanxyz.imaging import artifacts
from romanxyz.imaging.background import background_subtract
from romanxyz.imaging.mosaic import build_mosaics, clipped_combine
from romanxyz.imaging.srcmask import grow_by_size, own_grown_mask


def _galaxy_scene(rng, n=1024):
    """Sky gradient + one bright extended galaxy with a faint exponential halo + noise."""
    yy, xx = np.mgrid[:n, :n]
    sky = 1.0 + 0.05 * (xx / n) + 0.03 * (yy / n) ** 2
    r = np.hypot(xx - n / 2, yy - n / 2)
    gal = 40.0 * np.exp(-r / 6.0) + 0.06 * np.exp(-r / 60.0)
    return sky, gal, rng.normal(0.0, 0.05, (n, n)), r


def test_grow_by_size_scales_with_area():
    seg = np.zeros((300, 300), int)
    seg[50:52, 50:52] = 1                       # 4 px
    seg[150:190, 150:190] = 2                   # 1600 px
    grown = grow_by_size(seg, k=2.5, r0=3.0)
    assert grown[51, 56] and not grown[51, 60]                       # r = 3 + 2.5 * 1.13 = 5.8 px
    assert grown[170, 190 + 50] and not grown[170, 190 + 60]          # r = 3 + 2.5 * 22.6 = 59 px


def test_grown_mask_and_poly_keep_the_halo():
    """The 128-px mesh with the 5-px mask eats the galaxy's halo; the grown mask + order-2 surface keeps it."""
    rng = np.random.default_rng(3)
    sky, gal, noise, r = _galaxy_scene(rng)
    img = sky + gal + noise
    halo = (r > 30) & (r < 150)
    _, sub_old = background_subtract(img, {"box_size": [128, 128], "filter_size": [5, 5]})
    big = own_grown_mask(img, cfg={"grow_k": 2.5, "grow_r0": 3.0})
    _, sub_new = background_subtract(img, {"box_size": [128, 128], "filter_size": [5, 5], "method": "poly"}, extra_mask=big)
    true = gal[halo].sum()
    err_old = abs(sub_old[halo].sum() - true) / true
    err_new = abs(sub_new[halo].sum() - true) / true
    assert err_new < 0.5 * err_old and err_new < 0.2
    far = r > 300
    assert abs(np.median(sub_new[far])) < 0.01                       # the sky gradient is removed


def test_poly_background_defaults_off_mesh_unchanged():
    rng = np.random.default_rng(4)
    img = 1.0 + rng.normal(0, 0.05, (512, 512))
    m1, s1 = background_subtract(img, {"box_size": [128, 128], "filter_size": [5, 5]})
    m2, s2 = background_subtract(img, {"box_size": [128, 128], "filter_size": [5, 5], "method": "mesh"}, extra_mask=None)
    assert np.allclose(m1, m2)


def _stack_scene(rng, n=600):
    a = rng.normal(0.0, 0.08, (n, n))
    t = np.linspace(0, 1, 400)
    xs, ys = (100 + 300 * t).astype(int), (100 + 200 * t + 20 * np.sin(6 * t)).astype(int)
    a[ys, xs] += 0.6                                                   # a thin string
    a[ys + 1, xs] += 0.6
    dots = [(450, 100), (500, 480), (80, 500)]
    for x, y in dots:
        a[y - 1:y + 2, x - 1:x + 2] += 0.8
    a[540:542, 420:520] += 0.15                                         # a faint streak (too faint for the dot test)
    return a, (xs, ys), dots


def test_classify_strings_dots_and_regions():
    rng = np.random.default_rng(5)
    a, (xs, ys), dots = _stack_scene(rng)
    amap, info = artifacts.classify_detector_stack(a, regions=[{"box": [400, 600, 400, 600], "kind": "streak"}])
    assert np.mean((amap[ys, xs] & artifacts.ART_STRING) > 0) > 0.9
    assert len(info["strings"]) == 1
    for x, y in dots:
        assert amap[y, x] & artifacts.ART_DOT
    assert np.mean((amap[540, 430:510] & artifacts.ART_STREAK) > 0) > 0.7   # the faint streak inside the region
    assert not (amap[540, 430:510] & artifacts.ART_DOT).any()
    assert (amap > 0).mean() < 0.03                                    # noise left alone
    assert not amap[:60, :60].any()


def _write_prepared(path, sci, ra0, dec0, sky=0.5):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra0, dec0]
    w.wcs.crpix = [sci.shape[1] / 2, sci.shape[0] / 2]
    w.wcs.cdelt = [-0.11 / 3600, 0.11 / 3600]
    prim = fits.PrimaryHDU()
    prim.header["RG_ELEM"] = "F146"
    prim.header.add_history(f"Background2D subtracted (median level {sky:.4f} e-/s)")
    fits.HDUList([prim, fits.ImageHDU(sci.astype(np.float32), w.to_header(), name="SCI"),
                  fits.ImageHDU(np.full(sci.shape, 0.05, np.float32), w.to_header(), name="ERR"),
                  fits.ImageHDU(np.zeros(sci.shape, np.uint32), name="DQ")]).writeto(path)
    return str(path)


def test_detector_stack_keeps_fixed_features_not_galaxies(tmp_path):
    """A string at a fixed detector position in every pointing is 'fixed' and flagged; a galaxy at the same detector
    pixel in the repeated exposures of one pointing only is not (the prototype's galaxy-core failure)."""
    rng = np.random.default_rng(6)
    n = 400
    yy, xx = np.mgrid[:n, :n]
    frames = []
    for p in range(4):
        for rep in range(3 if p == 0 else 1):                         # pointing 0 has three repeats
            img = rng.normal(0.0, 0.04, (n, n))
            img[200, 80:330] += 0.5                                    # detector-fixed string
            img[201, 80:330] += 0.5
            gx, gy = (300, 300) if p == 0 else (60 + 90 * p, 330 - 70 * p)
            img += 3.0 * np.exp(-np.hypot(xx - gx, yy - gy) / 4.0)    # a galaxy (moves between pointings)
            frames.append({"path": _write_prepared(tmp_path / f"f{p}_{rep}.fits", img, 150.0 + p, 2.0), "pointing": p})
    stack, fixed, bad, npt = artifacts.detector_stack(frames)
    assert npt == 4 and fixed[200, 150:300].mean() > 0.8 and not fixed[295:306, 295:306].any()
    amap, _ = artifacts.classify_detector_stack(stack, fixed, bad=bad)
    assert (amap[200, 100:300] & artifacts.ART_STRING).mean() > 0.8
    assert not amap[290:311, 290:311].any()                           # galaxy core not masked
    n_masked = artifacts.apply_artifact_map(frames[0]["path"], amap)
    assert n_masked == int((amap > 0).sum()) and artifacts.apply_artifact_map(frames[0]["path"], amap) == 0
    with fits.open(frames[0]["path"]) as h:
        assert np.isnan(h["SCI"].data[200, 200]) and h["DQ"].data[200, 200] & 1


def test_artifact_flags(tmp_path):
    n = 200
    amap = np.zeros((n, n), np.uint8)
    amap[100, 50:150] = artifacts.ART_STRING
    amap[20:23, 20:23] = artifacts.ART_DOT
    mp = tmp_path / "artifacts_SCA03.fits"
    fits.writeto(mp, amap)
    prep = _write_prepared(tmp_path / "p.fits", np.zeros((n, n)), 150.0, 2.0)
    w = WCS(fits.getheader(prep, "SCI"))
    ra, dec = w.pixel_to_world_values(np.array([100.0, 21.0, 180.0, 100.0]), np.array([104.0, 25.0, 180.0, 120.0]))
    flag = artifacts.artifact_flags(ra, dec, np.array([5.0, 5.0, 5.0, 5.0]), [(prep, 3)], {3: str(mp)})
    assert list(flag) == [artifacts.ART_STRING, artifacts.ART_DOT, 0, 0]


def test_clipped_combine_rejects_minority_outliers():
    rng = np.random.default_rng(7)
    s = 1.0 + rng.normal(0, 0.01, (8, 10, 10)).astype(np.float32)
    w = np.full_like(s, 1.0 / 0.01 ** 2)
    s[:2, 5, 5] += 1.0                                                 # a dot in 2 of 8 exposures
    mean, wt, nn, nrej = clipped_combine(s, w)
    assert abs(mean[5, 5] - 1.0) < 0.02 and nrej[5, 5] == 2 and wt[5, 5] == pytest.approx(6 / 0.01 ** 2)
    m4, _, _, r4 = clipped_combine(s[:4], w[:4])                        # < 5 exposures: plain mean
    assert m4[5, 5] == pytest.approx(np.mean(s[:4, 5, 5]), rel=1e-5) and r4.sum() == 0


def test_build_mosaics_clip_matches_mean_on_clean_data(tmp_path):
    import asdf

    rng = np.random.default_rng(8)
    files = []
    for k in range(6):
        img = 0.2 + rng.normal(0, 0.01, (120, 120))
        if k == 0:
            img[60, 60] += 5.0                                         # an outlier in one exposure
        files.append(_write_prepared(tmp_path / f"e{k}.fits", img, 150.0 + 1e-5 * k, 2.0))
    pm = build_mosaics(files, tmp_path / "mean", combine="mean")
    pc = build_mosaics(files, tmp_path / "clip", combine="clip", clip={"cache_dir": str(tmp_path / "cache"), "tile": 64})
    with asdf.open(pm["F146"]) as a, asdf.open(pc["F146"]) as b:
        dm, dc = np.asarray(a["data"]), np.asarray(b["data"])
        assert b["meta"]["combine"] == "clip" and b["meta"]["rejected_samples"] >= 1
        ok = np.isfinite(dm) & (np.asarray(b["nexp"]) >= 5)
        y, x = np.unravel_index(np.nanargmax(np.where(ok, dm, -np.inf)), dm.shape)
        assert dm[y, x] > 0.35 and abs(dc[y, x] - 0.2) < 0.05           # the outlier is gone in the clipped mosaic
        assert np.nanmedian(np.abs(dc - dm)[ok]) < 0.005
    assert not (tmp_path / "cache" / ".resampled_F146").exists()


def test_stripe_fit_uses_own_mask_not_the_deep_one():
    """A deep mask covering most of the detector must not starve the 1/f row fit (F146 frames: 66 %)."""
    rng = np.random.default_rng(9)
    n = 512
    img = 1.0 + rng.normal(0, 0.1, (n, n)) + rng.normal(0, 0.05, (n, 1))      # row stripes
    deep = np.zeros((n, n), bool)
    deep[:, 40:] = True                                                     # 92 % masked
    cfg = {"box_size": [128, 128], "filter_size": [3, 3], "method": "poly", "one_over_f_channels": 4}
    _, starved = background_subtract(img, cfg, extra_mask=deep)
    _, fixed = background_subtract(img, cfg, extra_mask=deep, stripe_mask=np.zeros((n, n), bool))
    rows = lambda a: np.std(np.median(a, axis=1))
    assert rows(fixed) < 0.7 * rows(starved)


def test_cold_pixels_optional_bit():
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, (300, 300))
    a[100, 100] = a[200, 50] = -40.0
    off, _ = artifacts.classify_detector_stack(a)
    assert not (off & artifacts.ART_COLD).any()
    amap, info = artifacts.classify_detector_stack(a, cfg={"cold_nsig": 8.0})
    cold = (amap & artifacts.ART_COLD) > 0
    assert cold[100, 100] and cold[200, 50] and info["cold_px"] == 2

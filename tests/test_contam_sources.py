"""Per-source contamination inputs (grism/contam_sources.py): total-flux normalisation, photometric / template spectra,
extended light (PSF wings + profile beyond the segment), sky-oriented Gaussian widths, own-model cancellation, and the
trace evaluated at the source for morphology kernels."""

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from romanxyz.grism import contam_sources as S
from romanxyz.grism import contamination as C
from romanxyz.grism import extract2d, trace
from romanxyz.grism.workflow import legacy_sed, uses_sources

NPIX, SENS, ZP = 500, 1.4e16, 26.435
X0, Y0 = 250.3, 260.7


class TiltedTrace(trace.TraceModel):
    name = "tilted"

    def curve(self, sca, x0, y0):
        dy = np.arange(-150.13, 150.0, 0.25)
        return trace.TraceCurve(dx=0.3 + 0.031 * dy, dy=dy, wave=1.5 + 0.00108 * dy)


class FieldTrace(trace.TraceModel):
    """A trace whose x offset varies across the detector (as Roman's: ~0.018 px per px)."""

    name = "field"

    def curve(self, sca, x0, y0):
        dy = np.arange(-150.13, 150.0, 0.25)
        return trace.TraceCurve(dx=-170.0 + 0.02 * (x0 + y0 - 500.0) + 0.031 * dy, dy=dy, wave=1.5 + 0.00108 * dy)


def _sens(sca, wave):
    return np.full(np.shape(wave), SENS)


def _wcs(roll=0.0, scale=0.11):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix = [10.0, 0.0], [NPIX / 2 + 0.5, NPIX / 2 + 0.5]
    t = np.deg2rad(roll)
    w.wcs.cd = (scale / 3600) * np.array([[-np.cos(t), np.sin(t)], [np.sin(t), np.cos(t)]])
    return w


# --------------------------------------------------------------------------- normalisation and spectra

def _phot_table(n=3, alpha=-1.0):
    """f_nu ~ lambda^-alpha... here a power law f_nu ~ (lambda / 1.5)^beta with beta = alpha, all bands."""

    t = Table({"ID": np.arange(1, n + 1), "kron_flux": np.full(n, 100.0), "kron_fluxerr": np.full(n, 1.0)})
    for b, p in S.BAND_PIVOT_UM.items():
        f = 10.0 * (p / 1.5) ** alpha
        t[f"f_tot_{b}"] = np.full(n, f)
        t[f"e_tot_{b}"] = np.full(n, 0.01 * f)
    return t


def test_total_normalisation_band_order_and_fallback():
    t = _phot_table()
    t["f_tot_F146"][1] = np.nan                    # falls back to F158
    t["f_tot_F146"][2] = np.nan
    for b in S.BAND_PIVOT_UM:
        t[f"f_tot_{b}"][2] = np.nan                # no total at all: the Kron flux
    mag, rel, band = S.normalisation(t, ZP, {"normalisation": "total", "norm_bands": ["F146", "F158"]})
    assert list(band) == ["F146", "F158", ""]
    assert mag[0] == pytest.approx(23.9 - 2.5 * np.log10(10.0 * (1.464 / 1.5) ** -1.0))
    assert mag[2] == pytest.approx(-2.5 * np.log10(100.0) + ZP)
    assert rel[0] == pytest.approx(0.01)
    kmag, _, kb = S.normalisation(t, ZP, {"normalisation": "kron"})
    assert np.allclose(kmag, -2.5 * np.log10(100.0) + ZP) and set(kb) == {""}


def test_photometric_seds_follow_the_colours_and_skip_f146():
    t = _phot_table(alpha=1.5)
    t["f_tot_F146"] = 1e6                          # an absurd F146 must not change the shape
    mult, err, ok = S.photometric_seds(t, list(S.COLOUR_BANDS), np.array(["F158"] * 3))
    assert ok.all()
    assert S.band_mean(mult[0], "F158") == pytest.approx(1.0, rel=1e-6)
    j1, j2 = np.argmin(np.abs(S.WAVE_GRID_UM - 1.06)), np.argmin(np.abs(S.WAVE_GRID_UM - 1.842))
    assert mult[0, j2] / mult[0, j1] == pytest.approx((1.842 / 1.06) ** 1.5, rel=0.03)
    assert err[0] == pytest.approx(np.hypot(0.01, 0.08), rel=1e-3)


def _write_templates(tmp_path):
    """Two templates (f_lambda): flat f_nu and a red one, plus an emission line that must be filtered out."""

    w = np.linspace(500, 50000, 20000)                   # A
    flat = 1.0 / w ** 2
    red = (w / 10000.0) ** 2.0 / w ** 2
    red = red + 50 * red.max() * np.exp(-0.5 * ((w - 6563) / 3.0) ** 2)     # a strong narrow line
    for k, f in enumerate((flat, red)):
        fits.BinTableHDU(Table({"wave": w, "flux": f})).writeto(tmp_path / f"t{k}.fits")
    return tmp_path


def test_template_seds_pick_the_right_template_without_lines(tmp_path):
    tpl = S.load_templates(_write_templates(tmp_path))
    z = 1.2
    t = _phot_table(n=1, alpha=2.0)                       # f_nu ~ lambda^2: the red template at any z
    mult, err, ok = S.template_seds(t, np.array([z]), list(S.COLOUR_BANDS), np.array(["F146"]), tpl)
    assert ok[0]
    j1, j2 = np.argmin(np.abs(S.WAVE_GRID_UM - 1.0)), np.argmin(np.abs(S.WAVE_GRID_UM - 1.8))
    assert mult[0, j2] / mult[0, j1] == pytest.approx(1.8 ** 2, rel=0.03)
    jl = np.argmin(np.abs(S.WAVE_GRID_UM - 0.6563 * (1 + z)))     # the line at 1.444 um is gone
    assert mult[0, jl] == pytest.approx(np.sqrt(mult[0, jl - 1] * mult[0, jl + 1]), rel=0.03)
    assert err[0] < 0.1


# --------------------------------------------------------------------------- extended light

def test_radial_psf_is_normalised():
    psf = S.RadialPSF()
    assert psf.ee(60.0) == pytest.approx(1.0, abs=0.01)
    assert 0.08 < psf.r50() < 0.2
    img = psf.image(100, 0.1075, 0.3, -0.2, oversample=3)
    assert img.sum() == pytest.approx(psf.ee(100 * 0.1075), abs=0.01)


def _galaxy_thumb(re_px=3.0, n=1.0, q=0.6, theta=0.4, ps=0.1075, seg_r=6.0, point=False):
    """A PSF-convolved Sersic galaxy (unit flux) on a mosaic-like grid and its segmentation-masked cut-out."""

    psf = S.RadialPSF()
    half = 120
    full = S._model(psf, ps, 0.0 if point else re_px, 0.0 if point else n, q, theta, half, 0.2, -0.3)
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    seg = np.hypot(xx - 0.2, yy + 0.3) <= seg_r
    cut = np.where(seg, full, 0.0)
    k = np.where(seg.any(axis=0))[0]
    sl = np.s_[k.min():k.max() + 1, k.min():k.max() + 1]
    jac = np.array([-ps, 0.0, 0.0, ps])
    th = {"img": cut[sl], "bx": 1000.0 + k.min(), "by": 2000.0 + k.min(), "xc": 1000.0 + half + 0.2, "yc": 2000.0 + half - 0.3, "jac": jac}
    return th, full, seg


@pytest.mark.parametrize("point", [True, False])
def test_extended_thumbnail_recovers_the_light_beyond_the_segment(point):
    psf = S.RadialPSF()
    th, full, seg = _galaxy_thumb(point=point)
    r50 = 1.25 if point else 3.0 * np.sqrt(0.6) * 1.15            # observed half-light radius (px), roughly
    row = {"a": 1.0 if point else 3.0, "b": 1.0 if point else 1.8, "theta": 0.4, "flux_radius": r50}
    e = S.fit_extended(th, row, 18.0, psf, {"sersic_n": [1.0, 4.0], "point_re_px": 0.3, "r_max_arcsec": 12.0, "wing_floor_ujy": 0.005})
    assert e is not None and (e[0] == 0.0) == point
    if not point:
        assert e[0] == 1.0                                          # the exponential, not n = 4
    ext = S.extended_thumbnail(th, e, psf)
    true_out = 1.0 - full[seg].sum() / full.sum()
    assert S.outer_fraction(th, ext) == pytest.approx(true_out, rel=0.25)
    # the core is untouched; the kernel still sits on the source
    K, ox, oy = C.morphology_kernel(ext, th["jac"])
    jj, ii = np.unravel_index(np.argmax(K), K.shape)
    assert abs(ox + ii) <= 1 and abs(oy + jj) <= 1


def test_outer_radius_grows_with_flux():
    psf = S.RadialPSF()
    r = [S.outer_radius(f, psf, 0.1075, 0.0, 1.0, 0.005, 120) for f in (2.0, 20.0, 2000.0)]
    assert r[0] < r[1] < r[2] <= 121


# --------------------------------------------------------------------------- orientation

def test_cross_sigma_frame_uses_the_sky_orientation():
    w = _wcs(0.0)
    jac = extract2d.local_jacobians(w.to_header(), [X0], [Y0])
    # north up, east left frame: a major axis along E-W (PA 90) lies along x
    s_ew = C.cross_sigma_frame(4.0, 1.0, 90.0, jac, 0.11, floor=0.0)
    s_ns = C.cross_sigma_frame(4.0, 1.0, 0.0, jac, 0.11, floor=0.0)
    assert float(s_ew) == pytest.approx(4.0, rel=1e-3) and float(s_ns) == pytest.approx(1.0, rel=1e-3)
    # a frame rotated by 90 deg swaps them
    jr = extract2d.local_jacobians(_wcs(90.0).to_header(), [X0], [Y0])
    assert float(C.cross_sigma_frame(4.0, 1.0, 90.0, jr, 0.11, floor=0.0)) == pytest.approx(1.0, rel=1e-3)
    # catalogue pixels of another size: the sigma is converted to frame pixels
    assert float(C.cross_sigma_frame(4.0, 1.0, 90.0, jac, 0.055, floor=0.0)) == pytest.approx(2.0, rel=1e-3)


# --------------------------------------------------------------------------- full model + own-model cancellation

def _catalog(ra, dec, theta_sky=30.0):
    t = Table({"ID": [7, 8], "RA": [ra, ra + 3e-4], "DEC": [dec, dec - 2e-4], "kron_flux": [2000.0, 50.0],
               "kron_fluxerr": [40.0, 2.0], "a": [2.0, 3.0], "b": [1.0, 1.0], "theta": [0.6, 0.0], "theta_sky": [theta_sky, 60.0],
               "snr": [200.0, 30.0], "flux_radius": [2.0, 2.5]})
    for b, p in S.BAND_PIVOT_UM.items():
        t[f"f_tot_{b}"] = [30.0 * (p / 1.5) ** 1.0, 0.8 * (p / 1.5) ** -0.5]
        t[f"e_tot_{b}"] = [0.3, 0.05]
    return t


def test_own_model_cancels_with_sources(tmp_path):
    gw = _wcs(0.0)
    ra, dec = (float(v) for v in gw.pixel_to_world_values(X0, Y0))
    th, _, _ = _galaxy_thumb(re_px=2.0, ps=0.11)
    xd, yd = (float(v) for v in gw.world_to_pixel_values(ra, dec))
    th = {**th, "bx": th["bx"] - th["xc"] + xd, "by": th["by"] - th["yc"] + yd, "xc": xd, "yc": yd,
          "jac": extract2d.local_jacobians(gw.to_header(), xd, yd)[0]}
    cat = _catalog(ra, dec)
    cfg = {"normalisation": "total", "sed": {"mode": "photometry"},
           "extended": {"enabled": True, "mag_limit": 23.0, "wing_floor_ujy": 0.05, "r_max_arcsec": 4.0}}
    src = S.build_sources(cat, cfg, ZP, {7: th})
    assert src.meta["n_extended"] == 1 and src.meta["n_kind"]["photometry"] == 2 and src.meta["theta_sky"]
    path = src.save(tmp_path / "contam_sources")
    src = S.ContamSources.load(path)
    tm = TiltedTrace(wave_range=(1.36, 1.64))
    res = C.build_contamination(gw.to_header(), 1, cat, tm, _sens, shape=(NPIX, NPIX), thumbnails={7: th}, sources=src)
    sp = res["spectra"]
    assert bool(sp["ext"][0]) and bool(sp["morph"][0]) and not bool(sp["morph"][1]) and list(sp["sedk"]) == [2, 2]
    spath = tmp_path / "s_contam_spectra.ecsv"
    sp.write(spath, format="ascii.ecsv")
    data = {"header": gw.to_header(), "spectra": extract2d.read_contam_spectra(spath)}
    model = res["model"].astype(float)
    for k, (sid, thumbs) in enumerate(((7, {7: th}), (8, {}))):
        row = {c: (cat[c][k].item() if hasattr(cat[c][k], "item") else cat[c][k]) for c in cat.colnames}
        x, y = (float(v) for v in gw.world_to_pixel_values(float(cat["RA"][k]), float(cat["DEC"][k])))
        m, e2 = extract2d.own_source_model(sid, row, {"x0": x, "y0": y, "sca": 1}, data, trace_model=tm, sens=_sens,
                                           thumbs=thumbs, zeropoint=ZP, sources=src)
        C.add_local(model, *m, scale=-1.0)
        assert e2 == pytest.approx(float(sp["eps2"][k]))
    assert np.abs(model).max() < 1e-4 * np.abs(res["model"]).max()
    # a source the step did not model has no own model
    m, _ = extract2d.own_source_model(99, {"kron_flux": 10.0}, {"x0": X0, "y0": Y0, "sca": 1}, data, trace_model=tm,
                                      sens=_sens, thumbs={}, zeropoint=ZP, sources=src)
    assert m is None


def test_spectrum_multiplier_scales_the_counts():
    tm = TiltedTrace(wave_range=(1.36, 1.64))
    flat = C.source_model(tm, _sens, 1, X0, Y0, 20.0, sigma=1.0)
    sed = np.full(S.WAVE_GRID_UM.size, 2.0)
    two = C.source_model(tm, _sens, 1, X0, Y0, 20.0, sigma=1.0, sed=sed)
    assert two[2].sum() == pytest.approx(2.0 * flat[2].sum(), rel=1e-9)


def test_kernel_dispersed_with_the_source_trace():
    """A large morphology kernel on a field-dependent trace: dispersed with the trace at the source (not at the
    kernel's corner), the model's centroid across the dispersion is that of a point source at the same place."""

    tm = FieldTrace(wave_range=(1.36, 1.64))
    n = 121
    K = np.zeros((n, n))
    K[60, 60] = 1.0                                      # all light at the source, in a big box
    kern = (K, -60.0, -60.0)
    x0, y0 = X0 + 0.3, Y0 - 0.2
    pt = C.source_model(tm, _sens, 1, x0, y0, 20.0, sigma=0.65, half=6)
    kk = C.source_model(tm, _sens, 1, x0, y0, 20.0, kernel=kern)

    def xcen(m):
        r0, c0, loc = m
        cols = c0 + np.arange(loc.shape[1])
        return float((loc.sum(axis=0) * cols).sum() / loc.sum())

    assert xcen(kk) == pytest.approx(xcen(pt), abs=0.05)


def test_workflow_switches():
    assert not uses_sources({"sed": {"enabled": True}})
    assert uses_sources({"normalisation": "total"}) and uses_sources({"extended": {"enabled": True}})
    assert uses_sources({"sed": {"mode": "template"}})
    assert legacy_sed({"enabled": True})["enabled"] and not legacy_sed({"mode": "template"})["enabled"]
    assert legacy_sed({"mode": "colours"})["enabled"]

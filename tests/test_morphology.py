"""grizli-style contamination model: dispersed direct-image cutouts, spectrum refinement, exact own-model cancellation."""

import numpy as np
import pytest
from astropy.table import Table
from astropy.wcs import WCS

from romanxyz.grism import contamination as C
from romanxyz.grism import extract2d, trace

NPIX, SENS, ZP = 500, 1.4e16, 26.435
X0, Y0 = 250.3, 260.7


class TiltedTrace(trace.TraceModel):
    name = "tilted"

    def curve(self, sca, x0, y0):
        dy = np.arange(-150.13, 150.0, 0.25)      # start off an integer row (no ties at the trace ends)
        return trace.TraceCurve(dx=0.3 + 0.031 * dy, dy=dy, wave=1.5 + 0.00108 * dy)


def _sens(sca, wave):
    return np.full(np.shape(wave), SENS)


def _wcs(roll=0.0):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix = [10.0, 0.0], [NPIX / 2 + 0.5, NPIX / 2 + 0.5]
    t = np.deg2rad(roll)
    w.wcs.cd = (0.11 / 3600) * np.array([[-np.cos(t), np.sin(t)], [np.sin(t), np.cos(t)]])
    return w


def _galaxy(n=17):
    """An elongated, asymmetric galaxy cutout (the 'direct image'), unit sum."""

    yy, xx = np.mgrid[:n, :n] - (n - 1) / 2
    u, v = xx * np.cos(0.6) + yy * np.sin(0.6), -xx * np.sin(0.6) + yy * np.cos(0.6)
    img = np.exp(-0.5 * ((u / 3.0) ** 2 + (v / 1.0) ** 2)) + 0.4 * np.exp(-0.5 * (((xx - 3) / 1.0) ** 2 + ((yy + 2) / 1.0) ** 2))
    return img / img.sum()


def _thumb(direct_wcs, ra, dec, img):
    xd, yd = (float(v) for v in direct_wcs.world_to_pixel_values(ra, dec))
    n = img.shape[0]
    jac = extract2d.local_jacobians(direct_wcs.to_header(), xd, yd)[0]
    return {"img": img, "bx": round(xd) - (n - 1) // 2, "by": round(yd) - (n - 1) // 2, "xc": xd, "yc": yd, "jac": jac}


def _truth_frame(grism_wcs, direct_wcs, th, mag, spec=lambda w: np.ones_like(w)):
    """Independent forward model: every cutout pixel's own trace, placed through the two WCSs."""

    tm = TiltedTrace(wave_range=(1.3, 1.7))
    frame = np.zeros((NPIX, NPIX))
    ny, nx = th["img"].shape
    for j in range(ny):
        for i in range(nx):
            w_pix = th["img"][j, i]
            if w_pix <= 0:
                continue
            ra, dec = direct_wcs.pixel_to_world_values(th["bx"] + i, th["by"] + j)
            xg, yg = (float(v) for v in grism_wcs.world_to_pixel_values(ra, dec))
            dxs, dys, wavs = tm.trace(1, xg, yg)
            counts = C.flat_fnu_flambda(mag, wavs) * SENS * np.abs(np.gradient(wavs)) * 1e4 * spec(wavs) * w_pix
            xs = xg + dxs
            fl = np.floor(xs).astype(int)
            f = xs - fl
            rows = np.rint(yg + dys).astype(int)
            np.add.at(frame, (rows, fl), counts * (1 - f))
            np.add.at(frame, (rows, fl + 1), counts * f)
    return frame


def _catalog(ra, dec, flux=2000.0):
    return Table({"ID": [7], "RA": [ra], "DEC": [dec], "kron_flux": [flux], "kron_fluxerr": [flux * 0.02], "a": [2.0], "b": [1.0],
                  "theta": [0.6], "snr": [200.0]})


@pytest.mark.parametrize("roll", [0.0, 40.0])
def test_dispersed_cutout_matches_pixel_by_pixel_model(roll):
    gw, dw = _wcs(0.0), _wcs(roll)
    ra, dec = (float(v) for v in gw.pixel_to_world_values(X0, Y0))
    th = _thumb(dw, ra, dec, _galaxy())
    mag = -2.5 * np.log10(2000.0) + ZP
    truth = _truth_frame(gw, dw, th, mag)
    tm = TiltedTrace(wave_range=(1.3, 1.7))
    cat = _catalog(ra, dec)
    morph = C.build_contamination(gw.to_header(), 1, cat, tm, _sens, shape=(NPIX, NPIX), thumbnails={7: th})
    gauss = C.build_contamination(gw.to_header(), 1, cat, tm, _sens, shape=(NPIX, NPIX))
    assert bool(morph["spectra"]["morph"][0]) and not bool(gauss["spectra"]["morph"][0])
    assert morph["model"].sum() == pytest.approx(truth.sum(), rel=1e-3)
    err_m = np.abs(morph["model"] - truth).sum() / truth.sum()
    err_g = np.abs(gauss["model"] - truth).sum() / truth.sum()
    assert err_m < (1e-4 if roll == 0 else 0.15) and err_m < 0.5 * err_g


def test_refinement_recovers_a_sloped_spectrum():
    gw = _wcs(0.0)
    ra, dec = (float(v) for v in gw.pixel_to_world_values(X0, Y0))
    th = _thumb(gw, ra, dec, _galaxy())
    mag = -2.5 * np.log10(2000.0) + ZP
    slope = lambda w: 1.0 + 0.6 * (w - 1.45) / 0.5  # noqa: E731
    rng = np.random.default_rng(0)
    truth = _truth_frame(gw, gw, th, mag, spec=slope)
    sci = truth + rng.normal(0.0, 0.02, truth.shape)
    tm = TiltedTrace(wave_range=(1.3, 1.7))
    res = C.build_contamination(gw.to_header(), 1, _catalog(ra, dec), tm, _sens, shape=(NPIX, NPIX), thumbnails={7: th},
                                refine={"enabled": True, "mag_limit": 30, "poly_order": 1}, sci=sci, err=np.full(sci.shape, 0.02))
    row = res["spectra"][0]
    assert bool(row["refined"]) and row["c0"] == pytest.approx(1.0, abs=0.01) and row["c1"] == pytest.approx(0.6, abs=0.02)
    assert np.abs(res["model"] - truth).sum() / truth.sum() < 0.01
    assert row["eps2"] < 0.2 ** 2


def test_own_model_cancels_in_the_cutout(tmp_path):
    """The extraction rebuilds the source's own model exactly as the contamination step did."""

    gw = _wcs(0.0)
    ra, dec = (float(v) for v in gw.pixel_to_world_values(X0, Y0))
    th = _thumb(gw, ra, dec, _galaxy())
    tm = TiltedTrace(wave_range=(1.36, 1.64))
    cat = _catalog(ra, dec)
    res = C.build_contamination(gw.to_header(), 1, cat, tm, _sens, shape=(NPIX, NPIX), thumbnails={7: th},
                                refine={"enabled": True, "mag_limit": 30, "poly_order": 1},
                                sci=_truth_frame(gw, gw, th, -2.5 * np.log10(2000.0) + ZP, spec=lambda w: 1 + 0.5 * (w - 1.45)),
                                err=np.full((NPIX, NPIX), 0.02))
    path = tmp_path / "s_contam_spectra.ecsv"
    res["spectra"].write(path, format="ascii.ecsv")
    data = {"header": gw.to_header(), "spectra": extract2d.read_contam_spectra(path)}
    dxs, dys, wavs = tm.trace(1, X0, Y0)
    hd = extract2d.extract_2d_spec(np.zeros((NPIX, NPIX)), (1.36, 1.64), X0, Y0, dxs, dys, wavs, np.ones((NPIX, NPIX)),
                                   np.zeros((NPIX, NPIX), np.int32), aper=10, npix=NPIX, img_contam=res["model"])
    row = {k: (cat[k][0].item() if hasattr(cat[k][0], "item") else cat[k][0]) for k in cat.colnames}
    frame = {"x0": X0, "y0": Y0, "sca": 1}
    m, _ = extract2d.own_source_model(7, row, frame, data, trace_model=tm, sens=_sens, thumbs={7: th}, zeropoint=ZP, sed_uncertainty=0.2)
    from romanxyz.grism.contamination import rectify_local

    own = rectify_local(*m, hd["WAVE"].data, hd["CONTAM2D"].data.shape[0])
    resid = hd["CONTAM2D"].data - own.T
    assert np.abs(resid).max() < 1e-5 * hd["CONTAM2D"].data.max()

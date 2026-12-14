"""Next-round extraction checks (items 1, 7, 8, 9): stack line mask + in-painting, single-detector and contamination-blob
line checks, line-continuum centroid, zeroth-order map / footprint / external sources."""

import copy

import numpy as np
from astropy.io import fits
from astropy.table import Table

from romanxyz.grism import linevet
from romanxyz.grism.extract2d import filter_line2d, source_line_mask
from romanxyz.grism.line_search import LINES

CFG = dict(l_box=25, l_mask=5, long_box=150, short_box=51, line_mask_sigma=2.0, line_mask_width=7, line_mask_grow=10,
           line_mask_rows=4, decontaminate=True)
PROF = np.exp(-0.5 * (np.arange(21) - 10) ** 2 / 1.3 ** 2)
PROF /= PROF.sum()


def _exposures(z=1.3, fwhm_A=50.0, amp=16.0, nexp=30, seed=1, o3=3.0, hb=0.2, noise=0.25):
    rng = np.random.default_rng(seed)
    lines = {"Halpha": amp, "[NII]6585": 0.3 * amp, "[OIII]5008": o3 * amp, "[OIII]4960": o3 * amp / 2.98, "Hbeta": hb * o3 * amp}
    sig = np.hypot(fwhm_A, 21.7) / 2.355
    out = []
    for _ in range(nexp):
        w = 9700 + rng.uniform(0, 11) + 10.8 * np.arange(900)
        s1 = 0.6 * (1 + 0.3 * (w - 14000) / 5000)
        for n, f in lines.items():
            s1 = s1 + f * 10.8 * np.exp(-0.5 * ((w - LINES[n] * (1 + z)) / sig) ** 2) / (sig * np.sqrt(2 * np.pi))
        S = PROF[:, None] * s1[None, :] + rng.normal(0, noise, (21, w.size))
        out.append(fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(S.astype(np.float32), name="SPEC2D"),
                                 fits.ImageHDU(np.full(S.shape, 1 / noise ** 2, np.float32), name="WHT2D"),
                                 fits.ImageHDU(S.astype(np.float32), name="LINE2D"),
                                 fits.ImageHDU(np.zeros(S.shape, np.float32), name="CONTAM2D"),
                                 fits.BinTableHDU(Table({"wavelength": w / 1e4}), name="WAVE")]))
    return out


def _window(hs, lam, hw, truth_cont=False):
    tot = []
    for h in hs:
        w = h["WAVE"].data["wavelength"] * 1e4
        L = h["SPEC2D"].data - PROF[:, None] * (0.6 * (1 + 0.3 * (w - 14000) / 5000))[None, :] if truth_cont else h["LINE2D"].data
        tot.append(L[7:14, np.abs(w - lam) < hw].sum())
    return float(np.mean(tot))


def test_inpaint_runs_skips_masked_neighbours():
    y = np.full(60, 1.0)
    y[20:25] += 5.0            # a line ...
    y[27:32] += 9.0            # ... and a stronger one 2 samples to its right
    m = np.zeros(60, bool)
    m[20:25] = m[27:32] = True
    out = linevet.inpaint_runs(y, m, nside=5)
    assert np.allclose(out[20:25], 1.0) and np.allclose(out[27:32], 1.0)
    assert np.allclose(linevet.inpaint_runs(np.c_[y, 2 * y], m)[:, 1][20:25], 2.0)
    ramp = 0.1 * np.arange(60.0)                    # a straight continuum is reproduced exactly
    assert np.allclose(linevet.inpaint_runs(ramp + 5.0 * m, m, nside=10), ramp)


def test_stack_mask_restores_line_fluxes():
    z, fw = 1.3, 50.0
    hs = _exposures(z, fw)
    old = [copy.deepcopy(h) for h in hs]
    for h in old:
        filter_line2d(h, CFG)
    lm = source_line_mask(hs, CFG)
    assert 0 < lm["frac"] < 0.4 and any(d["kind"] == "det" for d in lm["lines"])
    new = [copy.deepcopy(h) for h in hs]
    for h in new:
        filter_line2d(h, CFG, lm["intervals"])
    hw = 1.5 * np.hypot(fw, 21.7)
    for name, old_max in (("Halpha", 0.95), ("[OIII]5008", 0.95), ("Hbeta", 0.8)):
        lam = LINES[name] * (1 + z)
        ref = _window(hs, lam, hw, truth_cont=True)
        r_old, r_new = _window(old, lam, hw) / ref, _window(new, lam, hw) / ref
        assert r_old < old_max, (name, r_old)
        assert abs(r_new - 1.0) < 0.06, (name, r_new)


def test_stack_mask_leaves_line_free_spectra_alone():
    hs = _exposures(amp=0.0, o3=0.0)
    lm = source_line_mask(hs, CFG)
    assert lm["frac"] < 0.05


def test_redshift_table_masks_every_line(tmp_path):
    Table({"ID": [5, 5, 6], "z_best": [1.3, 1.5, np.nan]}).write(tmp_path / "z.ecsv", format="ascii.ecsv")
    zs = linevet.load_redshift_tables(str(tmp_path / "z.ecsv"))
    assert zs == {5: [1.3, 1.5]}
    hs = _exposures(amp=0.0, o3=0.0)
    cols = [linevet.exposure_columns(h) for h in hs]
    lm = linevet.stack_line_mask(cols, CFG, redshifts=[1.3])
    hb = LINES["Hbeta"] * 2.3
    assert any(lo <= hb <= hi for lo, hi in lm["intervals"])


def _vet_exposures(scas, line_on, blob_on=(), amp=3.0, seed=2, n=700):
    rng = np.random.default_rng(seed)
    exps = []
    for k, sca in enumerate(scas):
        w = 12000 + 10.8 * np.arange(n) + rng.uniform(0, 5)
        L = rng.normal(0, 0.2, (21, n))
        C = np.zeros((21, n))
        j = int(np.argmin(np.abs(w - 14000)))
        if sca in line_on:
            L[8:13, j - 2:j + 3] += amp / 25
        if sca in blob_on:
            C[8:13, j - 1:j + 2] += amp / 10                  # a compact (zeroth-order-like) model peak
        C[:, :] += 0.5 * (w > 14600)[None, :]                 # a smooth first-order trace edge elsewhere
        exps.append({"wave_A": w, "L": L, "var": np.full(L.shape, 0.04), "C": C, "sca": sca})
    return exps


def test_single_sca_and_blob_flags():
    scas = [12, 12, 12, 9, 9, 9, 15, 15, 15]
    bad = linevet.line_checks(_vet_exposures(scas, line_on={12}, blob_on={12}, amp=6.0), [{"center_A": 14000.0, "fwhm_A": 22.0}])[0]
    assert bad["single_sca"] and bad["sca_check"] == "single" and bad["sca_best"] == 12 and bad["sca_n"] == 3
    assert bad["contam_blob"] and bad["blob_n"] >= 2
    good = linevet.line_checks(_vet_exposures(scas, line_on={12, 9, 15}), [{"center_A": 14000.0, "fwhm_A": 22.0}])[0]
    assert not good["single_sca"] and good["sca_check"] == "ok" and not good["contam_blob"]
    one = linevet.line_checks(_vet_exposures([4, 4, 4], line_on={4}), [{"center_A": 14000.0, "fwhm_A": 22.0}])[0]
    assert one["sca_check"] == "n/a" and not one["single_sca"]


def test_linechk_table_round_trip():
    rows = [{"center_A": 14000.0, "snr_stack": 9.0, "kind": "det", "sca_n": 3, "sca_best": 12, "single_sca": True,
             "sca_check": "single", "contam_blob": True, "blob_n": 3, "blob_tested": 3},
            {"center_A": 11200.0, "snr_stack": np.nan, "kind": "partner"}]
    h = fits.HDUList([fits.PrimaryHDU(), linevet.linechk_hdu(rows, {"intervals": [(13950.0, 14050.0)], "frac": 0.01})])
    back = linevet.read_linechk(h)
    assert len(back) == 2 and back[0]["single_sca"] and back[1]["sca_n"] == -1
    assert linevet.match_linechk(back, 14010.0, 30.0)["sca_best"] == 12
    assert linevet.match_linechk(back, 11200.0, 30.0) is None            # partner windows are not lines
    assert h["LINECHK"].header["LMASKN"] == 1


def _coadd_product(line_row_offset, n=400):
    rng = np.random.default_rng(4)
    y = np.arange(21) - 10
    cont = np.exp(-0.5 * (y / 1.3) ** 2)[:, None] * np.ones(n)[None, :] * 2.0
    line = np.zeros((21, n))
    line[:, 195:206] = 3.0 * np.exp(-0.5 * ((y - line_row_offset) / 1.3) ** 2)[:, None]
    D = cont + line + rng.normal(0, 0.05, (21, n))
    L = line + rng.normal(0, 0.05, (21, n))
    hd = fits.Header({"wave_1": 1.3, "d_wave": 0.001})
    return fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(D.astype(np.float32), header=hd, name="SPEC2D"),
                         fits.ImageHDU(np.full(D.shape, 400.0, np.float32), header=hd, name="WHT2D"),
                         fits.ImageHDU(L.astype(np.float32), header=hd, name="LINE2D"),
                         fits.ImageHDU(np.zeros(D.shape, np.float32), header=hd, name="CONTAM2D"),
                         fits.ImageHDU(D.astype(np.float32), header=hd, name="DECONTAM2D")])


def test_line_continuum_centroid_flags_offset_lines():
    from romanxyz.grism.line_search import line_cont_offset, line_trace_alignment

    centre = (1.3 + 200 * 0.001) * 1e4
    on = line_trace_alignment(_coadd_product(0.0), centre, 60.0, src=(0.0, 1.3))
    off = line_trace_alignment(_coadd_product(4.0), centre, 60.0, src=(0.0, 1.3))
    assert abs(on["line_cont_dy_pix"]) < 0.3 and abs(on["cont_dy_pix"]) < 0.3
    assert abs(off["line_cont_dy_pix"] - 4.0) < 0.4
    assert not line_cont_offset(on["line_cont_dy_pix"], on["line_cont_dy_err"], on["line_edge_frac"])
    assert line_cont_offset(off["line_cont_dy_pix"], off["line_cont_dy_err"], off["line_edge_frac"])
    edge = line_trace_alignment(_coadd_product(9.0), centre, 60.0, src=(0.0, 1.3))
    assert edge["line_edge_frac"] > 0.3 and line_cont_offset(np.nan, np.nan, edge["line_edge_frac"])


def test_order0_map_inverse_and_footprint():
    from romanxyz.grism import order0

    dx = np.full((order0.GX.size, order0.GY.size), 25.0) + 0.002 * order0.GX[:, None]
    dy = np.full_like(dx, -1450.0) + 0.001 * order0.GY[None, :]
    m = order0.Order0Map({7: (dx, dy)}, {"f.fits": (1.5, -2.0)}, {"f.fits": 7})
    x0, y0 = np.array([100.0, 3000.0, -300.0]), np.array([4500.0, 2000.0, 5200.0])
    xs, ys = m.forward(7, x0, y0, "f.fits")
    xc, yc = m.inverse(7, xs, ys, "f.fits")
    assert np.allclose(xc, x0, atol=0.01) and np.allclose(yc, y0, atol=0.01)
    import pickle

    assert pickle.loads(pickle.dumps(m)).scas == {"f.fits": 7}
    sq = np.array([[10.0, 20.0], [10.01, 20.0], [10.01, 20.01], [10.0, 20.01]])
    inside = order0.covered([10.005, 10.005, 10.02], [20.005, 20.00002, 20.005], [sq], inset_arcsec=1.0)
    assert inside.tolist() == [True, False, False]


def test_external_sources_from_a_table(tmp_path):
    from romanxyz.grism import order0

    Table({"ra": [10.0, 10.1, 10.2], "dec": [20.0, 20.0, 20.0], "mag_ab": [15.0, 16.0, 25.0]}).write(tmp_path / "x.fits")
    ext = order0.external_sources([10.0, 10.05], [20.0, 20.0], [15.1, 18.0], table=str(tmp_path / "x.fits"))
    assert ext["ra"].tolist() == [10.1] and ext["src"].tolist() == [3]      # in the catalogue / too faint: not added

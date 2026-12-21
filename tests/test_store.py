"""Run stores (romanxyz.grism.store): Zarr 2-D products and Parquet 1-D spectra read through the legacy paths, the
per-exposure plane selection, float16 exposure planes, the exporter; worker thread limits."""

import os

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from romanxyz.grism import extract2d, spec2d, store
from romanxyz.grism.config import build_grism_config
from romanxyz.grism.extract1d import read_1d_spectrum
from romanxyz.grism.line_search import scattered_light_flags
from romanxyz.post import emitters as sel
from romanxyz.products.emitters import exposure_line_flux

from test_spec2d import _product


def _readers(path, w):
    with spec2d.open_2d(path) as h:
        n = extract2d.frame_count(h)
        hdrs = [extract2d.frame_header(h, k)["DATAPATH"] for k in range(n)]
        coadd = np.asarray(h["SPEC2D"].data)
        stats = Table(h["STATS"].data)
        ex = exposure_line_flux(h, float(w))
        line2 = extract2d.frame_hdu(h, "LINE2D", 2)
        line2 = None if line2 is None else np.asarray(line2.data)
        aligns = sorted(x.name for x in h if x.name.startswith(("ALIGN", "DIRECT")))
    return {"n": n, "hdrs": hdrs, "coadd": coadd, "stats": stats, "ex": ex, "line2": line2, "aligns": aligns,
            "scat": scattered_light_flags(path, [float(w), 5000.0]), "snr": sel.exposure_snr(path, float(w))}


@pytest.mark.parametrize("flux_radius,inner", [(3.0, 1 << 20), (0.5, 1 << 20), (3.0, 4000)])
def test_zarr_store_matches_fits(tmp_path, monkeypatch, flux_radius, inner):
    monkeypatch.setattr(store, "INNER_CHUNK_BYTES", inner)          # 4000: many inner chunks per shard
    comb = _product(flux_radius)
    w = float(np.asarray(comb["WAVE-0"].data["wavelength"], float)[len(comb["WAVE-0"].data) // 2] * 1e4)
    ref = tmp_path / "fits" / "spec_2d_g_GRISM_ID1_comb.fits"
    ref.parent.mkdir()
    spec2d.write_2d_product(comb, ref)

    d = tmp_path / "zarr"
    d.mkdir()
    store.init_store(d / store.STORE_2D, "g")
    wr = store.BlockWriter(d / store.STORE_2D, "t0")
    wr.add(1, comb)
    wr.add(2, comb, keep_exposures=False)
    wr.flush()
    store.write_index(d / store.STORE_2D)
    p1, p2 = d / "spec_2d_g_GRISM_ID1_comb.fits", d / "spec_2d_g_GRISM_ID2_comb.fits"
    assert not p1.exists() and store.exists_2d(p1) and store.exists_2d(p2) and not store.exists_2d(d / "spec_2d_g_GRISM_ID3_comb.fits")
    assert sorted(p.name for p in store.list_2d(d)) == [p1.name, p2.name]
    assert len(os.listdir(d / store.STORE_2D / "blocks")) == 1

    a, b, c = _readers(ref, w), _readers(p1, w), _readers(p2, w)
    for r in (b, c):                       # coadds, exposure table/traces and line-search checks: identical
        assert r["n"] == a["n"] == 3 and r["hdrs"] == a["hdrs"] and r["aligns"] == a["aligns"]
        assert np.array_equal(r["coadd"], a["coadd"], equal_nan=True) and r["coadd"].dtype.kind == "f" and r["coadd"].dtype.itemsize == 4
        assert all(np.array_equal(r["stats"][k], a["stats"][k]) for k in a["stats"].colnames if a["stats"][k].dtype.kind != "f")
        assert r["scat"] == a["scat"]
    assert np.allclose(b["ex"], a["ex"]) and np.array_equal(b["line2"], a["line2"], equal_nan=True)
    assert np.allclose(np.asarray(b["snr"], float), np.asarray(a["snr"], float), equal_nan=True)
    # without the per-exposure planes: the readers find none and carry on
    assert c["line2"] is None and c["ex"] == [] and c["snr"] == [] or all(np.isnan(np.asarray(c["snr"], float)).ravel())

    # exporter: the legacy v2 files, equal to the FITS written directly
    g = tmp_path / "grp"
    (g / "grism").mkdir(parents=True)
    os.rename(d, g / "grism" / "extract2d")
    n = store.export_objects(g, ids=[1])
    assert n["spec2d"] == 1
    e1 = g / "grism" / "extract2d" / p1.name
    assert e1.exists() and spec2d.sidecar_path(e1).exists()
    o1 = tmp_path / "v1out"
    assert store.export_objects(g, ids=[1, 2], out_dir=o1, version=1)["spec2d"] == 2
    with fits.open(o1 / "extract2d" / p1.name) as x1, fits.open(o1 / "extract2d" / p2.name) as x2:   # portal format
        assert [x.name for x in x1] == [x.name for x in spec2d.to_v1(ref)]
        assert "LINE2D-0" not in x2 and "WAVE-0" in x2 and "SPEC2D" in x2
    v1a, v1b = spec2d.to_v1(ref), spec2d.to_v1(e1)
    assert [x.name for x in v1a] == [x.name for x in v1b]
    for x, y in zip(v1a, v1b):
        if x.data is not None and not isinstance(x, fits.BinTableHDU):
            assert np.array_equal(np.asarray(x.data), np.asarray(y.data), equal_nan=True), x.name


def test_float16_exposure_planes_and_selection(tmp_path):
    comb = _product(3.0)
    d = tmp_path / "x"
    d.mkdir()
    store.init_store(d / store.STORE_2D, "g")
    wr = store.BlockWriter(d / store.STORE_2D, "t0", frame_plane_dtype="float16", float16_planes=store.FLOAT16_PLANES)
    wr.add(5, comb)
    wr.flush()
    with spec2d.open_2d(d / "spec_2d_g_GRISM_ID5_comb.fits") as h:
        s0 = np.asarray(h["SPEC2D-0"].data)
        w0 = np.asarray(h["WHT2D-0"].data)
        assert s0.dtype == comb["SPEC2D-0"].data.dtype and np.array_equal(w0, comb["WHT2D-0"].data, equal_nan=True)
        ref = np.asarray(comb["SPEC2D-0"].data, float)
        ok = np.isfinite(ref)
        assert np.allclose(s0[ok], ref[ok], rtol=1e-3, atol=1e-6) and np.array_equal(np.isfinite(s0), ok)
        assert np.array_equal(np.asarray(h["SPEC2D"].data), comb["SPEC2D"].data, equal_nan=True)   # coadd: float32

    cfg = build_grism_config({"extraction": {"frame_planes_max_mag": 24.0}})
    zp = 26.0
    assert extract2d.keep_frame_planes(1, {"kron_flux": 10 ** (-0.4 * (23.0 - zp))}, cfg, zp)
    assert not extract2d.keep_frame_planes(1, {"kron_flux": 10 ** (-0.4 * (25.0 - zp))}, cfg, zp)
    assert extract2d.keep_frame_planes(7, {"kron_flux": 10 ** (-0.4 * (25.0 - zp))}, cfg, zp, ids={7})
    assert extract2d.keep_frame_planes(1, {"kron_flux": 1.0}, build_grism_config({}), zp)       # default: all
    lst = tmp_path / "ids.txt"
    lst.write_text("# line candidates\n7\n9 extra\n")
    assert extract2d.read_id_list(lst) == {7, 9}

    # FITS without the planes: no sidecar, the traces stay
    p = tmp_path / "spec_2d_g_GRISM_ID5_comb.fits"
    spec2d.write_2d_product(comb, p, keep_exposures=False)
    assert not spec2d.sidecar_path(p).exists()
    with spec2d.open_2d(p) as h:
        assert extract2d.frame_count(h) == 3 and extract2d.frame_hdu(h, "LINE2D", 0) is None
        assert spec2d.exposure_trace(h, 1)["wavelength"].size > 0


def test_parquet_1d(tmp_path):
    t = Table({"wavelength_um": np.linspace(1, 2, 50), "flux": np.arange(50.0), "fluxerr": np.ones(50)})
    t.meta["comments"] = ["a = 1", "APCORR_OPT = 1.2"]
    d = tmp_path / "extract1d"
    store.write_1d_part(d, "p0", {"spec_1d_g_GRISM_ID3_comb.dat": t, "spec_1d_g_GRISM_ID4_comb.dat": t})
    p = d / "spec_1d_g_GRISM_ID3_comb.dat"
    assert not p.exists() and store.exists_1d(p) and sorted(x.name for x in store.list_1d(d)) == [p.name, p.name.replace("ID3", "ID4")]
    back = read_1d_spectrum(p)
    assert back.colnames == t.colnames and np.array_equal(back["flux"], t["flux"]) and back.meta["comments"] == t.meta["comments"]
    assert store.export_objects(tmp_path, ids=[4]) == {"spec2d": 0, "spec1d": 0}     # no grism/ under tmp_path
    g = tmp_path / "grp" / "grism"
    g.mkdir(parents=True)
    os.rename(d, g / "extract1d")
    assert store.export_objects(tmp_path / "grp", ids=[4])["spec1d"] == 1
    assert np.array_equal(read_1d_spectrum(g / "extract1d" / "spec_1d_g_GRISM_ID4_comb.dat")["flux"], t["flux"])


def test_worker_threads(monkeypatch):
    from romanxyz import parallel

    for k in parallel.THREAD_ENV_VARS + ("XLA_FLAGS", "ROMANXYZ_WORKER_THREADS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    parallel.worker_pool_initializer()
    assert os.environ["NPROC"] == "1" and os.environ["OPENBLAS_NUM_THREADS"] == "1"
    assert os.environ["XLA_FLAGS"] == "--xla_cpu_multi_thread_eigen=false"           # malformed token dropped
    monkeypatch.setenv("ROMANXYZ_WORKER_THREADS", "4")
    parallel.limit_thread_oversubscription(force=True)
    assert os.environ["OMP_NUM_THREADS"] == "4"
    assert parallel.resolve_workers(3, {"n_workers": 9}) == 3 and parallel.resolve_workers(None, {"n_workers": 9}) == 9
    n = parallel.logical_cpus()
    assert parallel.resolve_workers(None, {}) == (n - 8 if n > 9 else max(1, n // 2))


def test_quantized_exposure_planes(tmp_path):
    comb = _product(3.0)
    d = tmp_path / "q"
    d.mkdir()
    store.init_store(d / store.STORE_2D, "g")
    wr = store.BlockWriter(d / store.STORE_2D, "t0", frame_plane_dtype="quantized", quantize=200)
    wr.add(5, comb)
    wr.flush()
    with spec2d.open_2d(d / "spec_2d_g_GRISM_ID5_comb.fits") as h:
        for k in range(3):
            w = np.asarray(comb[f"WHT2D-{k}"].data, float)
            assert np.array_equal(np.asarray(h[f"WHT2D-{k}"].data), comb[f"WHT2D-{k}"].data, equal_nan=True)
            for name in ("SPEC2D", "LINE2D", "CONTAM2D"):
                a, b = np.asarray(comb[f"{name}-{k}"].data, float), np.asarray(h[f"{name}-{k}"].data, float)
                assert b.dtype == np.float64 and np.array_equal(np.isfinite(a), np.isfinite(b))
                ok = np.isfinite(a) & (w > 0)
                assert np.all(np.abs(b - a)[ok] * np.sqrt(w[ok]) <= 0.5 / 200 + 1e-6)
                assert np.array_equal(a[np.isfinite(a) & ~(w > 0)], b[np.isfinite(a) & ~(w > 0)])   # exceptions exact
        assert np.array_equal(np.asarray(h["SPEC2D"].data), comb["SPEC2D"].data, equal_nan=True)


def test_compact_drops_superseded(tmp_path):
    import time

    comb = _product(3.0)
    d = tmp_path / "c"
    d.mkdir()
    sd = store.init_store(d / store.STORE_2D, "g")
    w = store.BlockWriter(sd, "a", frame_plane_dtype="quantized")
    w.add(1, comb, keep_exposures=False)
    w.add(2, comb, keep_exposures=False)
    w.flush()
    time.sleep(0.05)
    w = store.BlockWriter(sd, "b", frame_plane_dtype="quantized")
    w.add(1, comb)                                  # frame-planes: source 1 again, with its exposures
    w.flush()
    store._STORES.clear()
    before = {p: np.asarray(spec2d.open_2d(d / f"spec_2d_g_GRISM_ID{p}_comb.fits")["SPEC2D"].data) for p in (1, 2)}
    assert store.compact(sd) == {"blocks_deleted": 0, "blocks_rewritten": 1, "sources": 2}
    store._STORES.clear()
    assert len(os.listdir(sd / "blocks")) == 2
    for p in (1, 2):
        with spec2d.open_2d(d / f"spec_2d_g_GRISM_ID{p}_comb.fits") as h:
            assert np.array_equal(np.asarray(h["SPEC2D"].data), before[p], equal_nan=True)
            assert (extract2d.frame_hdu(h, "LINE2D", 0) is not None) == (p == 1)

"""Manifest-driven grism workflow for one group (port of SAPPHIRES wfss/workflow.py).

Steps (``--step`` selects one; ``all`` runs them in order)::

    prepare       read rate image, apply the direct-image astrometric solution,
                  median sky + Background2D (+ optional channel destriping);
                  ``continuum.mode: image`` also writes SAPPHIRES's EMLINE map
    source-lists  direct catalog -> per-exposure (x0, y0) with trace coverage
    tracecal      self-calibrate per-SCA trace offsets on bright compact sources
    contamination flat-f_nu model of every catalogued source's orders 0/1/2 per frame
    extract2d     per-frame 2-D cutouts, trace-following continuum filter,
                  flux calibration, inverse-variance coadd (all frames and per roll);
                  per-frame cutouts kept
    extract1d     boxcar (re-centred) and optimal 1-D spectra with covariances
    line-search   emission-line search and redshift
    plots         diagnostics for line candidates and the brightest sources
"""

from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
from astropy.table import Table

from ..io import read_exposure, write_exposure
from ..parallel import map_workers
from ..status import status_row, write_status
from .config import build_grism_config

VALID_STEPS = ["prepare", "source-lists", "tracecal", "contamination", "extract2d", "extract1d", "line-search", "plots", "all"]


def grism_dirs(output_dir: Path) -> dict[str, Path]:
    names = ("prepared", "background", "source_lists", "tracecal", "extract2d", "extract1d", "line_search", "plots", "status", "logs")
    return {name: output_dir / name for name in names}


def _enabled(name: str, step: str) -> bool:
    return step == "all" or step == name


def run_grism_group(group_manifest, output_root, config: dict, step: str = "all", run: bool = True, overwrite: bool = False,
                    n_workers: int = 1, direct_catalog=None) -> dict:
    if step not in VALID_STEPS:
        raise ValueError(f"step must be one of {VALID_STEPS}")
    table = Table.read(group_manifest, format="ascii.ecsv") if not isinstance(group_manifest, Table) else group_manifest
    group_id = str(table["group_id"][0])
    root = Path(output_root) / group_id
    dirs = grism_dirs(root / "grism")
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    gcfg_raw = dict(config.get("grism", {}))
    gcfg = build_grism_config(gcfg_raw)
    trace_cfg = dict(gcfg_raw.get("trace", {}))
    sens_cfg = dict(gcfg_raw.get("sensitivity", {}))
    offsets_file = dirs["tracecal"] / "trace_offsets.ecsv"
    if trace_cfg.get("apply_self_calibration", False) and offsets_file.exists():
        trace_cfg["offsets_file"] = str(offsets_file)
    trace_cfg.pop("apply_self_calibration", None)
    trace_cfg.pop("self_calibrate", None)
    grism = table[table["kind"] == "grism"]
    prepared = {str(row["filepath"]): dirs["prepared"] / (Path(str(row["filepath"])).stem + "_prep.fits") for row in grism}
    lists = {str(row["filepath"]): dirs["source_lists"] / (Path(str(row["filepath"])).stem + "_sources.ecsv") for row in grism}
    direct_catalog = Path(direct_catalog or root / "imaging" / "catalogs" / "direct_catalog.ecsv")
    rows: list[dict] = []
    if not run:
        return {"group_id": group_id, "dirs": dirs, "planned": len(grism)}

    # -- prepare -----------------------------------------------------------
    if _enabled("prepare", step):
        offsets = _astrometry_offsets(root / "imaging" / "astrometry" / "astrometry_offsets.ecsv")
        bkg_cfg = dict(gcfg_raw.get("background", {}))
        sky = _median_skies(grism, dirs["background"], int(bkg_cfg.get("median_min_frames", 5)), config)
        tasks = [{"filepath": str(row["filepath"]), "output": str(prepared[str(row["filepath"])]), "sky": sky.get(int(row["sca"])),
                  "astrometry": offsets.get(str(row["pair_key"])), "bkg_cfg": bkg_cfg,
                  "cont_cfg": dict(gcfg_raw.get("continuum", {})), "overwrite": overwrite,
                  "wcs_from_truth": bool(config.get("simulation", {}).get("wcs_from_truth", True))} for row in grism]
        for out in map_workers(_prepare_worker, tasks, n_workers):
            rows.append(status_row("prepare", out["input"], out["output"], out["status"], out["notes"]))

    # -- source lists --------------------------------------------------------
    catalog = None
    if any(_enabled(s, step) for s in ("source-lists", "tracecal", "extract2d")):
        from .source_lists import select_extraction_sources

        full = Table.read(direct_catalog, format="ascii.ecsv")
        catalog, note = select_extraction_sources(full, gcfg.source_min_snr, gcfg.source_max_count)
        rows.append(status_row("source-selection", direct_catalog, "", "completed", note))
    if _enabled("source-lists", step):
        tasks = [{"prepared": str(prepared[k]), "output": str(lists[k]), "catalog": catalog, "trace_cfg": trace_cfg,
                  "min_coverage": gcfg.source_min_coverage, "aperture": gcfg.trace_aperture_pix} for k in prepared]
        for out in map_workers(_source_list_worker, tasks, n_workers):
            rows.append(status_row("source-lists", out["input"], out["output"], out["status"], out["notes"]))

    # -- trace self-calibration --------------------------------------------
    if _enabled("tracecal", step) and gcfg_raw.get("trace", {}).get("self_calibrate", True):
        from .sensitivity import Sensitivity
        from .trace import build_trace_model
        from .tracecal import calibrate_traces

        base_cfg = {k: v for k, v in trace_cfg.items() if k != "offsets_file"}
        try:
            result = calibrate_traces({k: prepared[k] for k in prepared}, lists, Table.read(direct_catalog, format="ascii.ecsv"),
                                      build_trace_model(base_cfg), Sensitivity(sens_cfg), offsets_file,
                                      {**gcfg_raw.get("tracecal", {}), "n_workers": n_workers})
            note = "; ".join(f"SCA{r['sca']}: dx={r['dx_c0']:+.2f} dy={r['dy_c0']:+.1f}{r['dy_cx']:+.1f}x{r['dy_cy']:+.1f}y "
                             f"(rms {r['dy_rms']:.1f}, N={r['n_sources']})" for r in result)
            rows.append(status_row("tracecal", direct_catalog, offsets_file, "completed", note or "no calibrators"))
        except Exception as exc:  # noqa: BLE001
            rows.append(status_row("tracecal", direct_catalog, offsets_file, "error", f"{exc}; {traceback.format_exc(limit=2)}"))
        if gcfg_raw.get("trace", {}).get("apply_self_calibration", False) and offsets_file.exists():
            trace_cfg["offsets_file"] = str(offsets_file)

    # -- contamination model ---------------------------------------------------
    zeropoint = float(config.get("imaging", {}).get("source_detection", {}).get("zeropoint_ab", 26.435))
    if _enabled("contamination", step) and gcfg_raw.get("contamination", {}).get("enabled", True):
        full = Table.read(direct_catalog, format="ascii.ecsv")
        contam_cfg = dict(gcfg_raw.get("contamination", {}))
        orders = [str(o) for o in contam_cfg.get("orders", ["1"])]
        if str(trace_cfg.get("backend", "optical_model")) != "optical_model":
            orders = ["1"]  # the aXe backend parses beam A (order 1) only
        tasks = [{"prepared": str(prepared[k]), "catalog": full, "trace_cfg": trace_cfg, "sens_cfg": sens_cfg,
                  "zeropoint": zeropoint, "mag_limit": float(contam_cfg.get("mag_limit", 27.0)),
                  "extra_orders": [o for o in orders if o != "1"], "overwrite": overwrite} for k in prepared]
        for out in map_workers(_contam_worker, tasks, n_workers):
            rows.append(status_row("contamination", out["input"], out["output"], out["status"], out["notes"]))

    # -- 2-D extraction ------------------------------------------------------
    if _enabled("extract2d", step):
        from .extract2d import extract_2d_sources

        results = extract_2d_sources({str(prepared[k]): lists[k] for k in prepared}, catalog, dirs["extract2d"], gcfg,
                                     trace_cfg, sens_cfg, target=group_id, overwrite=overwrite, n_workers=n_workers,
                                     logs_dir=dirs["logs"] / "extract2d", continuum_cfg=dict(gcfg_raw.get("continuum", {})),
                                     zeropoint_ab=zeropoint,
                                     frame_info={str(prepared[str(r["filepath"])]): {"roll": float(r["roll"])} for r in grism})
        counts = {}
        for r in results:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        rows.append(status_row("extract2d", direct_catalog, dirs["extract2d"], "error" if counts.get("error") else "completed",
                               ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))))

    # -- 1-D extraction ------------------------------------------------------
    if _enabled("extract1d", step):
        files = sorted(dirs["extract2d"].glob("spec_2d_*.fits"))
        tasks = [{"spec2d": str(p), "output": str(dirs["extract1d"] / p.name.replace("spec_2d", "spec_1d").replace(".fits", ".dat")),
                  "aperture": gcfg.extract1d_aperture_pix, "recenter": gcfg.extract1d_recenter,
                  "recenter_max": gcfg.extract1d_recenter_max_pix, "min_valid": gcfg.extract1d_min_valid_pixels,
                  "optimal": gcfg.optimal, "overwrite": overwrite} for p in files]
        outs = map_workers(_extract1d_chunk, _chunks(tasks, 200), n_workers)
        done = sum(o["n_written"] for o in outs)
        rows.append(status_row("extract1d", dirs["extract2d"], dirs["extract1d"], "completed", f"{done}/{len(tasks)} spectra written"))

    # -- line search -----------------------------------------------------------
    line_path = dirs["line_search"] / "line_candidates.ecsv"
    if _enabled("line-search", step) and gcfg.line_search:
        files = sorted(dirs["extract1d"].glob("spec_1d_*.dat"))
        estimator = str(gcfg_raw.get("line_search_quality", {}).get("estimator", "optimal"))
        outs = map_workers(_line_search_chunk, [(c, estimator) for c in _chunks([str(p) for p in files], 500)], n_workers)
        cand = [row for o in outs for row in o]
        names = ["ID", "file", "z", "anchor", "center_A", "fwhm_A", "snr", "line_flux", "n_lines", "partners", "score", "contam_frac"]
        cand_t = Table(rows=cand or None, names=names, dtype=[int, str, float, str, float, float, float, float, int, str, float, float])
        # Direct-image properties ride along so point sources (stars: absorption bands mimic
        # lines after continuum filtering) can be cut downstream.
        full = Table.read(direct_catalog, format="ascii.ecsv")
        props = {int(r["ID"]): (float(r["mag_ab"]) if "mag_ab" in full.colnames else np.nan, float(r["flux_radius"]), float(r["snr"]))
                 for r in full}
        for i, name in enumerate(("mag_ab", "flux_radius", "snr_direct")):
            cand_t[name] = [props.get(int(v), (np.nan,) * 3)[i] for v in cand_t["ID"]]
        # Quality flag: neighbours' spectra (often stars with deep absorption bands) are the main
        # source of false lines; on the self-consistent simulation these two cuts remove nearly all of them.
        ls_cfg = gcfg_raw.get("line_search_quality", {})
        cand_t["clean"] = (np.nan_to_num(np.asarray(cand_t["contam_frac"], float), nan=1.0) < float(ls_cfg.get("max_contam_frac", 0.3))) & \
                          (np.asarray(cand_t["fwhm_A"], float) < float(ls_cfg.get("max_fwhm_A", 100.0)))
        cand_t.write(line_path, format="ascii.ecsv", overwrite=True)
        rows.append(status_row("line-search", dirs["extract1d"], line_path, "completed", f"{len(cand)} candidates from {len(files)} spectra"))

    # -- plots -------------------------------------------------------------
    if _enabled("plots", step):
        n = _make_plots(dirs, root, line_path, gcfg, gcfg_raw.get("plots", {}), table)
        rows.append(status_row("plots", line_path, dirs["plots"], "completed", f"{n} diagnostic plots"))

    write_status(rows, dirs["status"] / f"grism_status_{step}.ecsv")
    return {"group_id": group_id, "dirs": dirs, "status": rows}


# ---------------------------------------------------------------------------
# helpers & workers
# ---------------------------------------------------------------------------


def _chunks(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def _astrometry_offsets(path: Path) -> dict:
    if not path.exists():
        return {}
    table = Table.read(path, format="ascii.ecsv")
    return {str(r["pair_key"]): {"dRA": float(r["dRA"]), "dDEC": float(r["dDEC"]), "theta": float(r["theta"])}
            for r in table if str(r["status"]) == "solved"}


def _median_skies(grism: Table, out_dir: Path, min_frames: int, config: dict) -> dict:
    from astropy.io import fits

    from .background import create_median_sky

    skies = {}
    for sca in sorted(set(int(s) for s in grism["sca"])):
        files = [str(r["filepath"]) for r in grism if int(r["sca"]) == sca]
        if len(files) < max(min_frames, 2):
            continue
        arrays = [read_exposure(f, wcs_from_truth=False).sci for f in files]
        skies[sca] = str(create_median_sky(arrays, sca, out_dir))
    return {k: fits.getdata(v) for k, v in skies.items()}


def _prepare_worker(task: dict) -> dict:
    from ..imaging.astrometry import apply_wcs_correction
    from .background import subtract_background
    from .continuum import emline_map

    out = Path(task["output"])
    if out.exists() and not task["overwrite"]:
        return {"input": task["filepath"], "output": str(out), "status": "skipped_existing", "notes": ""}
    try:
        exposure = read_exposure(task["filepath"], wcs_from_truth=task["wcs_from_truth"], kind="grism")
        history = []
        if task["astrometry"]:
            exposure.header = apply_wcs_correction(exposure.header, task["astrometry"])
            history.append("direct-image astrometric solution applied")
        exposure.sci, notes = subtract_background(exposure.sci, task["sky"], task["bkg_cfg"])
        history.append(notes)
        if str(task["cont_cfg"].get("mode", "trace")) == "image":
            exposure.emline = emline_map(exposure.sci, task["cont_cfg"])
            history.append("continuum filtered along detector columns -> EMLINE")
        write_exposure(exposure, out, history=history)
        return {"input": task["filepath"], "output": str(out), "status": "completed", "notes": "; ".join(history)}
    except Exception as exc:  # noqa: BLE001
        return {"input": task["filepath"], "output": str(out), "status": "error", "notes": f"{exc}; {traceback.format_exc(limit=3)}"}


def _source_list_worker(task: dict) -> dict:
    from astropy.io import fits

    from .source_lists import build_grism_source_list
    from .trace import build_trace_model

    try:
        with fits.open(task["prepared"], memmap=False) as hdul:
            header = hdul["SCI"].header
            sca = int(hdul[0].header["RG_SCA"])
        path = build_grism_source_list(header, sca, task["catalog"], build_trace_model(task["trace_cfg"]), task["output"],
                                       min_coverage=task["min_coverage"], aperture=task["aperture"])
        n = len(Table.read(path, format="ascii.ecsv"))
        return {"input": task["prepared"], "output": str(path), "status": "completed", "notes": f"{n} sources with trace coverage"}
    except Exception as exc:  # noqa: BLE001
        return {"input": task["prepared"], "output": task["output"], "status": "error", "notes": f"{exc}; {traceback.format_exc(limit=3)}"}


def _contam_worker(task: dict) -> dict:
    from astropy.io import fits

    from .contamination import build_contamination_model
    from .sensitivity import Sensitivity
    from .trace import build_trace_model

    out = Path(task["prepared"].replace("_prep.fits", "_contam.fits"))
    if out.exists() and not task["overwrite"]:
        return {"input": task["prepared"], "output": str(out), "status": "skipped_existing", "notes": ""}
    try:
        with fits.open(task["prepared"], memmap=False) as hdul:
            header = hdul["SCI"].header.copy()
            sca = int(hdul[0].header["RG_SCA"])
            shape = hdul["SCI"].data.shape
        extra = [(build_trace_model({**task["trace_cfg"], "order": o}), Sensitivity({**task["sens_cfg"], "order": o}))
                 for o in task.get("extra_orders", [])]
        model = build_contamination_model(header, sca, task["catalog"], build_trace_model(task["trace_cfg"]),
                                          Sensitivity(task["sens_cfg"]), shape=shape, zeropoint_ab=task["zeropoint"],
                                          mag_limit=task["mag_limit"], extra_orders=extra)
        hdu = fits.PrimaryHDU(model, header=header)
        hdu.header["BUNIT"] = "e-/s"
        hdu.header["ORDERS"] = (",".join(["1", *task.get("extra_orders", [])]), "spectral orders in the model")
        hdu.header["COMMENT"] = "flat-f_nu contamination model of all catalogued sources"
        hdu.writeto(out, overwrite=True)
        return {"input": task["prepared"], "output": str(out), "status": "completed", "notes": f"model total {model.sum():.1f} e-/s"}
    except Exception as exc:  # noqa: BLE001
        return {"input": task["prepared"], "output": str(out), "status": "error", "notes": f"{exc}; {traceback.format_exc(limit=3)}"}


def _extract1d_chunk(tasks: list[dict]) -> dict:
    import warnings

    from .extract1d import extract_1d_spectrum

    n = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for task in tasks:
            if Path(task["output"]).exists() and not task["overwrite"]:
                n += 1
                continue
            try:
                if extract_1d_spectrum(task["spec2d"], task["output"], aperture=task["aperture"], recenter=task["recenter"],
                                       recenter_max=task["recenter_max"], min_valid_pixels=task["min_valid"],
                                       optimal=task.get("optimal", True)):
                    n += 1
            except Exception:  # noqa: BLE001 - a bad 2-D product only loses that source
                continue
    return {"n_written": n}


def _line_search_chunk(task) -> list[tuple]:
    import re
    import warnings

    from .line_search import search_lines_in_file

    paths, estimator = task
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for path in paths:
            try:
                best, _ = search_lines_in_file(path, estimator=estimator)
            except Exception:  # noqa: BLE001
                continue
            if best:
                sid = int(re.search(r"_ID(\d+)_", Path(path).name).group(1))
                rows.append((sid, Path(path).name, best["z"], best["anchor"], best["center_A"], best["fwhm_A"], best["snr"],
                             best["line_flux"], best["n_lines"], best["partners"], best["score"], best["contam_frac"]))
    return rows


def _make_plots(dirs, root, line_path, gcfg, plot_cfg, table) -> int:
    from astropy.io import fits
    from astropy.wcs import WCS

    from .plots import make_diagnostic_plot

    if not plot_cfg.get("enabled", True):
        return 0
    max_plots = int(plot_cfg.get("max", 60))
    cand = Table.read(line_path, format="ascii.ecsv") if line_path.exists() else None
    chosen = []
    if cand is not None and len(cand):
        clean = np.asarray(cand["clean"], bool) if "clean" in cand.colnames else np.ones(len(cand), bool)
        cand = cand[np.lexsort((-np.asarray(cand["snr"]), ~clean))]  # clean candidates first, then by S/N
        chosen = [(int(r["ID"]), dict(zip(cand.colnames, r))) for r in cand[:max_plots]]
    truth = _truth_redshifts(root, table)
    direct_cache = {}
    n = 0
    for sid, solution in chosen:
        spec2d = next(dirs["extract2d"].glob(f"spec_2d_*_ID{sid}_comb.fits"), None)
        spec1d = next(dirs["extract1d"].glob(f"spec_1d_*_ID{sid}_comb.dat"), None)
        if spec2d is None or spec1d is None:
            continue
        src_exp = fits.getheader(spec2d, 0).get("HIERARCH src_exposure", "")
        direct_img = direct_wcs = None
        direct_file = _direct_for_pair(root, table, src_exp)
        if direct_file is not None:
            if direct_file not in direct_cache:
                with fits.open(direct_file) as hdul:
                    direct_cache = {direct_file: (hdul["SCI"].data.copy(), WCS(hdul["SCI"].header))}
            direct_img, direct_wcs = direct_cache[direct_file]
        tz = truth.get(sid)
        make_diagnostic_plot(spec2d, spec1d, dirs["plots"] / f"diag_ID{sid}.png", direct_img, direct_wcs, solution, tz,
                             aperture=gcfg.extract1d_aperture_pix)
        n += 1
    return n


def _direct_for_pair(root: Path, table: Table, pair_key: str):
    for row in table:
        if str(row["kind"]) == "direct" and str(row["pair_key"]) == str(pair_key):
            path = root / "imaging" / "prepared" / (Path(str(row["filepath"])).stem + "_bkgsub.fits")
            return str(path) if path.exists() else None
    return None


def _truth_redshifts(root: Path, table: Table) -> dict:
    """Truth z for catalog IDs (simulations only), matched on the sky."""

    path = root / "imaging" / "catalogs" / "direct_catalog_truth.ecsv"
    if not path.exists():
        return {}
    t = Table.read(path, format="ascii.ecsv")
    return {int(r["ID"]): float(r["truth_z"]) for r in t if np.isfinite(r["truth_z"])}

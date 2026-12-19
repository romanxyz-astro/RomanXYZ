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
    linemaps      emission-line maps on the sky from the stamps (``grism.linemaps``)
    stamps     native detector stamps centred on each emission line of the
                  emission-line targets (``grism.stamps``)
    plots         diagnostics for line candidates and the brightest sources
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.table import Table

from ..io import read_exposure, write_exposure
from ..parallel import map_workers
from ..status import error_note, status_row, write_status
from .config import build_grism_config

VALID_STEPS = ["prepare", "source-lists", "tracecal", "contamination", "extract2d", "extract1d", "line-search", "prune", "stamps", "linemaps",
               "plots", "all"]


def grism_dirs(output_dir: Path) -> dict[str, Path]:
    names = ("prepared", "background", "source_lists", "tracecal", "extract2d", "extract1d", "line_search", "stamps", "linemaps", "plots", "status", "logs")
    return {name: output_dir / name for name in names}


def _enabled(name: str, step: str) -> bool:
    return step == "all" or step == name


def run_grism_group(group_manifest, output_root, config: dict, step: str = "all", run: bool = True, overwrite: bool = False,
                    n_workers: int = 1, direct_catalog=None) -> dict:
    if step not in VALID_STEPS:
        raise ValueError(f"step must be one of {VALID_STEPS}")
    from ..restricted import enforce

    if enforce({**config, "output_root": str(output_root)}):
        config["_restricted"] = True
    table = Table.read(group_manifest, format="ascii.ecsv") if not isinstance(group_manifest, Table) else group_manifest
    group_id = str(table["group_id"][0])
    root = Path(output_root) / group_id
    dirs = grism_dirs(root / "grism")
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    gcfg_raw = dict(config.get("grism", {}))
    gcfg = build_grism_config({**gcfg_raw, "restricted": bool(config.get("_restricted", False))})
    trace_cfg = dict(gcfg_raw.get("trace", {}))
    sens_cfg = dict(gcfg_raw.get("sensitivity", {}))
    offsets_file = dirs["tracecal"] / "trace_offsets.ecsv"
    apply_tracecal = bool(trace_cfg.get("apply_self_calibration", False))
    user_offsets = trace_cfg.get("offsets_file")      # an offsets table given in the config wins over tracecal's
    if user_offsets:
        trace_cfg["offsets_apply"] = True
    elif offsets_file.exists():  # applied, or only its measured scatter used as the wavelength error
        trace_cfg["offsets_file"], trace_cfg["offsets_apply"] = str(offsets_file), apply_tracecal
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
        sky = _median_skies(grism, dirs["background"], int(bkg_cfg.get("median_min_frames", 5)), config,
                            n_workers=n_workers, overwrite=overwrite)
        art = dict(gcfg_raw.get("artifacts", {}))
        hot = {}
        if art.get("enabled", False):
            from ..imaging.workflow import common_hot_pixel_files, recurring_hot_pixel_files

            hot = (common_hot_pixel_files(table, root / "hotpixels", art, config, n_workers=n_workers)
                   if art.get("common_hot_pixels", True) else recurring_hot_pixel_files(grism, dirs["background"], art, config, kind="grism"))
        tasks = [{"filepath": str(row["filepath"]), "output": str(prepared[str(row["filepath"])]), "sky": sky.get(int(row["sca"])),
                  "astrometry": offsets.get(str(row["pair_key"])), "bkg_cfg": bkg_cfg,
                  "cont_cfg": dict(gcfg_raw.get("continuum", {})), "overwrite": overwrite,
                  "wcs_from_truth": bool(config.get("simulation", {}).get("wcs_from_truth", True)),
                  "asdf": dict(config.get("asdf", {})), "artifacts": art, "hot_mask": hot.get(int(row["sca"])),
                  "dq_mask": gcfg_raw.get("dq_mask")} for row in grism]
        for out in map_workers(_prepare_worker, tasks, n_workers):
            rows.append(status_row("prepare", out["input"], out["output"], out["status"], out["notes"]))

    # -- source lists --------------------------------------------------------
    catalog = None
    if any(_enabled(s, step) for s in ("source-lists", "tracecal", "extract2d")):
        from .source_lists import select_extraction_sources

        full = Table.read(direct_catalog, format="ascii.ecsv")
        catalog, note = select_extraction_sources(full, gcfg.source_min_snr, gcfg.source_max_count, gcfg.source_min_flux_radius,
                                                  require_repeat=gcfg.source_require_repeat, ids_file=gcfg.source_ids_file)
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

        base_cfg = {k: v for k, v in trace_cfg.items() if k not in ("offsets_file", "offsets_apply")}
        try:
            result = calibrate_traces({k: prepared[k] for k in prepared}, lists, Table.read(direct_catalog, format="ascii.ecsv"),
                                      build_trace_model(base_cfg), Sensitivity(sens_cfg), offsets_file,
                                      {**gcfg_raw.get("tracecal", {}), "n_workers": n_workers})
            note = "; ".join(f"SCA{r['sca']} {r['status']}: dx={r['dx_c0']:+.2f} dy={r['dy_c0']:+.1f}{r['dy_cx']:+.1f}x{r['dy_cy']:+.1f}y "
                             f"(rms {r['dy_rms']:.1f}, N={r['n_used_dy']}/{r['n_measured_dy']}, sigma {r['dy_sigma']:.1f} / raw "
                             f"{r['dy_sigma_raw']:.1f})" for r in result)
            m = result.meta
            if m.get("pair_n"):
                note = (f"same stars in different exposures: dy rms {m['pair_rms_raw']:.1f} px raw, "
                        f"{m['pair_rms_corrected']:.1f} px corrected (N={m['pair_n']}); ") + note
            rejected = [int(r["sca"]) for r in result if r["status"] == "rejected"]
            if rejected:
                note = f"REJECTED (no correction, raw sigma): SCA {rejected}; " + note
            rows.append(status_row("tracecal", direct_catalog, offsets_file, "completed", note or "no calibrators"))
        except Exception as exc:  # noqa: BLE001
            rows.append(status_row("tracecal", direct_catalog, offsets_file, "error", error_note(exc)))
        if offsets_file.exists() and not user_offsets:
            trace_cfg["offsets_file"], trace_cfg["offsets_apply"] = str(offsets_file), apply_tracecal

    # -- contamination model ---------------------------------------------------
    zeropoint = catalog_zeropoint(config.get("imaging", {}).get("source_detection", {}).get("zeropoint_ab"), direct_catalog)
    if _enabled("contamination", step) and gcfg_raw.get("contamination", {}).get("enabled", True):
        full = Table.read(direct_catalog, format="ascii.ecsv")
        contam_cfg = dict(gcfg_raw.get("contamination", {}))
        if contam_cfg.get("require_repeat", True) and "repeat_confirmed" in full.colnames:
            full = full[np.asarray(full["repeat_confirmed"], bool)]     # spike/halo fragments are not sources to disperse
        thumbs_path = thumbnails_for(direct_catalog)
        orders = [str(o) for o in contam_cfg.get("orders", ["1"])]
        if str(trace_cfg.get("backend", "optical_model")) != "optical_model":
            orders = ["1"]  # the aXe backend parses beam A (order 1) only
        tasks = [{"prepared": str(prepared[k]), "catalog": full, "trace_cfg": trace_cfg, "sens_cfg": sens_cfg,
                  "zeropoint": zeropoint, "mag_limit": float(contam_cfg.get("mag_limit", 27.0)),
                  "extra_orders": [o for o in orders if o != "1"], "overwrite": overwrite,
                  "sed_uncertainty": float(contam_cfg.get("sed_uncertainty", 0.2)),
                  "thumbnails": thumbs_path if contam_cfg.get("morphology", True) else None,
                  "morph_min_snr": float(contam_cfg.get("morphology_min_snr", 20.0)),
                  "refine": dict(contam_cfg.get("refine", {})),
                  "sed": dict(contam_cfg.get("sed", {})),
                  "bkg_cfg": dict(gcfg_raw.get("background", {})) if contam_cfg.get("match_background", True) else None}
                 for k in prepared]
        for out in map_workers(_contam_worker, tasks, n_workers):
            rows.append(status_row("contamination", out["input"], out["output"], out["status"], out["notes"]))

    # -- 2-D extraction ------------------------------------------------------
    if _enabled("extract2d", step):
        from .extract2d import extract_2d_sources

        results = extract_2d_sources({str(prepared[k]): lists[k] for k in prepared}, catalog, dirs["extract2d"], gcfg,
                                     trace_cfg, sens_cfg, target=group_id, overwrite=overwrite, n_workers=n_workers,
                                     logs_dir=dirs["logs"] / "extract2d", continuum_cfg=dict(gcfg_raw.get("continuum", {})),
                                     zeropoint_ab=zeropoint,
                                     frame_info={str(prepared[str(r["filepath"])]): {"roll": float(r["roll"])} for r in grism},
                                     sed_uncertainty=float(gcfg_raw.get("contamination", {}).get("sed_uncertainty", 0.2)),
                                     thumbnails=thumbnails_for(direct_catalog),
                                     plane_cache=bool(gcfg_raw.get("extraction", {}).get("plane_cache", True)),
                                     keep_plane_cache=bool(gcfg_raw.get("extraction", {}).get("keep_plane_cache", False)))
        counts = {}
        for r in results:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        note = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        roll_note = write_roll_check(results, dirs["extract2d"] / "roll_check.ecsv")
        rows.append(status_row("extract2d", direct_catalog, dirs["extract2d"], "error" if counts.get("error") else "completed",
                               f"{note}; {roll_note}" if roll_note else note))

    # -- 1-D extraction ------------------------------------------------------
    if _enabled("extract1d", step):
        files = sorted(dirs["extract2d"].glob("spec_2d_*_comb.fits"))
        tasks = [{"spec2d": str(p), "output": str(dirs["extract1d"] / p.name.replace("spec_2d", "spec_1d").replace(".fits", ".dat")),
                  "aperture": gcfg.extract1d_aperture_pix, "recenter": gcfg.extract1d_recenter,
                  "recenter_max": gcfg.extract1d_recenter_max_pix, "min_valid": gcfg.extract1d_min_valid_pixels,
                  "optimal": gcfg.optimal, "profile": gcfg.extract1d_profile, "overwrite": overwrite} for p in files]
        outs = map_workers(_extract1d_chunk, _chunks(tasks, 200), n_workers)
        done = sum(o["n_written"] for o in outs)
        rows.append(status_row("extract1d", dirs["extract2d"], dirs["extract1d"], "completed", f"{done}/{len(tasks)} spectra written"))

    # -- line search -----------------------------------------------------------
    line_path = dirs["line_search"] / "line_candidates.ecsv"
    if _enabled("line-search", step) and gcfg.line_search:
        files = sorted(dirs["extract1d"].glob("spec_1d_*.dat"))
        ls_cfg = gcfg_raw.get("line_search_quality", {})
        estimator = str(ls_cfg.get("estimator", "optimal"))
        edge_A = float(ls_cfg.get("edge_A", 500.0))
        from .line_search import RANK_DEFAULTS

        rank_cfg = {k: ls_cfg.get(k, v) for k, v in RANK_DEFAULTS.items()}
        outs = map_workers(_line_search_chunk, [(c, estimator, edge_A, rank_cfg) for c in _chunks([str(p) for p in files], 500)],
                           n_workers)
        cand = [row for o in outs for row in o]
        names = ["ID", "file", "rank", "z", "anchor", "center_A", "fwhm_A", "snr", "line_flux", "n_lines", "partners", "score",
                 "score_eff", "contam_frac", "contam_edge", "scattered_light", "scat_frac", "line_flux_tot"]
        # rank: 1 = the best candidate of the source (line_search.rank_candidates), up to n_candidates distinct z;
        # scattered_light: the anchor line touches bright-star halo / ghost pixels (labelled, not removed: check by eye)
        cand_t = Table(rows=cand or None, names=names, dtype=[int, str, int, float, str, float, float, float, float, int, str, float,
                                                              float, float, bool, bool, float, float])
        # line_flux_tot: line_flux x APCORR_OPT / PSF EE at the line (light outside the optimal profile's rows, from the
        # direct image, and PSF wings beyond APCORR_R)
        # Direct-image properties ride along so point sources (stars: absorption bands mimic
        # lines after continuum filtering) can be cut downstream.
        full = Table.read(direct_catalog, format="ascii.ecsv")
        props = {int(r["ID"]): (float(r["mag_ab"]) if "mag_ab" in full.colnames else np.nan, float(r["flux_radius"]), float(r["snr"]))
                 for r in full}
        for i, name in enumerate(("mag_ab", "flux_radius", "snr_direct")):
            cand_t[name] = [props.get(int(v), (np.nan,) * 3)[i] for v in cand_t["ID"]]
        # Quality flag: neighbours' spectra (often stars with deep absorption bands) are the main
        # source of false lines; on the self-consistent simulation these two cuts remove nearly all of them.
        max_cf = float(ls_cfg.get("max_contam_frac", 0.3))
        contam_ok = np.nan_to_num(np.asarray(cand_t["contam_frac"], float), nan=1.0) < max_cf
        cand_t["clean"] = np.asarray(cand_t["fwhm_A"], float) < float(ls_cfg.get("max_fwhm_A", 100.0))
        # ... and the line must not sit on a sharp edge of (or under much more) contamination
        if ls_cfg.get("contam_edge", True):
            cand_t["clean"] &= ~np.asarray(cand_t["contam_edge"], bool)
        # ... and the exposures must agree on the lines (a split line fakes a doublet; a neighbour's
        # line shows up in one exposure only, or off the trace).
        roll_ok = np.ones(len(cand_t), bool)
        roll_path = dirs["extract2d"] / "roll_check.ecsv"
        if roll_path.exists():
            from .rollcheck import BAD

            rc = Table.read(roll_path, format="ascii.ecsv")
            by_id = {int(r["ID"]): (str(r["roll_check"]), float(r["roll_shift_pix"])) for r in rc}
            cand_t["roll_check"] = [by_id.get(int(v), ("", np.nan))[0] for v in cand_t["ID"]]
            cand_t["roll_shift_pix"] = [by_id.get(int(v), ("", np.nan))[1] for v in cand_t["ID"]]
            if ls_cfg.get("require_roll_consistency", True):
                roll_ok = ~np.isin(np.asarray(cand_t["roll_check"]), list(BAD))
        # ... for a source seen at two or more roll angles, per line on the per-roll coadds instead (rollcheck.py,
        # per-line roll rule): the rolls that cover the line must agree on its flux, and with per_roll_contam the
        # cleanest covering roll (none: the cleanest with data at the line) takes the contamination test (the all-roll
        # coadd carries every roll's neighbours).
        lr_cfg = ls_cfg.get("roll_line_rule", {})
        lr_cfg = {"enabled": bool(lr_cfg)} if not isinstance(lr_cfg, dict) else lr_cfg
        if lr_cfg.get("enabled", True) and len(cand_t):
            from .rollcheck import LINE_RULE, add_roll_line_rule

            lr_cfg = {**LINE_RULE, **lr_cfg}
            add_roll_line_rule(cand_t, dirs["extract2d"], lr_cfg, n_workers)
            multi = np.asarray(cand_t["n_roll"]) >= 2
            roll_ok = np.where(multi, np.asarray(cand_t["roll_consistent"], bool), roll_ok)
            if lr_cfg["per_roll_contam"]:
                rcf = np.asarray(cand_t["roll_contam_frac"], float)
                contam_ok = np.where(multi & np.isfinite(rcf), np.nan_to_num(rcf, nan=1.0) < max_cf, contam_ok)
        cand_t["clean"] &= contam_ok & roll_ok
        # ... and the line must not sit on another bright source's zeroth-order image (compact: it mimics a line)
        n_o0 = 0
        if ls_cfg.get("reject_order0", True) and len(cand_t) and str(trace_cfg.get("backend", "optical_model")) == "optical_model":
            cand_t["order0"] = _order0_flags(cand_t, dirs, trace_cfg, full, float(ls_cfg.get("order0_mag_limit", 22.0)),
                                             float(ls_cfg.get("order0_radius_pix", 5.0)), n_workers)
            n_o0 = int(np.sum(cand_t["order0"]))
            cand_t["clean"] &= ~np.asarray(cand_t["order0"], bool)
        # ... and a real line sits on its source's trace with the source's profile (line_ontrace; selections require it)
        ot_cfg = ls_cfg.get("ontrace", {})
        ot_cfg = {"enabled": bool(ot_cfg)} if not isinstance(ot_cfg, dict) else ot_cfg
        if ot_cfg.get("enabled", True) and len(cand_t):
            from .line_search import add_trace_alignment

            add_trace_alignment(cand_t, dirs["extract2d"], ot_cfg, n_workers)
        cand_t.sort(["ID", "rank"])
        cand_t.meta["comment"] = ("up to n_candidates redshift candidates per source; rank 1 = best (score_eff = score x "
                                  "(1 - contam_frac), contaminated / contam_edge lines ranked last): line_search.best_per_source")
        cand_t.write(line_path, format="ascii.ecsv", overwrite=True)
        n_src = len(set(int(i) for i in cand_t["ID"]))
        rows.append(status_row("line-search", dirs["extract1d"], line_path, "completed",
                               f"{len(cand)} candidates of {n_src} sources from {len(files)} spectra; {n_o0} on a bright "
                               f"source's order-0 image; {int(np.sum(cand_t['contam_edge']))} on a contamination edge"))

    # -- prune the per-exposure planes of sources without a line candidate --------------------------------------------
    # (opt-in: grism.prune.enabled; or --step prune).  The per-exposure planes are most of a 2-D product; sources with
    # a line candidate at S/N >= min_line_snr keep them (exposure tests, kinematics, line stamps), the others keep the
    # coadds.  Run after every step that reads the exposures of all sources (extract1d, line search).
    prune_cfg = dict(gcfg_raw.get("prune", {}))
    if step == "prune" or (step == "all" and prune_cfg.get("enabled", False)):
        if not line_path.exists():
            rows.append(status_row("prune", dirs["extract2d"], dirs["extract2d"], "error", "no line_candidates.ecsv"))
        else:
            lc = Table.read(line_path, format="ascii.ecsv")
            smin = float(prune_cfg.get("min_line_snr", 5.0))
            keep_ids = set(int(i) for i in np.asarray(lc["ID"])[np.asarray(lc["snr"], float) >= smin])
            files = [p for p in sorted(dirs["extract2d"].glob(f"spec_2d_{group_id}_*_ID*_comb.fits"))
                     if int(p.stem.split("_ID")[-1].split("_")[0]) not in keep_ids]
            outs = map_workers(_prune_chunk, _chunks([str(p) for p in files], 200), n_workers)
            n_pruned = sum(o_[0] for o_ in outs)
            rows.append(status_row("prune", dirs["extract2d"], dirs["extract2d"], "completed",
                                   f"{n_pruned} of {len(files)} files without a line candidate at S/N >= {smin:g} pruned; "
                                   f"{len(keep_ids)} sources keep their exposures"))

    # -- kinematic stamps --------------------------------------------------------
    stamp_cfg = dict(gcfg_raw.get("stamps", {}))
    if step == "stamps" or (step == "all" and stamp_cfg.get("enabled", False)):
        from .extract2d import source_frame_map
        from .stamps import stamp_targets, make_stamp_products

        targets = stamp_targets(stamp_cfg.get("targets"), line_path)
        full = Table.read(direct_catalog, format="ascii.ecsv")
        if stamp_cfg.get("extended_only", True) and gcfg.extended_min_flux_radius > 0 and "flux_radius" in full.colnames:
            r50 = {int(i): float(r) for i, r in zip(full["ID"], full["flux_radius"])}     # kinematics: extended only
            targets = {k: v for k, v in targets.items() if r50.get(int(k), np.nan) >= gcfg.extended_min_flux_radius}
        frames = source_frame_map({str(prepared[k]): lists[k] for k in prepared})
        roll_of = {str(prepared[str(r["filepath"])]): float(r["roll"]) for r in grism}
        for flist in frames.values():
            for f in flist:
                f["roll"] = roll_of.get(f["grism_file"], np.nan)
        kcfg = {**stamp_cfg, "trace_cfg": trace_cfg, "sens_cfg": sens_cfg, "continuum": dict(gcfg_raw.get("continuum", {})),
                "zeropoint_ab": zeropoint, "sed_uncertainty": float(gcfg_raw.get("contamination", {}).get("sed_uncertainty", 0.2)),
                "thumbnails": thumbnails_for(direct_catalog), "roll_tol_deg": stamp_cfg.get("roll_tol_deg", gcfg.roll_group_tol_deg),
                "astrometry_sigma_pix": gcfg.astrometry_sigma_pix, "z_source": "targets" if stamp_cfg.get("targets") else "line-search",
                "_restricted": bool(config.get("_restricted", False))}
        results = make_stamp_products(targets, frames, full, dirs["stamps"], kcfg, target=group_id, overwrite=overwrite, n_workers=n_workers)
        counts = {}
        if stamp_cfg.get("embed_in_2d", False):     # off by default: a duplicate of stamps_*.fits that rewrites each 2-D file
            from .extract2d import source_output_path
            from .stamps import embed_stamps

            counts["embedded_in_2d"] = sum(bool(embed_stamps(source_output_path(dirs["extract2d"], group_id, r["source_id"]),
                                                             r["output_file"]))
                                           for r in results if r["status"] in ("completed", "skipped_existing") and r["output_file"])
        for r in results:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        rows.append(status_row("stamps", line_path if not stamp_cfg.get("targets") else stamp_cfg["targets"], dirs["stamps"],
                               "error" if counts.get("error") else "completed",
                               f"{len(targets)} targets: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))))
        for r in results:
            if r["status"] == "error":
                print(f"stamps ID{r['source_id']}: {r['notes']}")

    # -- line maps (from the kinematic stamps) -------------------------------------
    lm_cfg = dict(gcfg_raw.get("linemaps", {}))
    if step == "linemaps" or (step == "all" and lm_cfg.get("enabled", False)):
        from .linemaps import make_line_maps

        res = make_line_maps(dirs["stamps"], dirs["linemaps"], group_id, {**lm_cfg, "_restricted": bool(config.get("_restricted", False))},
                             overwrite=overwrite)
        counts = {}
        for r in res:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        rows.append(status_row("linemaps", dirs["stamps"], dirs["linemaps"], "error" if counts.get("error") else "completed",
                               ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "no stamp products"))

    # -- plots -------------------------------------------------------------
    if _enabled("plots", step):
        n = _make_plots(dirs, root, line_path, gcfg, gcfg_raw.get("plots", {}), table)
        rows.append(status_row("plots", line_path, dirs["plots"], "completed", f"{n} diagnostic plots"))

    write_status(rows, dirs["status"] / f"grism_status_{step}.ecsv")
    return {"group_id": group_id, "dirs": dirs, "status": rows}


# ---------------------------------------------------------------------------
# helpers & workers
# ---------------------------------------------------------------------------


def _prune_chunk(paths) -> tuple[int, int]:
    from .extract2d import prune_exposure_planes

    n = m = 0
    for p in paths:
        try:
            k = prune_exposure_planes(p)
        except Exception as exc:  # noqa: BLE001
            print(f"prune {p}: {exc}")
            continue
        n += k > 0
        m += k
    return n, m


def _chunks(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def _astrometry_offsets(path: Path) -> dict:
    if not path.exists():
        return {}
    table = Table.read(path, format="ascii.ecsv")
    return {str(r["pair_key"]): {"dRA": float(r["dRA"]), "dDEC": float(r["dDEC"]), "theta": float(r["theta"])}
            for r in table if str(r["status"]) == "solved"}


def _median_sky_one(task: dict) -> str:
    from .background import create_median_sky

    arrays = [read_exposure(f, wcs_from_truth=False, asdf_options=task["asdf"]).sci for f in task["files"]]
    return str(create_median_sky(arrays, task["sca"], task["out_dir"]))


def _median_skies(grism: Table, out_dir: Path, min_frames: int, config: dict, n_workers: int = 1,
                  overwrite: bool = True) -> dict:
    """Per-SCA median skies, several SCAs at once (each holds its whole stack: at most 8 in parallel); an
    existing sky file is reused unless ``overwrite``."""

    from concurrent.futures import ProcessPoolExecutor

    from astropy.io import fits

    from .background import median_sky_path

    skies, tasks = {}, []
    for sca in sorted(set(int(s) for s in grism["sca"])):
        files = [str(r["filepath"]) for r in grism if int(r["sca"]) == sca]
        if len(files) < max(min_frames, 2):
            continue
        path = median_sky_path(out_dir, sca)
        if path.exists() and not overwrite:
            skies[sca] = str(path)
        else:
            tasks.append({"sca": sca, "files": files, "out_dir": str(out_dir), "asdf": config.get("asdf", {})})
    n = max(1, min(int(n_workers or 1), 8, len(tasks)))
    if n == 1:
        results = [_median_sky_one(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n) as ex:
            results = list(ex.map(_median_sky_one, tasks))
    skies.update({t["sca"]: r for t, r in zip(tasks, results)})
    return {k: fits.getdata(v) for k, v in skies.items()}


def _prepare_worker(task: dict) -> dict:
    from ..imaging.astrometry import apply_wcs_correction
    from .background import subtract_background
    from .continuum import emline_map

    out = Path(task["output"])
    if out.exists() and not task["overwrite"]:
        return {"input": task["filepath"], "output": str(out), "status": "skipped_existing", "notes": ""}
    try:
        exposure = read_exposure(task["filepath"], wcs_from_truth=task["wcs_from_truth"], kind="grism", asdf_options=task.get("asdf"))
        from ..imaging.artifacts import mask_dq_flags
        from ..imaging.workflow import mask_artifacts

        n_dq = mask_dq_flags(exposure, task.get("dq_mask"))
        history = [f"{n_dq} DQ-flagged bad pixels masked"] if n_dq else []
        history += mask_artifacts(exposure, task.get("artifacts", {}), task.get("hot_mask"))
        if task["astrometry"]:
            exposure.header = apply_wcs_correction(exposure.header, task["astrometry"])
            history.append("direct-image astrometric solution applied")
        exposure.sci, notes, scattered = subtract_background(exposure.sci, task["sky"], task["bkg_cfg"])
        history.append(notes)
        if scattered is not None:
            from .background import SCATTERED_LIGHT

            exposure.dq = np.asarray(exposure.dq, np.uint32) | np.where(scattered, np.uint32(SCATTERED_LIGHT), np.uint32(0))
        if str(task["cont_cfg"].get("mode", "trace")) == "image":
            exposure.emline = emline_map(exposure.sci, task["cont_cfg"])
            history.append("continuum filtered along detector columns -> EMLINE")
        write_exposure(exposure, out, history=history)
        return {"input": task["filepath"], "output": str(out), "status": "completed", "notes": "; ".join(history)}
    except Exception as exc:  # noqa: BLE001
        return {"input": task["filepath"], "output": str(out), "status": "error", "notes": error_note(exc)}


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
        return {"input": task["prepared"], "output": task["output"], "status": "error", "notes": error_note(exc)}


def _contam_worker(task: dict) -> dict:
    from astropy.io import fits

    from .contamination import background_of_model, build_contamination, load_thumbnails
    from .sensitivity import Sensitivity
    from .trace import build_trace_model

    out = Path(task["prepared"].replace("_prep.fits", "_contam.fits"))
    if out.exists() and not task["overwrite"]:
        return {"input": task["prepared"], "output": str(out), "status": "skipped_existing", "notes": ""}
    try:
        with fits.open(task["prepared"], memmap=False) as hdul:
            header = hdul["SCI"].header.copy()
            sca = int(hdul[0].header["RG_SCA"])
            sci = np.asarray(hdul["SCI"].data, float)
            err = np.asarray(hdul["ERR"].data, float)
            shape = sci.shape
        extra = [(build_trace_model({**task["trace_cfg"], "order": o}).for_frame(task["prepared"]), Sensitivity({**task["sens_cfg"], "order": o}))
                 for o in task.get("extra_orders", [])]
        res = build_contamination(header, sca, task["catalog"], build_trace_model(task["trace_cfg"]).for_frame(task["prepared"]),
                                  Sensitivity(task["sens_cfg"]),
                                  shape=shape, zeropoint_ab=task["zeropoint"], mag_limit=task["mag_limit"], extra_orders=extra,
                                  sed_uncertainty=task["sed_uncertainty"], thumbnails=load_thumbnails(task.get("thumbnails")),
                                  morph_min_snr=task.get("morph_min_snr", 20.0), refine=task.get("refine"), sed=task.get("sed"), sci=sci, err=err,
                                  background=background_of_model(sci, task["bkg_cfg"]) if task.get("bkg_cfg") is not None else None)
        model, error, spectra = res["model"], res["error"], res["spectra"]
        spectra.write(spectra_path(task["prepared"]), format="ascii.ecsv", overwrite=True)
        hdu = fits.PrimaryHDU(model, header=header)
        hdu.header["BUNIT"] = "e-/s"
        hdu.header["ORDERS"] = (",".join(["1", *task.get("extra_orders", [])]), "spectral orders in the model")
        hdu.header["SEDUNC"] = (task["sed_uncertainty"], "fractional flat-f_nu SED uncertainty")
        hdu.header["NMORPH"] = (int(np.sum(spectra["morph"])), "sources dispersed with their direct-image cutout")
        hdu.header["NREFINE"] = (int(np.sum(spectra["refined"])), "sources with a fitted spectrum")
        hdu.header["NSED"] = (int(np.sum(spectra["sed"])), "sources with a photometric (multi-band) spectrum")
        hdu.header["BKGMATCH"] = (task.get("bkg_cfg") is not None, "model minus what the background step removes")
        hdu.header["COMMENT"] = "contamination model of all catalogued sources (spectra in *_contam_spectra.ecsv)"
        err = fits.ImageHDU(error, header=header, name="ERR")
        err.header["BUNIT"] = "e-/s"
        err.header["COMMENT"] = "1-sigma model uncertainty: sqrt(sum_i (eps_i m_i)^2)"
        fits.HDUList([hdu, err]).writeto(out, overwrite=True)
        return {"input": task["prepared"], "output": str(out), "status": "completed",
                "notes": f"model total {model.sum():.1f} e-/s; {int(np.sum(spectra['morph']))} with morphology, "
                         f"{int(np.sum(spectra['refined']))} refined"}
    except Exception as exc:  # noqa: BLE001
        return {"input": task["prepared"], "output": str(out), "status": "error", "notes": error_note(exc)}


def spectra_path(prepared) -> Path:
    """Per-frame table of the contamination model's source spectra (``*_contam_spectra.ecsv``)."""

    return Path(str(prepared).replace("_prep.fits", "_contam_spectra.ecsv"))


def thumbnails_for(direct_catalog) -> str | None:
    p = Path(direct_catalog).with_name(Path(direct_catalog).stem + "_thumbs.npz")
    return str(p) if p.exists() else None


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
                                       optimal=task.get("optimal", True), profile=task.get("profile", "direct")):
                    n += 1
            except Exception:  # noqa: BLE001 - a bad 2-D product only loses that source
                continue
    return {"n_written": n}


def write_roll_check(results, path) -> str:
    """``roll_check.ecsv`` (one row per extracted source) from the extract2d results; returns a status note."""

    from astropy.io import fits

    from .extract2d import roll_row

    rows = []
    for r in results:
        if r["status"] not in ("completed", "skipped_existing"):
            continue
        info = r if "roll_check" in r else None
        if info is None:
            try:
                info = roll_row(fits.getheader(r["output_file"]))
            except Exception:  # noqa: BLE001 - unreadable product: no row
                continue
        rows.append((int(r["source_id"]), info["n_frames"], info["roll_check"], info["roll_shift_pix"], info["roll_wave_um"]))
    if not rows:
        return ""
    t = Table(rows=rows, names=["ID", "n_frames", "roll_check", "roll_shift_pix", "roll_wave_um"], dtype=[int, int, str, float, float])
    t.sort("ID")
    t.meta["comment"] = "do the exposures agree on the strongest line (grism/rollcheck.py); shifts in native pixels"
    t.write(path, format="ascii.ecsv", overwrite=True)
    status = np.asarray(t["roll_check"])
    tested = np.isin(status, ["ok", "shift", "missing", "offtrace"])
    shifts = np.asarray(t["roll_shift_pix"], float)[np.isin(status, ["ok", "shift"])]
    note = "roll check: " + ", ".join(f"{k}={int((status == k).sum())}" for k in ("ok", "shift", "missing", "offtrace", "none", "single")
                                      if (status == k).any())
    if tested.any():
        note += f"; flagged {np.isin(status, ['shift', 'missing', 'offtrace']).sum() / tested.sum():.0%} of tested"
    if shifts.size:
        note += f"; median |shift| {np.median(shifts):.1f} px"
    return note


def _order0_index_task(task):
    from .line_search import order0_index

    return order0_index(*task)


def _order0_hit_task(task):
    from scipy.spatial import cKDTree

    from .line_search import order0_hits

    rows, index, radius = task
    trees = {name: (cKDTree(xy), ids) for name, (xy, ids) in index.items() if len(ids)}
    out = [False] * len(rows)
    by_file: dict = {}
    for i, (path, center_A, sid) in enumerate(rows):          # a source's candidates: one pass over its 2-D product
        by_file.setdefault((path, sid), []).append(i)
    for (path, sid), idx in by_file.items():
        try:
            for i, hit in zip(idx, order0_hits(path, [rows[i][1] for i in idx], trees, sid, radius)):
                out[i] = hit
        except Exception:  # noqa: BLE001
            pass
    return out


def _order0_flags(cand_t, dirs, trace_cfg, catalog, mag_limit: float, radius: float, n_workers: int) -> list[bool]:
    """Per candidate: does its line fall on another source's (brighter than ``mag_limit``) order-0 image?"""

    mags = {int(r["ID"]): float(r["mag_ab"]) for r in catalog if "mag_ab" in catalog.colnames}
    lists = sorted(dirs["source_lists"].glob("*_sources.ecsv"))
    index = {name: (xy, ids) for name, xy, ids in map_workers(_order0_index_task, [(str(p), trace_cfg, mags, mag_limit) for p in lists], n_workers)}
    rows = [(str(dirs["extract2d"] / str(r["file"]).replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")), float(r["center_A"]), int(r["ID"]))
            for r in cand_t]
    chunks = [rows[i:i + 400] for i in range(0, len(rows), 400)]
    return [v for part in map_workers(_order0_hit_task, [(c, index, radius) for c in chunks], n_workers) for v in part]


def catalog_zeropoint(configured, catalog_path) -> float:
    """The AB zero point (e-/s) of the group catalog's Kron fluxes: a number in the config, else the catalog's own
    (``mag_ab + 2.5 log10 kron_flux``, median: per-exposure zero points of the detection band, or a mapping)."""

    try:
        return float(configured)
    except (TypeError, ValueError):
        pass
    try:
        t = Table.read(catalog_path, format="ascii.ecsv")
        with np.errstate(invalid="ignore", divide="ignore"):
            zp = np.asarray(t["mag_ab"], float) + 2.5 * np.log10(np.asarray(t["kron_flux"], float))
        zp = zp[np.isfinite(zp)]
        return float(np.median(zp)) if zp.size else 26.435
    except Exception:  # noqa: BLE001 - no catalog yet
        return 26.435


def _line_search_chunk(task) -> list[tuple]:
    import re
    import warnings

    from .line_search import scattered_light_flags, search_candidates

    paths, estimator, edge_A, rank_cfg = task
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for path in paths:
            try:
                cands, _ = search_candidates(path, estimator=estimator, edge_A=edge_A, rank_cfg=rank_cfg)
            except Exception:  # noqa: BLE001
                continue
            if not cands:
                continue
            sid = int(re.search(r"_ID(\d+)_", Path(path).name).group(1))
            p2d = Path(path).parent.parent / "extract2d" / Path(path).name.replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")
            try:
                flags, frac = scattered_light_flags(p2d, [c["center_A"] for c in cands]) if p2d.exists() else ([False] * len(cands), 0.0)
            except Exception:  # noqa: BLE001
                flags, frac = [False] * len(cands), np.nan
            for c, flag in zip(cands, flags):
                rows.append((sid, Path(path).name, c["rank"], c["z"], c["anchor"], c["center_A"], c["fwhm_A"], c["snr"],
                             c["line_flux"], c["n_lines"], c["partners"], c["score"], c["score_eff"], c["contam_frac"],
                             bool(c["contam_edge"]), flag, frac, float(c.get("line_flux_tot", np.nan))))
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
        from .line_search import best_per_source

        cand = best_per_source(cand)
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

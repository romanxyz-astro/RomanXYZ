"""Manifest-driven imaging workflow for one group (SAPPHIRES imaging/workflow.py, slimmed).

Steps, each resumable:

``prepare``     read the direct rate image (fitting the WCS from truth for the
                Wang et al. sims) and subtract a two-pass Background2D (v0.3 options: a
                source mask grown with source size, optionally the deep-mosaic segmentation
                projected back, and an order-2 surface per SCA; then the detector-fixed
                dot / string / streak map from the per-SCA detector stacks, applied as NaN).
``astrometry``  DAOStarFinder + reference-catalog match; the solved shift and
                rotation are written per ``pair_key`` and applied to the
                prepared direct image (the grism step applies them to the
                partner grism exposure).
``catalog``     SEP detection per direct image, then a positional merge into
                one group catalog ``direct_catalog.ecsv`` that feeds the grism
                source lists (several bands: detected in one, photometry of all).
``mosaic``      one north-up mosaic per band at the native pixel scale from
                every exposure of the group (:mod:`.mosaic`); the source of the
                direct-image cut-outs in the 2-D products and plots.  ``mosaic.zp``:
                per-exposure zero-point normalisation + measured terms (:mod:`.zpterms`).
``deepcat``     (``imaging.deep_catalog``) the group catalogue from one deep
                multi-band detection stack on the mosaic grid with forced photometry in
                every band (:mod:`.deepcat`); with ``replace_direct`` it writes
                ``direct_catalog.ecsv`` + thumbnails, and step ``all`` then skips the
                single-exposure ``catalog`` / ``catalog-mosaic`` steps.

Without ``deep_catalog``, detection runs on the single exposures (merged on the sky), not on the mosaics.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.table import Table, vstack

from ..io import read_exposure, write_exposure
from ..parallel import map_workers
from ..status import error_note, status_row, write_status

VALID_STEPS = ["prepare", "astrometry", "catalog", "mosaic", "catalog-mosaic", "deepcat", "all"]


def truth_path(value) -> str:
    """The truth-table path of a manifest row, or "" (empty manifest cells read back masked, shown as '--')."""

    if value is None or np.ma.is_masked(value):
        return ""
    text = str(value).strip()
    return text if text and text != "--" and Path(text).exists() else ""


def imaging_dirs(output_dir: Path) -> dict[str, Path]:
    return {name: output_dir / name for name in ("prepared", "astrometry", "catalogs", "mosaics", "masks", "plots", "status")}


def run_imaging_group(group_manifest, output_root, config: dict, step: str = "all", run: bool = True,
                      overwrite: bool = False, n_workers: int = 1) -> dict:
    if step not in VALID_STEPS:
        raise ValueError(f"step must be one of {VALID_STEPS}")
    table = Table.read(group_manifest, format="ascii.ecsv") if not isinstance(group_manifest, Table) else group_manifest
    group_id = str(table["group_id"][0])
    output_dir = Path(output_root) / group_id / "imaging"
    dirs = imaging_dirs(output_dir)
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    cfg = config.get("imaging", {})
    direct = table[table["kind"] == "direct"]
    rows: list[dict] = []
    # exposures of different bands at one pointing share a pair key; the catalog keys them apart by band
    keys = [str(k) for k in direct["pair_key"]]
    if len(set(keys)) < len(keys) and "optical_element" in direct.colnames:
        keys = [f"{k}_{e}" for k, e in zip(keys, direct["optical_element"])]
    tasks = [
        {
            "filepath": str(row["filepath"]),
            "pair_key": str(row["pair_key"]),
            "exp_key": key,
            "truth_file": truth_path(row["truth_file"]),
            "prepared": str(dirs["prepared"] / (Path(str(row["filepath"])).stem + "_bkgsub.fits")),
            "catalog": str(dirs["catalogs"] / (Path(str(row["filepath"])).stem + "_cat.ecsv")),
            "plots": str(dirs["plots"]),
            "overwrite": overwrite,
            "cfg": cfg,
            "wcs_from_truth": bool(config.get("simulation", {}).get("wcs_from_truth", True)),
            "asdf": dict(config.get("asdf", {})),
            "sca": int(row["sca"]),
        }
        for row, key in zip(direct, keys)
    ]
    if not run:
        return {"group_id": group_id, "dirs": dirs, "planned": len(tasks)}

    if step in ("prepare", "all"):
        art = dict(cfg.get("artifacts", {}))
        if art.get("enabled", False):
            hot = (common_hot_pixel_files(table, dirs["prepared"].parent.parent / "hotpixels", art, config, n_workers=n_workers)
                   if art.get("common_hot_pixels", True) else recurring_hot_pixel_files(direct, dirs["prepared"], art, config, kind="direct"))
            for task in tasks:
                task["hot_mask"] = hot.get(int(direct[direct["filepath"] == task["filepath"]]["sca"][0]))
        smask = dict(cfg.get("background", {}).get("source_mask", {}))
        deep = None
        if smask.get("enabled", False) and smask.get("deep_mosaic"):
            from .srcmask import build_deep_mask

            mosaics = smask["deep_mosaic"] if isinstance(smask["deep_mosaic"], (list, tuple)) else [smask["deep_mosaic"]]
            base = Path(smask.get("deep_mask") or dirs["masks"] / "deep_mask.npy")
            deep = []
            for k, mos in enumerate(mosaics):       # one per band: the bands' pointings differ
                path = base if len(mosaics) == 1 else base.with_name(f"{base.stem}_{Path(str(mos)).stem.split('_')[0]}.npy")
                deep.append(str(build_deep_mask(mos, path, smask, n_workers=n_workers)))
                rows.append(status_row("deep-mask", str(mos), deep[-1], "completed", "grown deep-mosaic segmentation"))
        for task in tasks:
            task["deep_mask"] = deep
        for out in map_workers(_prepare_worker, tasks, n_workers):
            rows.append(status_row("prepare", out["input"], out["output"], out["status"], out["notes"]))
        ds = dict(art.get("detector_stack", {}))
        if art.get("enabled", False) and ds.get("enabled", False):
            maps = detector_artifact_files(direct, tasks, dirs["masks"], ds, deep, n_workers=n_workers, overwrite=overwrite)
            for sca, (path, info) in sorted(maps.items()):
                rows.append(status_row("detector-artifacts", f"SCA{sca:02d}", path, "completed",
                                       ", ".join(f"{k}={v}" for k, v in info.items() if k.endswith("_px") or k == "n_clusters")))
            app = [(t["prepared"], maps[t["sca"]][0]) for t in tasks if t["sca"] in maps and Path(t["prepared"]).exists()]
            for (prep, _), n in zip(app, map_workers(_apply_map_worker, app, n_workers)):
                rows.append(status_row("detector-artifacts-apply", prep, prep, "completed", f"{n} px masked"))

    offsets_path = dirs["astrometry"] / "astrometry_offsets.ecsv"
    if step in ("astrometry", "all"):
        ref = _reference_catalog(cfg.get("astrometry", {}), direct)
        for task in tasks:
            task["ref"] = ref
        results = map_workers(_astrometry_worker, tasks, n_workers)
        Table(rows=[r["row"] for r in results], names=list(results[0]["row"].keys()) if results else None).write(
            offsets_path, format="ascii.ecsv", overwrite=True)
        for out in results:
            rows.append(status_row("astrometry", out["input"], offsets_path, out["status"], out["notes"]))

    catalog_path = dirs["catalogs"] / "direct_catalog.ecsv"
    deep_cfg = dict(cfg.get("deep_catalog", {}))
    deep_replaces = bool(deep_cfg.get("enabled", False)) and bool(deep_cfg.get("replace_direct", True))
    if step == "catalog" or (step == "all" and not deep_replaces):
        for out in map_workers(_catalog_worker, tasks, n_workers):
            rows.append(status_row("catalog", out["input"], out["output"], out["status"], out["notes"]))
        from .confirm import covered, detection_frames, repeat_detections

        fb = [str(b).upper() for b in (cfg.get("fallback_bands") or [])]
        det_cfg_band = cfg.get("detection_band")
        det_cov = None
        if fb:
            bands_here = {str(r["optical_element"]).upper() for r in direct if "optical_element" in direct.colnames}
            det_name = detection_band(sorted(bands_here), det_cfg_band) if len(bands_here) > 1 else None
            if det_name:
                det_frames = detection_frames(direct, dirs["prepared"], dirs["catalogs"], det_name)
                det_cov = lambda ra, dec: covered(ra, dec, det_frames, edge_pix=float(cfg.get("fallback_edge_pix", 8.0)))  # noqa: E731
        merged = merge_catalogs([t["catalog"] for t in tasks], [t["exp_key"] for t in tasks],
                                match_arcsec=float(cfg.get("merge_radius_arcsec", 0.25)), det_band=det_cfg_band,
                                fallback_bands=fb, det_coverage=det_cov)
        rc = dict(cfg.get("repeat_confirmation", {}))
        if rc.get("enabled", True) and len(merged):
            kw = dict(match_arcsec=float(cfg.get("merge_radius_arcsec", 0.25)), edge_pix=float(rc.get("edge_pix", 8.0)),
                      min_cover=int(rc.get("min_cover", 3)), min_fraction=float(rc.get("min_fraction", 0.25)))
            repeat_detections(merged, detection_frames(direct, dirs["prepared"], dirs["catalogs"], merged.meta.get("detection_band")), **kw)
            fbk = np.asarray(merged["det_band"]).astype(str) != str(merged.meta.get("detection_band")) if "det_band" in merged.colnames else None
            if fbk is not None and fbk.any():
                # fallback sources: confirmed across the exposures of all fallback bands together (few per band)
                sub_t = merged[fbk]
                repeat_detections(sub_t, detection_frames(direct, dirs["prepared"], dirs["catalogs"], fb), **kw)
                for c in ("n_cover", "n_det", "repeat_confirmed"):
                    merged[c][fbk] = sub_t[c]
        ds = dict(cfg.get("artifacts", {}).get("detector_stack", {}))
        if ds.get("enabled", False) and len(merged):
            add_artifact_flags(merged, direct, dirs, ds)
        merged.write(catalog_path, format="ascii.ecsv", overwrite=True)
        from .catalog import merge_thumbnails

        merge_thumbnails(merged, {t["exp_key"]: t["catalog"] for t in tasks}, dirs["catalogs"] / "direct_catalog_thumbs.npz")
        if any(truth_path(v) for v in direct["truth_file"]) and len(merged):
            from ..simulation import match_catalog_to_truth

            match_catalog_to_truth(merged, direct).write(dirs["catalogs"] / "direct_catalog_truth.ecsv",
                                                         format="ascii.ecsv", overwrite=True)
        rows.append(status_row("catalog-merge", ",".join(t["catalog"] for t in tasks), catalog_path, "completed",
                               f"{len(merged)} unique sources"))

    mos_cfg = dict(cfg.get("mosaic", {}))
    if step == "mosaic" or (step == "all" and mos_cfg.get("enabled", True)):
        from .mosaic import build_mosaics

        prepared = [t["prepared"] for t in tasks if Path(t["prepared"]).exists()]
        try:
            paths = build_mosaics(prepared, dirs["mosaics"], n_workers=n_workers, scale_arcsec=mos_cfg.get("pixel_scale_arcsec"),
                                  preview_bin=int(mos_cfg.get("preview_bin", 8)), overwrite=overwrite,
                                  meta={"group": group_id}, combine=str(mos_cfg.get("combine", "mean")),
                                  clip={"min_n": mos_cfg.get("clip_min_n", 5), "nsig": mos_cfg.get("clip_sigma", 3.0),
                                        "frac": mos_cfg.get("clip_frac", 0.1), "tile": mos_cfg.get("clip_tile", 1024),
                                        "cache_dir": mos_cfg.get("cache_dir")},
                                  zp=dict(mos_cfg.get("zp") or {}))
            rows.append(status_row("mosaic", f"{len(prepared)} prepared exposures", dirs["mosaics"], "completed",
                                   f"bands {', '.join(paths)}"))
        except Exception as exc:  # noqa: BLE001
            rows.append(status_row("mosaic", f"{len(prepared)} prepared exposures", dirs["mosaics"], "error", error_note(exc)))

    cm_cfg = dict(cfg.get("catalog_mosaic", {}))
    if step == "catalog-mosaic" or (step == "all" and cm_cfg.get("enabled", False) and not deep_replaces):
        # v0.4: positions of bright/saturated sources and forced photometry from the band mosaics (.mosaic_phot)
        from .mosaic_phot import refine_catalog

        try:
            note = refine_catalog(catalog_path, dirs["mosaics"], dirs["prepared"],
                                  {**cm_cfg, "source_detection": dict(cfg.get("source_detection", {}))})
            rows.append(status_row("catalog-mosaic", str(dirs["mosaics"]), catalog_path, "completed", note))
        except Exception as exc:  # noqa: BLE001
            rows.append(status_row("catalog-mosaic", str(dirs["mosaics"]), catalog_path, "error", error_note(exc)))

    if step == "deepcat" or (step == "all" and deep_cfg.get("enabled", False)):
        from .deepcat import build_deep_catalog

        try:
            res = build_deep_catalog([dirs["mosaics"]], dirs["catalogs"], deep_cfg,
                                     n_workers=int(deep_cfg.get("n_workers") or n_workers))
            rows.append(status_row("deepcat", str(dirs["mosaics"]), res["catalog"], "completed",
                                   f"{res['n']} sources ({res['n_detected']} detected), field {res['field_tag']}, "
                                   f"aperture corrections {', '.join(f'{b} {v:.3f}' for b, v in res['apcor'].items())}"))
        except Exception as exc:  # noqa: BLE001
            rows.append(status_row("deepcat", str(dirs["mosaics"]), str(dirs["catalogs"]), "error", error_note(exc)))

    write_status(rows, dirs["status"] / "imaging_status.ecsv")
    return {"group_id": group_id, "dirs": dirs, "catalog": catalog_path, "offsets": offsets_path, "status": rows}


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------


def _prepare_worker(task: dict) -> dict:
    from .background import background_subtract

    out = Path(task["prepared"])
    if out.exists() and not task["overwrite"]:
        return {"input": task["filepath"], "output": str(out), "status": "skipped_existing", "notes": ""}
    try:
        exposure = read_exposure(task["filepath"], wcs_from_truth=task["wcs_from_truth"], asdf_options=task.get("asdf"))
        notes = mask_artifacts(exposure, dict(task["cfg"].get("artifacts", {})), task.get("hot_mask"))
        bcfg = dict(task["cfg"].get("background", {}))
        big = None
        smask = dict(bcfg.get("source_mask", {}))
        if smask.get("enabled", False):
            from .srcmask import own_grown_mask, project_deep_mask

            good = np.isfinite(exposure.sci)
            seg_img = exposure.sci
            nch = int(bcfg.get("one_over_f_channels", 0) or 0)
            if nch > 0 or bcfg.get("one_over_f_columns", False):
                # segment a destriped copy: on the raw frame the 1/f stripes (strong in F146) are segmented and grown
                # into most of the detector, and the 1/f fit below is then left with too few pixels
                from ..destripe import destripe

                seg_img, _, _ = destripe(exposure.sci - np.nanmedian(exposure.sci[good]), good=good, n_channels=max(nch, 1),
                                         columns=bool(bcfg.get("one_over_f_columns", False)),
                                         method=str(bcfg.get("one_over_f_method", "median")),
                                         window=int(bcfg.get("one_over_f_window", 65)))
            own = own_grown_mask(seg_img, good, smask)
            big = own.copy()
            for dm in task.get("deep_mask") or []:
                big |= project_deep_mask(dm, exposure.wcs.celestial, exposure.sci.shape)
            notes.append(f"grown source mask {100 * own.mean():.1f}% (own) / {100 * big.mean():.1f}% (+ deep) of the detector")
        model, sub = background_subtract(exposure.sci, bcfg, extra_mask=big, stripe_mask=None if big is None else own)
        exposure.sci = sub.astype(np.float32)
        notes.append(f"{'2-D polynomial background' if bcfg.get('method') == 'poly' else 'Background2D'} subtracted "
                     f"(median level {np.nanmedian(model):.4f} e-/s)")
        write_exposure(exposure, out, history=notes)
        return {"input": task["filepath"], "output": str(out), "status": "completed", "notes": "; ".join(notes)}
    except Exception as exc:  # noqa: BLE001 - recorded in the status table
        return {"input": task["filepath"], "output": str(out), "status": "error", "notes": error_note(exc)}


def _apply_map_worker(task):
    from astropy.io import fits

    from .artifacts import apply_artifact_map

    return apply_artifact_map(task[0], fits.getdata(task[1]))


def _detector_stack_task(task):
    import json

    from astropy.io import fits

    from .artifacts import classify_detector_stack, detector_stack

    stack, fixed, bad, npt = detector_stack(task["frames"], task["cfg"])
    amap, info = classify_detector_stack(stack, fixed, task["cfg"], task["regions"], bad=bad)
    info["n_pointings"], info["n_exposures"] = npt, len(task["frames"])
    hdr = fits.Header()
    hdr["BITS"] = ("1 dot, 2 string, 4 streak, 8 cold", "detector artifact classes")
    fits.HDUList([fits.PrimaryHDU(amap, hdr), fits.ImageHDU(stack, name="STACK"),
                  fits.ImageHDU(fixed.astype(np.uint8), name="FIXED")]).writeto(task["out"], overwrite=True)
    Path(task["out"]).with_suffix(".json").write_text(json.dumps(info, indent=1, default=float))
    return task["sca"], task["out"], info


def detector_artifact_files(direct: Table, tasks: list, out_dir: Path, ds: dict, deep_mask=None, n_workers: int = 1,
                            overwrite: bool = False) -> dict:
    """Detector-fixed dot / string / streak map per SCA (:mod:`.artifacts`) from the prepared direct exposures of
    all bands, ``<out_dir>/artifacts_SCAxx.fits`` (+ ``.json`` summary); ``{sca: (path, info)}``."""

    import json

    from .artifacts import cluster_pointings

    pt = cluster_pointings(direct["ra_center"], direct["dec_center"], float(ds.get("pointing_tol_deg", 0.005)))
    by_path = {str(r["filepath"]): int(p) for r, p in zip(direct, pt)}
    cfg = {k: v for k, v in ds.items() if k not in ("enabled", "regions")}
    out, todo = {}, []
    for sca in sorted({t["sca"] for t in tasks}):
        path = Path(out_dir) / f"artifacts_SCA{sca:02d}.fits"
        frames = [{"path": t["prepared"], "pointing": by_path[t["filepath"]], "deep_mask": deep_mask}
                  for t in tasks if t["sca"] == sca and Path(t["prepared"]).exists()]
        if len(frames) < 3:
            continue
        if path.exists() and path.with_suffix(".json").exists() and not overwrite:
            out[sca] = (str(path), json.loads(path.with_suffix(".json").read_text()))
            continue
        regions = [r for r in ds.get("regions", []) or [] if int(r.get("sca", -1)) == sca]
        todo.append({"sca": sca, "frames": frames, "cfg": cfg, "regions": regions, "out": str(path)})
    # ~3 GB per SCA (all exposures of the SCA in memory)
    for sca, path, info in map_workers(_detector_stack_task, todo, max(1, min(int(n_workers), int(ds.get("max_workers", 9))))):
        out[sca] = (path, info)
    return out


def add_artifact_flags(merged: Table, direct: Table, dirs: dict, ds: dict) -> Table:
    """``artifact_flag`` (uint8, bits 1 dot / 2 string / 4 streak): the source's radius (``flag_radius_scale`` x
    flux_radius, ``flag_min_radius``..``flag_max_radius`` px) overlaps a masked artifact region in any direct exposure
    covering it.  In place; IDs unchanged."""

    from .artifacts import artifact_flags

    maps = {int(p.stem[-2:]): str(p) for p in Path(dirs["masks"]).glob("artifacts_SCA??.fits")}
    frames = [(str(dirs["prepared"] / (Path(str(r["filepath"])).stem + "_bkgsub.fits")), int(r["sca"])) for r in direct]
    fr = np.asarray(merged["flux_radius"], float) if "flux_radius" in merged.colnames else np.zeros(len(merged))
    radius = np.clip(float(ds.get("flag_radius_scale", 2.0)) * np.nan_to_num(fr, nan=0.0), float(ds.get("flag_min_radius", 3.0)),
                     float(ds.get("flag_max_radius", 50.0)))
    merged["artifact_flag"] = artifact_flags(merged["RA"], merged["DEC"], radius, frames, maps)
    merged.meta["artifact_flag"] = "bits: 1 detector dot (group), 2 string, 4 streak/claw, 8 cold pixel; within the source radius in any covering exposure"
    return merged


def recurring_hot_pixel_files(table: Table, out_dir: Path, art: dict, config: dict, kind: str) -> dict:
    """Recurring hot-pixel mask per SCA (two or more exposures), written as ``hotpixels_<kind>_SCAxx.fits``; ``{sca: path}``."""

    from astropy.io import fits

    from .artifacts import recurring_hot_pixels

    out = {}
    for sca in sorted(set(int(v) for v in table["sca"])):
        rows = table[table["sca"] == sca]
        if len(rows) < 2:
            continue
        imgs = [read_exposure(str(r["filepath"]), wcs_from_truth=bool(config.get("simulation", {}).get("wcs_from_truth", True)),
                              asdf_options=dict(config.get("asdf", {}))).sci for r in rows]
        mask = recurring_hot_pixels(imgs, sigma=float(art.get("sigma", 5.0)), max_area=int(art.get("max_area", 4)),
                                    num_shot=art.get("num_shot"))
        path = Path(out_dir) / f"hotpixels_{kind}_SCA{sca:02d}.fits"
        fits.writeto(path, mask.astype(np.uint8), overwrite=True)
        out[sca] = str(path)
    return out


def _common_hot_task(task):
    from astropy.io import fits

    from .artifacts import common_hot_pixels

    imgs = [read_exposure(f, wcs_from_truth=task["wcs_from_truth"], asdf_options=task["asdf"]).sci for f in task["files"]]
    mask = common_hot_pixels(imgs, task["kinds"], sigma=float(task["art"].get("sigma", 5.0)), max_area=int(task["art"].get("hot_max_area", 5)),
                             num_shot=task["art"].get("num_shot"), both_kinds=bool(task["art"].get("both_kinds", True)))
    fits.writeto(task["out"], mask.astype(np.uint8), overwrite=True)
    return task["sca"], task["out"], int(mask.sum())


def common_hot_pixel_files(table: Table, out_dir: Path, art: dict, config: dict, overwrite: bool = False, n_workers: int = 1) -> dict:
    """SAPPHIRES-style common hot-pixel mask per SCA from *all* exposures of the group (direct and grism),
    ``<out_dir>/hotpixels_common_SCAxx.fits``, built once and shared by the imaging and grism chains; ``{sca: path}``."""

    from ..parallel import map_workers

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks, out = [], {}
    for sca in sorted(set(int(v) for v in table["sca"])):
        rows = table[table["sca"] == sca]
        path = out_dir / f"hotpixels_common_SCA{sca:02d}.fits"
        if len(rows) < 2:
            continue
        if path.exists() and not overwrite:
            out[sca] = str(path)
            continue
        tasks.append({"sca": sca, "files": [str(r["filepath"]) for r in rows], "kinds": [str(r["kind"]) for r in rows],
                      "out": str(path), "art": art, "wcs_from_truth": bool(config.get("simulation", {}).get("wcs_from_truth", True)),
                      "asdf": dict(config.get("asdf", {}))})
    for sca, path, _n in map_workers(_common_hot_task, tasks, n_workers):
        out[sca] = path
    return out


def mask_artifacts(exposure, art: dict, hot_mask_path=None) -> list[str]:
    """Mask spikes (and recurring hot pixels, when a mask file is given) in place; returns history notes."""

    if not art.get("enabled", False):
        return []
    from astropy.io import fits

    from .artifacts import apply_mask, spike_mask

    mask = spike_mask(exposure.sci, good=(exposure.dq & 1) == 0, sigma=float(art.get("sigma", 5.0)),
                      max_area=int(art.get("max_area", 4)), sharpness=float(art.get("sharpness", 5.0)), grow=int(art.get("grow", 1)))
    if not art.get("spikes", True):
        mask[:] = False
    notes = [f"artifacts: {int(mask.sum())} spike pixels masked"]
    if art.get("jump_mask", False):
        from .artifacts import jump_pixel_mask

        from .artifacts import hot_islands

        # only where the jump is also a compact island: Roman's undersampled star cores trip the difference test
        jm = jump_pixel_mask(exposure.sci, kernel=int(art.get("jump_kernel", 7)), positive=float(art.get("jump_positive", 9000.0)),
                             negative=float(art.get("jump_negative", -5000.0))) & hot_islands(exposure.sci, sigma=float(art.get("sigma", 5.0)))
        mask |= jm
        notes.append(f"{int(jm.sum())} jump pixels masked")
    if hot_mask_path:
        hot = fits.getdata(hot_mask_path).astype(bool)
        mask |= hot
        notes.append(f"{int(hot.sum())} recurring hot pixels masked")
    apply_mask(exposure, mask)
    return notes


def _reference_catalog(cfg: dict, direct: Table):
    from .astrometry import read_reference_coordinates, reference_from_truth

    if not cfg.get("enabled", True):          # astrometry off: do not read (or require) the reference catalog
        return None
    path = cfg.get("reference_catalog")
    if path and str(path) != "truth":
        return read_reference_coordinates(path)
    if str(path) == "truth" or path is None:
        truth = [truth_path(v) for v in direct["truth_file"] if truth_path(v)]
        if truth:
            ref = reference_from_truth(truth, mag_max=float(cfg.get("truth_mag_max", 22.0)))
            return np.asarray(ref["ra"]), np.asarray(ref["dec"])
    return None


def _astrometry_worker(task: dict) -> dict:
    from astropy.io import fits

    from .astrometry import apply_wcs_correction, detect_point_sources, solve_astrometric_offset

    cfg = task["cfg"].get("astrometry", {})
    row = {"pair_key": task["pair_key"], "file": Path(task["prepared"]).name, "n_detected": 0, "n_match": 0,
           "dRA": 0.0, "dDEC": 0.0, "dRA_err": 0.0, "dDEC_err": 0.0, "theta": 0.0, "theta_err": 0.0,
           "residual_rms_arcsec": np.nan, "status": "passthrough", "notes": ""}
    if task.get("ref") is None or not cfg.get("enabled", True):
        row["notes"] = "no reference catalog; WCS left unchanged"
        return {"input": task["prepared"], "row": row, "status": "skipped", "notes": row["notes"]}
    try:
        with fits.open(task["prepared"], memmap=False) as hdul:
            sci = np.asarray(hdul["SCI"].data, dtype=float)
            header = hdul["SCI"].header.copy()
        sources = detect_point_sources(sci, header, cfg)
        from astropy.wcs import WCS

        ny, nx = sci.shape
        center = WCS(header).pixel_to_world_values((nx - 1) / 2.0, (ny - 1) / 2.0)
        solution = solve_astrometric_offset(task["prepared"], sources, task["ref"][0], task["ref"][1],
                                            plots_dir=task["plots"], config=cfg, center=center,
                                            plot_label=f"{task['pair_key']}_direct")
        row.update({k: solution[k] for k in solution if k in row})
        row["status"] = "solved"
        if cfg.get("apply", True):
            with fits.open(task["prepared"], mode="update", memmap=False) as hdul:
                for ext in ("SCI", "ERR"):
                    hdul[ext].header = apply_wcs_correction(hdul[ext].header, solution)
                hdul.flush()
        return {"input": task["prepared"], "row": row, "status": "completed",
                "notes": f"dRA={row['dRA']:.4f}\" dDEC={row['dDEC']:.4f}\" theta={row['theta']:.5f} N={row['n_match']}"}
    except Exception as exc:  # noqa: BLE001 - SAPPHIRES fallback_uncorrected behaviour
        row["notes"] = f"astrometry failed, WCS passed through: {exc}"
        return {"input": task["prepared"], "row": row, "status": "passthrough", "notes": row["notes"]}


def _catalog_worker(task: dict) -> dict:
    from astropy.io import fits

    from .catalog import build_direct_catalog

    out = Path(task["catalog"])
    try:
        with fits.open(task["prepared"], memmap=False) as hdul:
            sci = np.asarray(hdul["SCI"].data, dtype=float)
            header = hdul["SCI"].header
            band = str(hdul[0].header.get("RG_ELEM", "") or "")
            det_cfg = dict(task["cfg"].get("source_detection", {}))
            det_cfg["zeropoint_ab"] = exposure_zeropoint(det_cfg.get("zeropoint_ab"), band, hdul[0].header.get("RG_ZP"))
            dq = np.asarray(hdul["DQ"].data) if "DQ" in hdul else None
            build_direct_catalog(sci, header, out, config=det_cfg, overwrite=task["overwrite"], dq=dq)
        cat = Table.read(out, format="ascii.ecsv")
        if "band" not in cat.colnames:
            cat["band"] = [band] * len(cat)
            cat.write(out, format="ascii.ecsv", overwrite=True)
        rej = cat.meta.get("n_rejected") or {}
        note = f"{len(cat)} sources" + (f" (rejected: {rej.get('single_pixel_peak', 0)} single-pixel peaks, "
                                         f"{rej.get('few_raw_pixels', 0)} with < min_raw_pixels)" if rej else "")
        return {"input": task["prepared"], "output": str(out), "status": "completed", "notes": note}
    except Exception as exc:  # noqa: BLE001
        return {"input": task["prepared"], "output": str(out), "status": "error", "notes": error_note(exc)}


def exposure_zeropoint(configured, band: str, header_zp):
    """AB zero point (e-/s) of one direct exposure: a number in the config wins; a {band: zp} mapping is looked up;
    ``null`` / ``auto`` take the exposure's own value (``RG_ZP``, from its L2 photometry keywords)."""

    if isinstance(configured, dict):
        configured = configured.get(band, configured.get(band.upper()))
    if configured is not None and str(configured).lower() != "auto":
        return float(configured)
    return float(header_zp) if header_zp not in (None, "") else None


#: Roman imaging band pivots (um), for choosing the detection band nearest the grism
BAND_PIVOT_UM = {"F062": 0.620, "F087": 0.869, "F106": 1.060, "F129": 1.293, "F146": 1.464, "F158": 1.577,
                 "F184": 1.842, "F213": 2.125}


def detection_band(bands, configured=None, grism_um: float = 1.45) -> str:
    """The band the group catalog detects in: ``imaging.detection_band`` if given, else the band nearest the
    grism's centre (a flat-f_nu contamination model is best normalised there)."""

    bands = sorted(set(bands))
    if configured and configured in bands:
        return configured
    return min(bands, key=lambda b: abs(BAND_PIVOT_UM.get(str(b).upper(), 99.0) - grism_um)) if bands else ""


def merge_catalogs(paths: list[str], pair_keys: list[str], match_arcsec: float = 0.25, det_band=None,
                   fallback_bands=None, det_coverage=None, fallback_match_arcsec: float = 1.0) -> Table:
    """One group catalog.  Single band: the per-exposure catalogs concatenated, the highest-S/N detection of each
    source kept.  Several bands: that for the detection band (:func:`detection_band`), plus ``mag_<band>``,
    ``snr_<band>``, ``flux_<band>`` (Kron) of every band from the positional match of its own merged catalog.

    ``fallback_bands`` (ordered, e.g. the bands nearest the detection band first) with ``det_coverage(ra, dec) -> n``:
    where no detection-band frame covers the sky, that band's sources are added (not within ``fallback_match_arcsec``
    of a source already in), numbered after the detection-band sources so those keep their IDs; ``det_band`` names
    the band each source was detected in."""

    tables = []
    for path, key in zip(paths, pair_keys):
        if Path(path).exists():
            t = Table.read(path, format="ascii.ecsv")
            if len(t):
                t["src_exposure"] = key
                tables.append(t)
    bands = sorted({str(b) for t in tables for b in (t["band"] if "band" in t.colnames else [""])})
    if len(bands) <= 1:
        return _merge_one(tables, match_arcsec)
    det = detection_band(bands, det_band)
    by_band = {b: _merge_one([t for t in tables if "band" in t.colnames and str(t["band"][0]) == b], match_arcsec) for b in bands}
    merged = by_band[det]
    merged["det_band"] = det
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    n_det_band, added = len(merged), {}
    for b in [str(x).upper() for x in (fallback_bands or [])]:
        t = by_band.get(b)
        if b == det or t is None or not len(t) or det_coverage is None:
            continue
        out = np.asarray(det_coverage(t["RA"], t["DEC"])) == 0
        if len(merged):
            _, sep, _ = SkyCoord(t["RA"], t["DEC"], unit="deg").match_to_catalog_sky(SkyCoord(merged["RA"], merged["DEC"], unit="deg"))
            out &= sep > fallback_match_arcsec * u.arcsec
        add = t[out]
        if not len(add):
            continue
        add["det_band"] = b
        add["ID"] = np.arange(len(merged) + 1, len(merged) + len(add) + 1)
        merged = vstack([merged, add], metadata_conflicts="silent")
        added[b] = len(add)
    merged.meta["detection_band"] = det
    merged.meta["bands"] = bands
    if added:
        merged.meta["fallback_bands"] = {"detection_band_sources": n_det_band, "added": added,
                                         "rule": f"outside every {det} frame, > {fallback_match_arcsec:g}\" from a source already in"}

    c0 = SkyCoord(merged["RA"], merged["DEC"], unit="deg")
    for b, t in by_band.items():
        name = b.lower()
        mag, snr, flux = (np.full(len(merged), np.nan) for _ in range(3))
        if len(t):
            idx, sep, _ = c0.match_to_catalog_sky(SkyCoord(t["RA"], t["DEC"], unit="deg"))
            ok = sep < match_arcsec * u.arcsec
            for arr, col in ((mag, "mag_ab"), (snr, "snr"), (flux, "kron_flux")):
                if col in t.colnames:
                    arr[ok] = np.asarray(t[col], float)[idx[ok]]
        merged[f"mag_{name}"], merged[f"snr_{name}"], merged[f"flux_{name}"] = mag, snr, flux
    return merged


def _merge_one(tables: list, match_arcsec: float) -> Table:
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    tables = [t.copy() for t in tables]
    for t in tables:
        if "ID" in t.colnames:
            t.rename_column("ID", "exp_id")
    if not tables:
        return Table(names=["ID", "RA", "DEC"], dtype=[int, float, float])
    merged = vstack(tables, metadata_conflicts="silent")
    merged.meta = {}
    snr = np.nan_to_num(np.asarray(merged["snr"], dtype=float), nan=-1.0)
    merged = merged[np.argsort(-snr)]
    coord = SkyCoord(merged["RA"], merged["DEC"], unit="deg")
    keep = np.ones(len(merged), dtype=bool)
    idx1, idx2, _, _ = coord.search_around_sky(coord, match_arcsec * u.arcsec)
    for i, j in zip(idx1, idx2):
        if j > i and keep[i]:
            keep[j] = False
    merged = merged[keep]
    merged.add_column(np.arange(1, len(merged) + 1), name="ID", index=0)
    return merged

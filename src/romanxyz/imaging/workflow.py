"""Manifest-driven imaging workflow for one group (SAPPHIRES imaging/workflow.py, slimmed).

Steps, each resumable:

``prepare``     read the direct rate image (fitting the WCS from truth for the
                Wang et al. sims) and subtract a two-pass Background2D.
``astrometry``  DAOStarFinder + reference-catalog match; the solved shift and
                rotation are written per ``pair_key`` and applied to the
                prepared direct image (the grism step applies them to the
                partner grism exposure).
``catalog``     SEP detection per direct image, then a positional merge into
                one group catalog ``direct_catalog.ecsv`` that feeds the grism
                source lists (several bands: detected in one, photometry of all).
``mosaic``      one north-up mosaic per band at the native pixel scale from
                every exposure of the group (:mod:`.mosaic`); the source of the
                direct-image cut-outs in the 2-D products and plots.

Detection runs on the single exposures (merged on the sky), not on the mosaics.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.table import Table, vstack

from ..io import read_exposure, write_exposure
from ..parallel import map_workers
from ..status import error_note, status_row, write_status

VALID_STEPS = ["prepare", "astrometry", "catalog", "mosaic", "all"]


def truth_path(value) -> str:
    """The truth-table path of a manifest row, or "" (empty manifest cells read back masked, shown as '--')."""

    if value is None or np.ma.is_masked(value):
        return ""
    text = str(value).strip()
    return text if text and text != "--" and Path(text).exists() else ""


def imaging_dirs(output_dir: Path) -> dict[str, Path]:
    return {name: output_dir / name for name in ("prepared", "astrometry", "catalogs", "mosaics", "plots", "status")}


def run_imaging_group(group_manifest, output_root, config: dict, step: str = "all", run: bool = True,
                      overwrite: bool = False, n_workers: int = 1) -> dict:
    if step not in VALID_STEPS:
        raise ValueError(f"step must be one of {VALID_STEPS}")
    from ..restricted import enforce

    enforce({**config, "output_root": str(output_root)})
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
        for out in map_workers(_prepare_worker, tasks, n_workers):
            rows.append(status_row("prepare", out["input"], out["output"], out["status"], out["notes"]))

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
    if step in ("catalog", "all"):
        for out in map_workers(_catalog_worker, tasks, n_workers):
            rows.append(status_row("catalog", out["input"], out["output"], out["status"], out["notes"]))
        merged = merge_catalogs([t["catalog"] for t in tasks], [t["exp_key"] for t in tasks],
                                match_arcsec=float(cfg.get("merge_radius_arcsec", 0.25)), det_band=cfg.get("detection_band"))
        rc = dict(cfg.get("repeat_confirmation", {}))
        if rc.get("enabled", True) and len(merged):
            from .confirm import detection_frames, repeat_detections

            repeat_detections(merged, detection_frames(direct, dirs["prepared"], dirs["catalogs"], merged.meta.get("detection_band")),
                              match_arcsec=float(cfg.get("merge_radius_arcsec", 0.25)), edge_pix=float(rc.get("edge_pix", 8.0)),
                              min_cover=int(rc.get("min_cover", 3)), min_fraction=float(rc.get("min_fraction", 0.25)))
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
                                  meta={"group": group_id})
            rows.append(status_row("mosaic", f"{len(prepared)} prepared exposures", dirs["mosaics"], "completed",
                                   f"bands {', '.join(paths)}"))
        except Exception as exc:  # noqa: BLE001
            rows.append(status_row("mosaic", f"{len(prepared)} prepared exposures", dirs["mosaics"], "error", error_note(exc)))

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
        model, sub = background_subtract(exposure.sci, task["cfg"].get("background", {}))
        exposure.sci = sub.astype(np.float32)
        notes.append(f"Background2D subtracted (median level {np.nanmedian(model):.4f} e-/s)")
        write_exposure(exposure, out, history=notes)
        return {"input": task["filepath"], "output": str(out), "status": "completed", "notes": "; ".join(notes)}
    except Exception as exc:  # noqa: BLE001 - recorded in the status table
        return {"input": task["filepath"], "output": str(out), "status": "error", "notes": error_note(exc)}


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


def merge_catalogs(paths: list[str], pair_keys: list[str], match_arcsec: float = 0.25, det_band=None) -> Table:
    """One group catalog.  Single band: the per-exposure catalogs concatenated, the highest-S/N detection of each
    source kept.  Several bands: that for the detection band (:func:`detection_band`), plus ``mag_<band>``,
    ``snr_<band>``, ``flux_<band>`` (Kron) of every band from the positional match of its own merged catalog."""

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
    merged.meta["detection_band"] = det
    merged.meta["bands"] = bands
    from astropy.coordinates import SkyCoord
    import astropy.units as u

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

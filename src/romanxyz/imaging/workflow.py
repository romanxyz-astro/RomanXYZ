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
                source lists.

Drizzled mosaics (SAPPHIRES Image3) are not needed for single-visit Roman
data; per-exposure catalogs are merged on the sky instead.
"""

from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack

from ..io import read_exposure, write_exposure
from ..parallel import map_workers
from ..status import status_row, write_status

VALID_STEPS = ["prepare", "astrometry", "catalog", "all"]


def truth_path(value) -> str:
    """The truth-table path of a manifest row, or "" (empty manifest cells read back masked, shown as '--')."""

    if value is None or np.ma.is_masked(value):
        return ""
    text = str(value).strip()
    return text if text and text != "--" and Path(text).exists() else ""


def imaging_dirs(output_dir: Path) -> dict[str, Path]:
    return {name: output_dir / name for name in ("prepared", "astrometry", "catalogs", "plots", "status")}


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
    tasks = [
        {
            "filepath": str(row["filepath"]),
            "pair_key": str(row["pair_key"]),
            "truth_file": truth_path(row["truth_file"]),
            "prepared": str(dirs["prepared"] / (Path(str(row["filepath"])).stem + "_bkgsub.fits")),
            "catalog": str(dirs["catalogs"] / (Path(str(row["filepath"])).stem + "_cat.ecsv")),
            "plots": str(dirs["plots"]),
            "overwrite": overwrite,
            "cfg": cfg,
            "wcs_from_truth": bool(config.get("simulation", {}).get("wcs_from_truth", True)),
        }
        for row in direct
    ]
    if not run:
        return {"group_id": group_id, "dirs": dirs, "planned": len(tasks)}

    if step in ("prepare", "all"):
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
        merged = merge_catalogs([t["catalog"] for t in tasks], [t["pair_key"] for t in tasks],
                                match_arcsec=float(cfg.get("merge_radius_arcsec", 0.25)))
        merged.write(catalog_path, format="ascii.ecsv", overwrite=True)
        if any(truth_path(v) for v in direct["truth_file"]) and len(merged):
            from ..simulation import match_catalog_to_truth

            match_catalog_to_truth(merged, direct).write(dirs["catalogs"] / "direct_catalog_truth.ecsv",
                                                         format="ascii.ecsv", overwrite=True)
        rows.append(status_row("catalog-merge", ",".join(t["catalog"] for t in tasks), catalog_path, "completed",
                               f"{len(merged)} unique sources"))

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
        exposure = read_exposure(task["filepath"], wcs_from_truth=task["wcs_from_truth"])
        model, sub = background_subtract(exposure.sci, task["cfg"].get("background", {}))
        exposure.sci = sub.astype(np.float32)
        write_exposure(exposure, out, history=[f"Background2D subtracted (median level {np.nanmedian(model):.4f} e-/s)"])
        return {"input": task["filepath"], "output": str(out), "status": "completed",
                "notes": f"background median {np.nanmedian(model):.4f} e-/s"}
    except Exception as exc:  # noqa: BLE001 - recorded in the status table
        return {"input": task["filepath"], "output": str(out), "status": "error", "notes": f"{exc}; {traceback.format_exc(limit=2)}"}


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
            build_direct_catalog(sci, header, out, config=task["cfg"].get("source_detection", {}), overwrite=task["overwrite"])
        n = len(Table.read(out, format="ascii.ecsv"))
        return {"input": task["prepared"], "output": str(out), "status": "completed", "notes": f"{n} sources"}
    except Exception as exc:  # noqa: BLE001
        return {"input": task["prepared"], "output": str(out), "status": "error", "notes": f"{exc}; {traceback.format_exc(limit=2)}"}


def merge_catalogs(paths: list[str], pair_keys: list[str], match_arcsec: float = 0.25) -> Table:
    """Concatenate per-exposure catalogs and keep the highest-S/N detection of each source."""

    from astropy.coordinates import SkyCoord
    import astropy.units as u

    tables = []
    for path, key in zip(paths, pair_keys):
        if not Path(path).exists():
            continue
        table = Table.read(path, format="ascii.ecsv")
        if len(table) == 0:
            continue
        table["src_exposure"] = key
        table.rename_column("ID", "exp_id")
        tables.append(table)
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

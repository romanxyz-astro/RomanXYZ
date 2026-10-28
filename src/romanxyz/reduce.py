"""Top-level driver: scan -> group -> imaging -> grism (after SAPPHIRES reduce.py)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from astropy.table import Table

from .grouping import assign_groups, write_group_products
from .metadata import scan_rate_files
from .parallel import default_workers


def scan(config: dict) -> dict:
    output_root = Path(config["output_root"])
    found = scan_rate_files(config["input_roots"], config.get("file_patterns"))
    if len(found) == 0:
        roots = config["input_roots"] if isinstance(config["input_roots"], (list, tuple)) else [config["input_roots"]]
        lines = [f"  {r}  ({'exists' if Path(str(r)).expanduser().is_dir() else 'NO SUCH DIRECTORY'})" for r in roots] or ["  (none)"]
        raise ValueError("No input images found.\ninput_roots (relative paths are taken from the config file's folder):\n"
                         + "\n".join(lines) + f"\nfile_patterns: {list(config.get('file_patterns') or [])} (searched recursively)")
    manifest = assign_groups(found,
                             radius_arcmin=float(config.get("grouping", {}).get("radius_arcmin", 30.0)),
                             mode=str(config.get("grouping", {}).get("mode", "auto")))
    return write_group_products(manifest, output_root)


def run_reduce(config: dict, groups: list[str] | None = None, steps=("imaging", "grism"), overwrite: bool = False,
               n_workers: int | None = None, scas: list[int] | None = None) -> list[dict]:
    from .grism.workflow import run_grism_group
    from .imaging.workflow import run_imaging_group

    from .restricted import enforce

    enforce(config)  # restricted calibration assets -> outputs must stay under the restricted root
    n_workers = int(n_workers or config.get("n_workers") or default_workers())
    output_root = Path(config["output_root"])
    group_paths = scan(config)
    summaries = []
    for group_id, path in group_paths.items():
        if groups and not any(g in group_id for g in groups):
            continue
        table = Table.read(path, format="ascii.ecsv")
        if scas:
            table = table[[int(s) in scas for s in table["sca"]]]
        timings = {}
        external = config.get("direct_catalog")
        if external:
            # SAPPHIRES --direct-catalog: an existing catalog replaces the imaging stage.
            import shutil

            cat_dir = output_root / group_id / "imaging" / "catalogs"
            cat_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(external, cat_dir / "direct_catalog.ecsv")
            if config.get("direct_catalog_truth"):
                shutil.copy(config["direct_catalog_truth"], cat_dir / "direct_catalog_truth.ecsv")
        if "imaging" in steps and not external:
            t0 = time.time()
            run_imaging_group(table, output_root, config, overwrite=overwrite, n_workers=n_workers)
            timings["imaging_s"] = round(time.time() - t0, 1)
        if "grism" in steps:
            grism_steps = ["prepare", "source-lists", "tracecal", "contamination", "extract2d", "extract1d", "line-search", "plots"]
            if config.get("grism", {}).get("stamps", {}).get("enabled", False):
                grism_steps.insert(-1, "stamps")
                if config.get("grism", {}).get("linemaps", {}).get("enabled", False):
                    grism_steps.insert(-1, "linemaps")
            for step in grism_steps:
                t0 = time.time()
                run_grism_group(table, output_root, config, step=step, overwrite=overwrite, n_workers=n_workers)
                timings[f"grism_{step}_s"] = round(time.time() - t0, 1)
        if "grism" in steps and config.get("post", {}).get("enabled", False):
            from .post.workflow import run_post_group

            t0 = time.time()
            run_post_group(table, output_root, config, overwrite=overwrite, n_workers=n_workers)
            timings["post_s"] = round(time.time() - t0, 1)
        if "grism" in steps and config.get("products", {}).get("enabled", True):
            from .products import make_products

            t0 = time.time()
            try:
                make_products(output_root / group_id, config, manifest=table, n_workers=n_workers)
            except Exception as exc:  # noqa: BLE001 -- the reduction itself is done; report and go on
                print(f"[products] {group_id}: failed: {exc!r}")
            timings["products_s"] = round(time.time() - t0, 1)
        summary = {"group_id": group_id, "n_exposures": len(table), "n_workers": n_workers, **timings}
        (output_root / group_id / "timings.json").write_text(json.dumps(summary, indent=2))
        summaries.append(summary)
    return summaries

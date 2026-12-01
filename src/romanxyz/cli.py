"""Command-line interface: ``romanxyz <command> [options]``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config



def _common(parser):
    parser.add_argument("--config", action="append", default=[], help="YAML overlay(s) on configs/default.yaml")
    parser.add_argument("--input-root", action="append", help="override input_roots")
    parser.add_argument("--output-root", help="override output_root")
    parser.add_argument("--n-workers", type=int)
    parser.add_argument("--overwrite", action="store_true")


def _config(args) -> dict:
    config = load_config(*args.config)
    if args.input_root:
        config["input_roots"] = [str(Path(p).resolve()) for p in args.input_root]
    if args.output_root:
        config["output_root"] = str(Path(args.output_root).resolve())
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(prog="romanxyz", description="RomanXYZ: mapping the three-dimensional Universe with Roman grism spectroscopy.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("scan", help="scan inputs and write manifests/groups")
    _common(p)
    p = sub.add_parser("reduce", help="full reduction: scan -> imaging -> grism")
    _common(p)
    p.add_argument("--groups", nargs="*")
    p.add_argument("--scas", nargs="*", type=int, help="restrict to these SCAs (testing)")
    for name, steps in (("run-imaging-group", ["prepare", "astrometry", "catalog", "mosaic", "catalog-mosaic", "all"]),
                        ("run-grism-group", ["prepare", "source-lists", "tracecal", "contamination", "extract2d", "extract1d", "line-search", "prune", "stamps",
                                             "linemaps", "plots", "all"])):
        p = sub.add_parser(name)
        _common(p)
        p.add_argument("--manifest", required=True)
        p.add_argument("--step", default="all", choices=steps)
        p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("make-products", help="product folder of reduced groups: <output_root>/products_<version>/<group>/")
    _common(p)
    p.add_argument("--groups", nargs="*", help="group ids (default: every reduced group under output_root)")
    p = sub.add_parser("run-post-group", help="post-processing: photo-z, line-template and full-spectrum template redshifts, robust emitters")
    _common(p)
    p.add_argument("--manifest", required=True)
    p.add_argument("--step", default="all", choices=["photz", "lineid", "tfit", "zbest", "emitters", "all"])
    args = parser.parse_args(argv)
    config = _config(args)

    if args.command == "scan":
        from .reduce import scan

        for group_id, path in scan(config).items():
            print(group_id, path)
    elif args.command == "reduce":
        from .reduce import run_reduce

        print(json.dumps(run_reduce(config, args.groups, overwrite=args.overwrite, n_workers=args.n_workers, scas=args.scas), indent=2))
    elif args.command == "run-imaging-group":
        from .imaging.workflow import run_imaging_group

        out = run_imaging_group(args.manifest, config["output_root"], config, step=args.step, run=not args.dry_run,
                                overwrite=args.overwrite, n_workers=args.n_workers or 1)
        for row in out.get("status", []):
            print(row["step"], row["status"], row["notes"][:120])
    elif args.command == "run-post-group":
        from .post.workflow import run_post_group

        out = run_post_group(args.manifest, config["output_root"], config, step=args.step, overwrite=args.overwrite,
                             n_workers=args.n_workers or 1)
        print(json.dumps({k: str(v) for k, v in out.items() if k != "dirs"}, indent=2))
    elif args.command == "make-products":
        from astropy.table import Table

        from .products import make_products

        root = Path(config["output_root"])
        for man in sorted((root / "group_manifests").glob("*.ecsv")):
            if args.groups and man.stem not in args.groups:
                continue
            if (root / man.stem / "grism").is_dir():
                make_products(root / man.stem, config, manifest=Table.read(man, format="ascii.ecsv"), n_workers=args.n_workers or 1)
    elif args.command == "run-grism-group":
        from .grism.workflow import run_grism_group

        out = run_grism_group(args.manifest, config["output_root"], config, step=args.step, run=not args.dry_run,
                              overwrite=args.overwrite, n_workers=args.n_workers or 1)
        for row in out.get("status", []):
            print(row["step"], row["status"], row["notes"][:120])


if __name__ == "__main__":
    main()

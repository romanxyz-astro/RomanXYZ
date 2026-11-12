"""Reduce one visit of real L2 data in one command (COMMISSIONING.md steps 2-3).

    pixi run python scripts/run_visit.py <visit> [--root DIR] [--data DIR] [--combined] [--gaia gaia.ecsv]
                                         [--pattern "*_cal.asdf"] [--n-workers 24] [--zeropoint ZP] [--overlay extra.yaml ...]

With ``--root`` (default ``$ROMANXYZ_RESTRICTED_ROOT/commissioning``):

1. data in ``<root>/data/<visit>/`` (or ``--data``, searched recursively); missing CRDS gain references the files
   name are downloaded (public, from roman-crds.stsci.edu) into ``$CRDS_PATH`` (``--no-fetch`` to skip);
2. zero point from the direct images' L2 photometry keywords, unless ``--zeropoint``: one band -> its value; several
   bands -> ``auto`` (each exposure its own); ``--combined``: all exposures one group (``grouping.mode: single``);
3. config ``<root>/configs/<visit>.yaml`` written from ``configs/flight.yaml`` (kept if it already exists, so
   hand edits survive; ``--rewrite-config`` replaces it);
4. ``romanxyz reduce`` into ``<root>/work/<visit>/``, log in ``<root>/work/<visit>/reduce.log``;
5. ``status_summary.py`` for every group, also saved as ``<root>/work/<visit>/<group>/status_summary.txt``.

Everything is written under ``--root``.  Nothing is printed beyond the summary.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]


def zeropoint(files) -> dict:
    """{band: median AB zero point (e-/s)} of the direct images, from their L2 photometry keywords."""

    import roman_datamodels as rdm

    from romanxyz.io import asdf_gain

    zps = {}
    for path in files:
        with rdm.open(path) as m:
            band = str(m.meta.instrument.optical_element).upper()
            if band in ("GRISM", "PRISM"):
                continue
            ph = m.meta.photometry
            gain = float(np.median(asdf_gain(m, None, None)))
            zps.setdefault(band, []).append(-2.5 * np.log10(float(ph.conversion_megajanskys) * 1e6 * float(ph.pixel_area) / 3631.0 / gain))
    return {b: float(np.median(v)) for b, v in zps.items()}


CRDS_URL = "https://roman-crds.stsci.edu/unchecked_get/references/roman/"


def fetch_gain_refs(files) -> None:
    """Download the public CRDS gain references the files name (meta.ref_file.gain) that $CRDS_PATH lacks."""

    import urllib.request

    import roman_datamodels as rdm

    names = set()
    for path in files:
        with rdm.open(path) as m:
            ref = str(getattr(getattr(m.meta, "ref_file", None), "gain", "") or "")
            if ref.startswith("crds://"):
                names.add(ref[len("crds://"):])
    dest = Path(os.environ["CRDS_PATH"]) / "references" / "roman" / "wfi"
    dest.mkdir(parents=True, exist_ok=True)
    for name in sorted(names):
        out = dest / name
        if out.exists():
            continue
        print(f"[run_visit] fetching CRDS reference {name} ...")
        tmp = out.with_suffix(".part")
        urllib.request.urlretrieve(CRDS_URL + name, tmp)
        tmp.rename(out)


def groups_report(work: Path) -> None:
    """What each group holds: grism and direct exposures and SCAs (a group without both cannot be reduced)."""

    from collections import Counter

    from astropy.table import Table

    for m in sorted((work / "group_manifests").glob("*.ecsv")):
        t = Table.read(m, format="ascii.ecsv")
        k = Counter("direct" if str(v) == "direct" else str(v) for v in t["kind"])
        scas = sorted({int(v) for v in t["sca"]})
        flag = "" if k.get("direct") and (k.get("grism") or k.get("prism")) else "   <-- NEEDS BOTH grism and direct exposures"
        print(f"[run_visit] {m.stem}: {dict(k)}, SCAs {scas}{flag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("visit")
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--gaia", type=Path, default=None, help="ECSV with ra, dec for astrometry (default: astrometry off)")
    ap.add_argument("--pattern", default="*_cal.asdf")
    ap.add_argument("--n-workers", type=int, default=24)
    ap.add_argument("--zeropoint", type=float, default=None)
    ap.add_argument("--overlay", action="append", default=[], help="extra config overlay(s), applied last")
    ap.add_argument("--rewrite-config", action="store_true")
    ap.add_argument("--data", type=Path, default=None, help="input directory (default <root>/data/<visit>), searched recursively")
    ap.add_argument("--combined", action="store_true", help="reduce every exposure as one group (grouping.mode single)")
    ap.add_argument("--no-fetch", action="store_true", help="do not download missing CRDS gain references")
    ap.add_argument("--resume", action="store_true",
                    help="with --steps: keep existing outputs (no --overwrite), e.g. to continue a stopped extraction")
    ap.add_argument("--steps", nargs="+", default=None,
                    help="instead of a full reduce, re-run these grism steps (with --overwrite) for every group, e.g. "
                         "--steps tracecal contamination extract2d extract1d line-search plots post products")
    a = ap.parse_args()

    rroot = os.environ.get("ROMANXYZ_RESTRICTED_ROOT")
    if not rroot:
        sys.exit("export ROMANXYZ_RESTRICTED_ROOT first (COMMISSIONING.md section 1)")
    if not os.environ.get("CRDS_PATH"):
        sys.exit("export CRDS_PATH first (gain references)")
    root = (a.root or Path(rroot) / "commissioning").expanduser().resolve()
    data = a.data.expanduser().resolve() if a.data else root / "data" / a.visit
    files = sorted(data.rglob(a.pattern))
    if not files:
        sys.exit(f"no {a.pattern} files under {data}")
    work = root / "work" / a.visit
    cfg_path = root / "configs" / f"{a.visit}.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    print(f"[run_visit] {len(files)} files in {data}")
    if not a.no_fetch:
        fetch_gain_refs(files)

    if cfg_path.exists() and not a.rewrite_config:
        print(f"[run_visit] using existing {cfg_path} (--rewrite-config to regenerate)")
        from romanxyz.config import load_config
        from romanxyz.metadata import find_rate_files

        old = load_config(cfg_path)
        if not find_rate_files(old.get("input_roots") or [], old.get("file_patterns") or []):
            sys.exit(f"[run_visit] that config finds no input files: input_roots {old.get('input_roots')}, file_patterns "
                     f"{old.get('file_patterns')}.\n  Fix them, or re-run with --rewrite-config to write a config for {data}.")
    else:
        zps = {"any": a.zeropoint} if a.zeropoint is not None else zeropoint(files)
        if not zps:
            sys.exit("no direct images found to compute the zero point; pass --zeropoint")
        # one band: its zero point; several: each exposure uses its own (from its L2 keywords)
        zp = round(next(iter(zps.values())), 4) if len(zps) == 1 else "auto"
        cfg = yaml.safe_load((HERE / "configs" / "flight.yaml").read_text())
        cfg["restricted_root"] = str(Path(rroot).expanduser().resolve())
        cfg["input_roots"] = [str(data)]
        cfg["output_root"] = str(work)
        cfg["file_patterns"] = [a.pattern]
        cfg["imaging"]["source_detection"]["zeropoint_ab"] = zp
        if a.combined:
            cfg.setdefault("grouping", {})["mode"] = "single"
        if a.gaia:
            cfg["imaging"]["astrometry"] = {"reference_catalog": str(a.gaia.expanduser().resolve())}
        else:
            cfg["imaging"]["astrometry"] = {"enabled": False}
        cfg_path.write_text(f"# written by scripts/run_visit.py for {a.visit}; edit freely, it is kept on re-runs\n"
                            + yaml.safe_dump(cfg, sort_keys=False))
        print(f"[run_visit] wrote {cfg_path} (zeropoint_ab {zp}; per band: "
              + ", ".join(f"{b} {v:.3f}" for b, v in sorted(zps.items())) + ")")

    configs = ["--config", str(cfg_path)]
    for o in a.overlay:
        configs += ["--config", str(Path(o).expanduser().resolve())]
    log = work / "reduce.log"

    def call(cmd, what):
        print(f"[run_visit] {what} (log: {log}) ...")
        with open(log, "a") as fh:
            rc = subprocess.call([sys.executable, "-m", "romanxyz.cli", *cmd], cwd=HERE, stdout=fh, stderr=subprocess.STDOUT)
        if rc:
            print(f"[run_visit] {what} exited with {rc}; last lines of {log}:")
            print("".join(log.read_text().splitlines(True)[-15:]))
            sys.exit(rc)

    if a.steps:
        for m in sorted((work / "group_manifests").glob("*.ecsv")):
            for step in a.steps:
                if step == "products":          # the product folder (built at the end of a full reduce anyway)
                    call(["make-products", *configs, "--groups", m.stem, "--n-workers", str(a.n_workers)], f"{m.stem}: products")
                    continue
                if step == "post":              # line-template redshifts etc. (as at the end of a full reduce)
                    call(["run-post-group", *configs, "--manifest", str(m), *([] if a.resume else ["--overwrite"]),
                          "--n-workers", str(a.n_workers)], f"{m.stem}: post")
                    continue
                call(["run-grism-group", *configs, "--manifest", str(m), "--step", step, *([] if a.resume else ["--overwrite"]),
                      "--n-workers", str(a.n_workers)], f"{m.stem}: step {step}")
    else:
        call(["reduce", *configs, "--n-workers", str(a.n_workers)], "reducing")
    groups_report(work)
    for g in sorted(p for p in work.glob("group_*") if (p / "grism").is_dir() or (p / "imaging").is_dir()):
        out = subprocess.run([sys.executable, str(HERE / "scripts" / "status_summary.py"), str(g)], capture_output=True, text=True)
        text = out.stdout + out.stderr
        (g / "status_summary.txt").write_text(text)
        print(text)
    print(f"[run_visit] done. Checklist meaning: ~/roman_grism/COMMISSIONING.md section 4")


if __name__ == "__main__":
    main()

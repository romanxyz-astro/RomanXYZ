#!/usr/bin/env python3
"""Add repeat-confirmation columns (n_cover, n_det, repeat_confirmed) to a reduced group's merged direct catalog.

    pixi run python scripts/confirm_sources.py <work>/<group> [--min-cover 3] [--min-fraction 0.25]

For groups reduced before the catalog-merge step did this itself (romanxyz.imaging.confirm).  Rows and IDs are
unchanged, so source lists, contamination models and trace calibration stay valid; the next extraction then skips
unconfirmed sources (grism.source_selection.require_repeat, default true).  The original catalog is kept once as
direct_catalog.before_repeat.ecsv.  Prints counts only.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from astropy.table import Table

from romanxyz.config import load_config
from romanxyz.imaging.confirm import detection_frames, repeat_detections, summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group_dir", type=Path)
    ap.add_argument("--min-cover", type=int, default=None)
    ap.add_argument("--min-fraction", type=float, default=None)
    ap.add_argument("--edge-pix", type=float, default=None)
    ap.add_argument("--snr", type=float, default=10.0, help="S/N cut for the printed counts")
    a = ap.parse_args(argv)
    g = a.group_dir
    cats = g / "imaging" / "catalogs"
    path = cats / "direct_catalog.ecsv"
    man = Table.read(g.parent / "group_manifests" / f"{g.name}.ecsv", format="ascii.ecsv")
    direct = man[man["kind"] == "direct"]
    rc = load_config().get("imaging", {}).get("repeat_confirmation", {})
    merged = Table.read(path, format="ascii.ecsv")
    frames = detection_frames(direct, g / "imaging" / "prepared", cats, merged.meta.get("detection_band"))
    print(f"detection band {merged.meta.get('detection_band', '(single band)')}: {len(frames)} frames, {len(merged)} sources")
    repeat_detections(merged, frames, match_arcsec=float(load_config().get("imaging", {}).get("merge_radius_arcsec", 0.25)),
                      edge_pix=a.edge_pix if a.edge_pix is not None else float(rc.get("edge_pix", 8.0)),
                      min_cover=a.min_cover if a.min_cover is not None else int(rc.get("min_cover", 3)),
                      min_fraction=a.min_fraction if a.min_fraction is not None else float(rc.get("min_fraction", 0.25)))
    backup = cats / "direct_catalog.before_repeat.ecsv"
    if not backup.exists():
        shutil.copy2(path, backup)
    tmp = path.with_name(path.name + ".tmp")
    merged.write(tmp, format="ascii.ecsv", overwrite=True)
    os.replace(tmp, path)
    print(summary(merged, a.snr))
    return 0


if __name__ == "__main__":
    sys.exit(main())

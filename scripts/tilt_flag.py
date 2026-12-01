"""Tilted-line flag on line tables: command line for :func:`romanxyz.post.emitters.add_tilt_flags` (a flag, never a cut;
the robust selection adds it itself).

    python scripts/tilt_flag.py <group> [tables ...]   (default: emitters_robust.ecsv + quicklook/{kinematic,
                                                        multi_line,broad_line}.ecsv; columns added in place, backup
                                                        <table>.pre_tilt)
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from astropy.table import Table

from romanxyz.post.emitters import add_tilt_flags


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("group", type=Path)
    ap.add_argument("tables", nargs="*", type=Path)
    ap.add_argument("--n-workers", type=int, default=8)
    a = ap.parse_args()
    G = a.group
    tables = a.tables or [G / "emitters_robust.ecsv"] + [G / "quicklook" / f"{n}.ecsv" for n in ("kinematic", "multi_line", "broad_line")]
    for p in (p if p.is_absolute() or p.exists() else G / p for p in tables):
        if not p.exists():
            continue
        t = Table.read(p, format="ascii.ecsv")
        bak = p.with_name(p.name + ".pre_tilt")
        if not bak.exists():
            shutil.copy2(p, bak)
        add_tilt_flags(G, t, n_workers=a.n_workers)
        t.write(p, format="ascii.ecsv", overwrite=True)
        print(f"{p.name}: {int(t['tilted_line'].sum())} / {len(t)} tilted_line")


if __name__ == "__main__":
    main()

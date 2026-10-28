"""Quick-look mosaic of the whole WFI field (all SCAs of a group), direct and/or grism.

    pixi run python scripts/mosaic.py <output_root>/<group> [--kind direct grism] [--bin 8] [--mark mark.ecsv]
                                      [--out <prefix>] [--dpi 300] [--format asdf fits]

See :mod:`romanxyz.products.mosaic`: ``<prefix>_<kind>.asdf`` / ``.fits`` (with WCS) and ``<prefix>.png`` (SCA
outlines and numbers; ``--mark``: an ECSV with RA, DEC[, label] drawn as circles).
"""

import argparse
from pathlib import Path

from romanxyz.products.mosaic import write_mosaic


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--kind", nargs="+", default=["direct", "grism"], choices=["direct", "grism"])
    ap.add_argument("--bin", type=int, default=8)
    ap.add_argument("--mark", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--format", nargs="+", default=["fits"], choices=["asdf", "fits"])
    a = ap.parse_args()
    for k, p in write_mosaic(a.group, a.out or a.group / "mosaic", a.kind, a.bin, a.mark, a.dpi, tuple(a.format)).items():
        print(f"{k}: {p}")


if __name__ == "__main__":
    main()

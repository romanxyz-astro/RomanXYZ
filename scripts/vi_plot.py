"""Visual-inspection pages: direct-image stamp, 2-D spectra (each exposure and the coadd) and the 1-D spectrum.

    pixi run python scripts/vi_plot.py <output_root>/<group> --ids 15713 14012 [--direct-group <group with imaging>]
                                       [--lines lines.ecsv] [--out vi.png] [--zoom 0.25] [--dpi 300]

``--lines``: an ECSV with ``ID, center_A`` [and ``z``] (e.g. ``emitters_robust.ecsv``): the line is marked and, with
``z``, the common lines at that redshift labelled.  ``--zoom`` (um) shows only +-zoom around the line.  See
:mod:`romanxyz.products.vi`.
"""

import argparse
from pathlib import Path

from astropy.table import Table

from romanxyz.products.vi import vi_page


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--ids", type=int, nargs="+", required=True)
    ap.add_argument("--direct-group", type=Path, default=None)
    ap.add_argument("--lines", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--zoom", type=float, default=0.0)
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    info = {}
    if a.lines:
        for r in Table.read(a.lines, format="ascii.ecsv"):
            info[int(r["ID"])] = {"center_A": float(r["center_A"]), "z": float(r["z"]) if "z" in r.colnames else None}
    out = vi_page(a.group, [{"ID": i, **info.get(i, {})} for i in a.ids], a.out or a.group / "vi.png", a.direct_group, a.zoom, a.dpi)
    print(f"figure: {out}")


if __name__ == "__main__":
    main()

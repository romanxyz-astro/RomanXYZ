"""Convert roman_disperser pointings into RomanXYZ inputs (rate images + one truth catalog).

    pixi run python scripts/prepare_rdsim.py OUT_DIR POINTING_DIR [POINTING_DIR ...]

Each pointing directory is a ``build_dispersed_image.py`` batch output (one
roll angle).  Sources are matched across pointings by their catalog index, so
the truth catalog has one row per source.
"""

import argparse
import glob
from pathlib import Path

from romanxyz.simulation import disperser_to_rate, truth_direct_catalog


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir")
    ap.add_argument("pointing_dirs", nargs="+")
    ap.add_argument("--catalog-dir", default=None, help="roman_disperser catalog directory (default: its hydrated data)")
    args = ap.parse_args()
    if args.catalog_dir is None:
        from roman_disperser import paths

        args.catalog_dir = str(paths.catalog_dir())
    out = Path(args.out_dir)
    rows = []
    for pdir in map(Path, args.pointing_dirs):
        sources = glob.glob(str(pdir / "*_sources.parquet"))[0]
        for f in sorted(glob.glob(str(pdir / "*_detSCA*.fits"))):
            res = disperser_to_rate(f, sources, args.catalog_dir, out / "rates")
            rows.append(res["sources"])
            print(res["rate"], len(res["sources"]), "sources")
    cat, truth = truth_direct_catalog(rows, args.catalog_dir)
    cat.write(out / "direct_catalog.ecsv", format="ascii.ecsv", overwrite=True)
    truth.write(out / "direct_catalog_truth.ecsv", format="ascii.ecsv", overwrite=True)
    print(len(cat), "catalog sources;", int((~truth["truth_star"]).sum()), "galaxies")


if __name__ == "__main__":
    main()

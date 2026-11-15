"""Add the line-trace alignment columns to an existing line-candidates table (products made before the line search
measured them; the line search does it itself with ``grism.line_search_quality.ontrace``).

    pixi run python scripts/line_trace_check.py <output_root>/<group> [--max-dy-pix 1.2] [--dy-size-frac 0.5] [--width-ratio 0.3 3.0]
        [--min-snr 3] [--n-workers 16] [--from-table <measured.ecsv>]

For every candidate (all ranks): ``line_dy_pix``, ``line_dy_err``, ``line_width_ratio``, ``line_snr2d``, ``src_sigma_pix``
(:func:`romanxyz.grism.line_search.line_trace_alignment`) and ``line_ontrace`` (:func:`~romanxyz.grism.line_search.line_ontrace`)
are written into ``grism/line_search/line_candidates.ecsv`` (the old table is kept as ``*.bak_<date>``).
``--from-table``: take the measurements from a table with ID, rank and those columns instead of measuring again.
"""

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
from astropy.table import Table

from romanxyz.grism.line_search import ONTRACE_DEFAULTS, TRACE_COLUMNS, add_trace_alignment, line_ontrace


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--max-dy-pix", type=float, default=ONTRACE_DEFAULTS["max_dy_pix"])
    ap.add_argument("--dy-size-frac", type=float, default=ONTRACE_DEFAULTS["dy_size_frac"])
    ap.add_argument("--width-ratio", type=float, nargs=2, default=ONTRACE_DEFAULTS["width_ratio"])
    ap.add_argument("--min-snr", type=float, default=ONTRACE_DEFAULTS["min_snr"])
    ap.add_argument("--from-table", type=Path, default=None)
    ap.add_argument("--n-workers", type=int, default=16)
    a = ap.parse_args()
    path = a.group / "grism/line_search/line_candidates.ecsv"
    t = Table.read(path, format="ascii.ecsv")
    cfg = {"max_dy_pix": a.max_dy_pix, "dy_size_frac": a.dy_size_frac, "width_ratio": tuple(a.width_ratio), "min_snr": a.min_snr}
    for c in (*TRACE_COLUMNS, "line_ontrace"):
        if c in t.colnames:
            t.remove_column(c)
    if a.from_table:
        m = Table.read(a.from_table, format="ascii.ecsv")
        by = {(int(r["ID"]), int(r["rank"])): r for r in m}
        for c in TRACE_COLUMNS:
            t[c] = [float(by[(int(i), int(k))][c]) if (int(i), int(k)) in by else np.nan for i, k in zip(t["ID"], t["rank"])]
        t["line_ontrace"] = line_ontrace(t["line_dy_pix"], t["line_width_ratio"], t["line_snr2d"], cfg, t["src_sigma_pix"])
    else:
        add_trace_alignment(t, a.group / "grism/extract2d", cfg, a.n_workers)
    t.meta["line_ontrace"] = (f"line on the source's trace: |line_dy_pix| <= max({cfg['max_dy_pix']:g}, {cfg['dy_size_frac']:g} src_sigma_pix), line_width_ratio "
                              f"{cfg['width_ratio'][0]:g}-{cfg['width_ratio'][1]:g} (where measured), line_snr2d >= {cfg['min_snr']:g} "
                              "(romanxyz.grism.line_search.line_trace_alignment)")
    bak = path.with_name(path.name + f".bak_{time.strftime('%Y%m%d')}")
    if not bak.exists():
        shutil.copy2(path, bak)
    t.write(path, format="ascii.ecsv", overwrite=True)
    r1 = np.asarray(t["rank"]) == 1
    print(f"{path}: {len(t)} candidates, {int(np.sum(t['line_ontrace']))} on the trace; rank 1: "
          f"{int(np.sum(t['line_ontrace'][r1]))} of {int(r1.sum())} (backup {bak.name})")


if __name__ == "__main__":
    main()

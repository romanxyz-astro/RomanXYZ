"""Convert a group's 2-D products to format v2 (romanxyz.grism.spec2d): coadd file + per-exposure sidecar.

    python scripts/convert_2d_v2.py <group>/grism/extract2d [--out-dir DIR] [--no-sidecar] [--n-workers 8]

In place by default (each ``spec_2d_*_comb.fits`` replaced by its v2 coadd file, the sidecar written next to it).
``--out-dir`` writes the v2 files there instead and leaves the originals untouched; with ``--no-sidecar`` only the
coadd files (e.g. a fast working copy on local SSD for the line search and selections, which need no sidecar).
Files are read one at a time in name order (sequential on a spinning disk) and converted by ``--n-workers`` processes.
Already-v2 files are skipped (in place) or copied (``--out-dir``).
"""

from __future__ import annotations

import argparse
import io
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from romanxyz.grism.spec2d import sidecar_path, split_v2, write_2d_product, write_atomic


def _convert(task):
    from astropy.io import fits

    name, data, out_dir, sidecar = task
    with fits.open(io.BytesIO(data), memmap=False) as h:
        h.readall()
        if int(h[0].header.get("PRODVER", 1)) >= 2:
            if out_dir:
                Path(out_dir, name).write_bytes(data)
            return name, "v2 already"
        out = Path(out_dir, name)
        if sidecar:
            write_2d_product(h, out)
        else:
            coadd, _ = split_v2(h, "")
            coadd[0].header["SIDECAR"] = ""
            write_atomic(coadd, out)
    return name, "converted"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("extract2d_dir", type=Path)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--no-sidecar", action="store_true", help="with --out-dir: coadd files only")
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--max-in-flight", type=int, default=32, help="files held in memory at once")
    a = ap.parse_args(argv)
    if a.no_sidecar and a.out_dir is None:
        ap.error("--no-sidecar needs --out-dir (in place it would drop the exposure planes)")
    if a.out_dir:
        a.out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(a.extract2d_dir.glob("spec_2d_*_comb.fits"))
    out_dir = str(a.out_dir or a.extract2d_dir)
    todo = [f for f in files if a.out_dir is None or not (a.out_dir / f.name).exists()]
    print(f"{len(files)} products, {len(todo)} to do -> {out_dir}", flush=True)
    t0, done, counts, pending, last = time.time(), 0, {}, set(), time.time()
    with ProcessPoolExecutor(max_workers=a.n_workers) as pool:
        for f in todo:
            while len(pending) >= a.max_in_flight:
                fin, pending = wait(pending, return_when=FIRST_COMPLETED)
                for x in fin:
                    counts[x.result()[1]] = counts.get(x.result()[1], 0) + 1
                    done += 1
            pending.add(pool.submit(_convert, (f.name, f.read_bytes(), out_dir, not a.no_sidecar)))
            if done and time.time() - last > 600:
                last, rate = time.time(), done / (time.time() - t0)
                print(f"{done}/{len(todo)} ({rate:.1f}/s, {(len(todo) - done) / rate / 3600:.1f} h left)", flush=True)
        for x in wait(pending).done:
            counts[x.result()[1]] = counts.get(x.result()[1], 0) + 1
    if a.out_dir and not a.no_sidecar:                      # carry the stray sidecars of v2 inputs along
        for f in files:
            s = sidecar_path(f)
            if s.exists() and not (a.out_dir / s.name).exists():
                shutil.copy(s, a.out_dir / s.name)
    print(f"done in {(time.time() - t0) / 3600:.2f} h: {counts}", flush=True)


if __name__ == "__main__":
    main()

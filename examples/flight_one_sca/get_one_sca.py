"""Download one detector of public Roman WFI grism data for the RomanXYZ flight quick start.

Fetches, anonymously:
  * from MAST: SCA02 of three 298 s G150 grism exposures of J269+65 (EDF-N, program 1012) and the six F106, F158
    and F184 L2 images (SCAs 07 and 16 of the imaging visit) that overlap it: nine ``*_cal.asdf`` files, ~1.9 GB;
  * from CRDS: the three gain references the files name (``meta.ref_file.gain``; DN/s -> e-/s), ~200 MB.

    pixi run -e gdps python examples/flight_one_sca/get_one_sca.py [DATA_DIR]

Everything goes to ``examples/flight_one_sca/data``, which ``one_sca.yaml`` reads.  With DATA_DIR (e.g. a larger
disk), the files go there and ``examples/flight_one_sca/data`` becomes a link to it.  Re-running skips files that are
already complete.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import urllib.parse
import urllib.request
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAST = "https://mast.stsci.edu/search/roman/api/v0.1/retrieve_product?product_name="
CRDS = "https://roman-crds.stsci.edu/unchecked_get/references/roman/"
DATASETS = [
    "r0101201002001019001_0001_wfi02_grism",
    "r0101201002001019001_0002_wfi02_grism",
    "r0101201002001019001_0003_wfi02_grism",
    "r0101201001001001004_0001_wfi07_f106",
    "r0101201001001002001_0001_wfi07_f158",
    "r0101201001001003004_0001_wfi07_f184",
    "r0101201001001001001_0001_wfi16_f106",
    "r0101201001001002004_0001_wfi16_f158",
    "r0101201001001003001_0001_wfi16_f184",
]


def fetch(url: str, dest: Path, attempts: int = 3) -> None:
    """Download ``url`` to ``dest`` (via ``dest.part``); skip if ``dest`` exists."""

    if dest.exists():
        print(f"  have {dest.name}")
        return
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            t0 = time.time()
            with urllib.request.urlopen(url, timeout=300) as response, open(part, "wb") as fh:
                expected = int(response.headers.get("Content-Length") or 0)
                shutil.copyfileobj(response, fh, 1 << 22)
            size = part.stat().st_size
            if expected and size != expected:
                raise OSError(f"got {size} of {expected} bytes")
            part.rename(dest)
            print(f"  got  {dest.name} ({size / 1e6:.0f} MB, {time.time() - t0:.0f} s)")
            return
        except OSError as err:
            print(f"  {dest.name}: attempt {attempt} failed ({err})")
            if attempt == attempts:
                raise
            time.sleep(10 * attempt)


def gain_references(files: list[Path], crds_root: Path) -> None:
    """The public CRDS gain references the files name, in a CRDS-style tree (``asdf.crds_path``)."""

    import roman_datamodels as rdm

    names = set()
    for path in files:
        with rdm.open(path) as model:
            ref = str(getattr(model.meta.ref_file, "gain", "") or "")
        if ref.startswith("crds://"):
            names.add(ref[len("crds://"):])
    dest = crds_root / "references" / "roman" / "wfi"
    dest.mkdir(parents=True, exist_ok=True)
    for name in sorted(names):
        fetch(CRDS + name, dest / name)


def main(argv=None) -> None:
    warnings.filterwarnings("ignore", message=".*was created with")   # newer asdf/datamodels versions wrote the files
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", nargs="?", type=Path, help="where to put the data (default examples/flight_one_sca/data)")
    args = parser.parse_args(argv)

    link = HERE / "data"
    data = link
    if args.data_dir is not None and args.data_dir.expanduser().resolve() != link.resolve():
        data = args.data_dir.expanduser().resolve()
        if link.is_symlink():
            link.unlink()
        elif link.exists():
            sys.exit(f"{link} exists: remove it, or run without DATA_DIR")
        data.mkdir(parents=True, exist_ok=True)
        link.symlink_to(data, target_is_directory=True)
        print(f"{link} -> {data}")
    data.mkdir(parents=True, exist_ok=True)

    print(f"MAST: {len(DATASETS)} L2 files (~1.9 GB) -> {data}")
    files = []
    for name in DATASETS:
        path = data / f"{name}_cal.asdf"
        fetch(MAST + urllib.parse.quote(f"{name}/{path.name}", safe=""), path)
        with open(path, "rb") as fh:
            if fh.read(5) != b"#ASDF":
                sys.exit(f"{path} is not an ASDF file: delete it and re-run")
        files.append(path)
    print("CRDS: gain references")
    gain_references(files, data / "crds")
    print("done; next: pixi run -e gdps romanxyz reduce --config configs/flight.yaml "
          "--config examples/flight_one_sca/one_sca.yaml --n-workers 8")


if __name__ == "__main__":
    main()

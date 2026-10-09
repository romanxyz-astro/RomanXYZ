"""Scan input trees for Roman rate images and build the exposure manifest."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from astropy.table import Table

from .io import parse_filename, truth_catalog_path

MANIFEST_COLUMNS = ["filepath", "filename", "kind", "sca", "field", "roll", "dither", "optical_element", "flavour",
                    "exptime", "truth_file", "pair_key", "ra_center", "dec_center"]

DEFAULT_PATTERNS = ("*_slitless_final.fits", "*_direct_final.fits", "*_cal.asdf", "*_grism_rate.fits")


def find_rate_files(roots: str | Path | Iterable, patterns: Iterable[str] = DEFAULT_PATTERNS) -> list[Path]:
    roots = [roots] if isinstance(roots, (str, Path)) else list(roots)
    files: set[Path] = set()
    for root in roots:
        for pattern in patterns:
            files.update(Path(root).expanduser().resolve().rglob(pattern))
    return sorted(files)


def read_rate_metadata(path: str | Path) -> dict:
    """Metadata for one file; header reads only (no pixel data)."""

    path = Path(path)
    row = {name: "" for name in MANIFEST_COLUMNS}
    row.update({"filepath": str(path), "filename": path.name, "roll": np.nan, "exptime": np.nan,
                "ra_center": np.nan, "dec_center": np.nan, "sca": -1})
    row.update({k: v for k, v in parse_filename(path).items() if k in row})
    if path.suffix == ".asdf":
        row.update(_asdf_metadata(path))
    else:
        from astropy.io import fits

        primary = fits.getheader(path, 0)
        row["exptime"] = float(primary.get("EXPTIME", np.nan))
        # RomanXYZ-written inputs (e.g. simulation adapters) carry their own labels.
        for key, name in (("RG_KIND", "kind"), ("RG_SCA", "sca"), ("RG_FIELD", "field"), ("RG_ROLL", "roll"),
                          ("RG_DITH", "dither"), ("RG_ELEM", "optical_element"), ("RG_FLAV", "flavour")):
            if key in primary:
                row[name] = primary[key]
    truth = truth_catalog_path(path) if row.get("flavour") == "wang2022" else None
    if truth is not None:
        row["truth_file"] = str(truth)
        row["ra_center"], row["dec_center"] = _truth_center(truth)
    elif path.suffix != ".asdf":
        row["ra_center"], row["dec_center"] = _header_center(path)
    row["pair_key"] = f"{row['field']}_roll{row['roll']:g}_{row['dither']}_SCA{int(row['sca']):02d}"
    return row


def _header_center(path: Path) -> tuple[float, float]:
    """Sky position of the detector centre from the SCI-extension WCS (NaN if there is none)."""

    import warnings

    from astropy.io import fits
    from astropy.wcs import WCS

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wcs = WCS(fits.getheader(path, "SCI"))
        if not wcs.has_celestial:
            return np.nan, np.nan
        ra, dec = wcs.celestial.all_pix2world([[2043.5, 2043.5]], 0)[0]
        return float(ra), float(dec)
    except Exception:  # noqa: BLE001
        return np.nan, np.nan


def _truth_center(path: Path) -> tuple[float, float]:
    from .io import read_mot, valid_sky

    mot = read_mot(path)
    ok = valid_sky(np.asarray(mot["RA"], float), np.asarray(mot["DEC"], float))
    ok &= (mot["x"] > 0) & (mot["x"] < 4088) & (mot["y"] > 0) & (mot["y"] < 4088)
    return float(np.median(mot["RA"][ok])), float(np.median(mot["DEC"][ok]))


def _asdf_metadata(path: Path) -> dict:
    import roman_datamodels as rdm

    out = {}
    with rdm.open(path) as model:
        inst = model.meta.instrument
        out["sca"] = int(str(inst.detector).upper().replace("WFI", ""))
        element = str(inst.optical_element).upper()
        # Placeholder metadata in some simulations: trust a 'grism' file name over F158.
        if out.get("kind") != "grism" and "grism" not in path.name.lower():
            out["optical_element"] = element
            out["kind"] = "grism" if element == "GRISM" else ("prism" if element == "PRISM" else "direct")
        out["exptime"] = float(getattr(model.meta.exposure, "exposure_time", np.nan))
        out["field"] = str(getattr(model.meta.observation, "visit_id", "") or "romancal")
        out["roll"] = float(getattr(model.meta.wcsinfo, "roll_ref", np.nan))
        out["ra_center"] = float(getattr(model.meta.wcsinfo, "ra_ref", np.nan))
        out["dec_center"] = float(getattr(model.meta.wcsinfo, "dec_ref", np.nan))
        out["flavour"] = "romancal"
    if "grism" in path.name.lower():
        out["kind"], out["optical_element"] = "grism", "GRISM"
    return out


def scan_rate_files(roots, patterns: Iterable[str] = DEFAULT_PATTERNS) -> Table:
    rows = [read_rate_metadata(path) for path in find_rate_files(roots, patterns)]
    if not rows:
        return Table(names=MANIFEST_COLUMNS, dtype=[str] * len(MANIFEST_COLUMNS))
    return Table(rows=rows, names=MANIFEST_COLUMNS)

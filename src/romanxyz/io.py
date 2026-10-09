"""Readers and writers for Roman WFI count-rate images.

Everything downstream works on :class:`Exposure`: SCI/ERR/DQ arrays in e-/s,
a FITS header carrying a celestial WCS, and a small metadata dict.  Two input
flavours are understood:

* FITS with SCI/ERR/DQ extensions (the Wang et al. 2022 HLSS simulations).
  Their header WCS is known to be wrong (aXeSIM placeholder values), so when a
  truth catalog sits next to the image a TAN-SIP WCS is fitted from its
  pixel/sky pairs (``wcs_from_truth``) -- the simulation release notes direct
  users to the catalog for positions.
* romancal / romanisim L2 ASDF (``roman_datamodels``): ``data``, ``err``,
  ``dq`` plus a gwcs, converted to an approximate FITS-SIP header.

Intermediate products are written back as FITS with the same layout plus an
optional ``EMLINE`` extension (continuum-filtered map), mirroring SAPPHIRES's
``rate_lv1.5.fits``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

MOT_COLUMNS = ["NUMBER", "X_IMAGE", "Y_IMAGE", "A_IMAGE", "B_IMAGE", "THETA_IMAGE", "MAG_F158W", "SPECTEMP", "Z", "MODIMAGE", "RA", "DEC"]

#: MOT (aXe) positions are 1-indexed: measured on 1006 stars the direct-image
#: centroid sits at MOT - 1.05 px (MAD 0.05 px) in 0-indexed NumPy coordinates.
MOT_PIXEL_OFFSET = 1.0

_WANG_NAME = re.compile(
    r"GRS_(?P<field>FOV\d+)_roll(?P<roll>\d+)_dx(?P<dx>-?\d+)_dy(?P<dy>-?\d+)_SCA(?P<sca>\d+)_(?P<kind>slitless|direct)_final",
    re.IGNORECASE,
)


@dataclass
class Exposure:
    sci: np.ndarray
    err: np.ndarray
    dq: np.ndarray
    header: fits.Header  # celestial WCS lives here
    meta: dict = field(default_factory=dict)
    path: Path | None = None
    emline: np.ndarray | None = None

    @property
    def wcs(self) -> WCS:
        return WCS(self.header)

    @property
    def sca(self) -> int:
        return int(self.meta["sca"])


# ---------------------------------------------------------------------------
# Metadata from file names / headers
# ---------------------------------------------------------------------------


def parse_filename(path: str | Path) -> dict:
    """Pull kind/SCA/field/roll/dither out of a file name when possible."""

    name = Path(path).name
    match = _WANG_NAME.search(name)
    if match:
        info = match.groupdict()
        return {
            "kind": "grism" if info["kind"].lower() == "slitless" else "direct",
            "sca": int(info["sca"]),
            "field": info["field"].upper(),
            "roll": float(info["roll"]),
            "dither": f"{info['dx']}x_{info['dy']}y",
            "optical_element": "GRISM" if info["kind"].lower() == "slitless" else "F158",
            "flavour": "wang2022",
        }
    info: dict = {"flavour": "romancal" if name.endswith(".asdf") else "fits"}
    sca = re.search(r"_wfi(\d{2})_", name, flags=re.IGNORECASE) or re.search(r"SCA(\d{1,2})", name)
    if sca:
        info["sca"] = int(sca.group(1))
    if re.search(r"grism|slitless", name, flags=re.IGNORECASE):
        info["kind"], info["optical_element"] = "grism", "GRISM"
    elif re.search(r"prism", name, flags=re.IGNORECASE):
        info["kind"], info["optical_element"] = "prism", "PRISM"
    return info


def truth_catalog_path(path: str | Path) -> Path | None:
    """The Wang et al. MOT truth table that sits in the same SCA directory."""

    matches = sorted(Path(path).parent.glob("MOT_SCA*_cut_zcut.txt"))
    return matches[0] if matches else None


def read_mot(path: str | Path) -> Table:
    table = Table.read(path, format="ascii.no_header", names=MOT_COLUMNS)
    table["x"] = np.asarray(table["X_IMAGE"], dtype=float) - MOT_PIXEL_OFFSET
    table["y"] = np.asarray(table["Y_IMAGE"], dtype=float) - MOT_PIXEL_OFFSET
    return table


def valid_sky(ra, dec) -> np.ndarray:
    """Some MOT rows carry RA/DEC = -1000 sentinels."""

    return np.isfinite(ra) & np.isfinite(dec) & (np.abs(dec) <= 90) & (ra >= -360) & (ra <= 360)


def fit_wcs_from_truth(truth: Table, shape=(4088, 4088), sip_degree: int = 3) -> WCS:
    """TAN-SIP WCS fitted to truth pixel/sky pairs on (and just around) the SCA."""

    from astropy.coordinates import SkyCoord
    from astropy.wcs.utils import fit_wcs_from_points

    ny, nx = shape
    x = np.asarray(truth["x"], dtype=float)
    y = np.asarray(truth["y"], dtype=float)
    ra = np.asarray(truth["RA"], dtype=float)
    dec = np.asarray(truth["DEC"], dtype=float)
    inside = (x > -50) & (x < nx + 50) & (y > -50) & (y < ny + 50) & valid_sky(ra, dec)
    x, y = x[inside], y[inside]
    sky = SkyCoord(ra[inside], dec[inside], unit="deg")
    # Thin very dense catalogs; a few thousand pairs pin a degree-3 SIP fine.
    step = max(1, len(x) // 4000)
    return fit_wcs_from_points((x[::step], y[::step]), sky[::step], projection="TAN", sip_degree=sip_degree)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def read_exposure(path: str | Path, wcs_from_truth: bool = True, kind: str | None = None) -> Exposure:
    """Read a rate image (FITS or ASDF) into an :class:`Exposure`."""

    path = Path(path)
    meta = parse_filename(path)
    if path.suffix == ".asdf":
        exposure = _read_asdf(path, meta)
    else:
        exposure = _read_fits(path, meta, wcs_from_truth=wcs_from_truth)
    if kind:
        exposure.meta["kind"] = kind
    return exposure


def _read_fits(path: Path, meta: dict, wcs_from_truth: bool) -> Exposure:
    with fits.open(path, memmap=False) as hdul:
        primary = hdul[0].header
        sci_hdu = hdul["SCI"] if "SCI" in hdul else hdul[1]
        sci = np.asarray(sci_hdu.data, dtype=np.float32)
        err = np.asarray(hdul["ERR"].data, dtype=np.float32) if "ERR" in hdul else np.full_like(sci, np.nan)
        dq = np.asarray(hdul["DQ"].data, dtype=np.uint32) if "DQ" in hdul else np.zeros(sci.shape, np.uint32)
        emline = np.asarray(hdul["EMLINE"].data, dtype=np.float32) if "EMLINE" in hdul else None
        header = sci_hdu.header.copy()
        for key in ("RG_KIND", "RG_SCA", "RG_FIELD", "RG_ROLL", "RG_DITH", "RG_ELEM", "RG_FLAV", "EXPTIME"):
            if key in primary:
                meta.setdefault(_META_KEYS.get(key, key.lower()), primary[key])
        meta.setdefault("exptime", float(primary.get("EXPTIME", np.nan)))

    if wcs_from_truth and meta.get("flavour") == "wang2022" and not header.get("RG_WCSFT"):
        truth_path = truth_catalog_path(path)
        if truth_path is not None:
            fitted = fit_wcs_from_truth(read_mot(truth_path), shape=sci.shape)
            header = _replace_wcs(header, fitted)
            header["RG_WCSFT"] = (True, "WCS fitted to truth catalog")
            meta["truth_file"] = str(truth_path)
    return Exposure(sci=sci, err=err, dq=dq, header=header, meta=meta, path=path, emline=emline)


_META_KEYS = {
    "RG_KIND": "kind",
    "RG_SCA": "sca",
    "RG_FIELD": "field",
    "RG_ROLL": "roll",
    "RG_DITH": "dither",
    "RG_ELEM": "optical_element",
    "RG_FLAV": "flavour",
    "EXPTIME": "exptime",
}


def _read_asdf(path: Path, meta: dict) -> Exposure:
    import roman_datamodels as rdm

    with rdm.open(path) as model:
        sci = np.asarray(model.data, dtype=np.float32)
        err = np.asarray(model.err, dtype=np.float32)
        dq = np.asarray(model.dq, dtype=np.uint32)
        inst = model.meta.instrument
        meta.setdefault("sca", int(str(inst.detector).upper().replace("WFI", "")))
        element = str(inst.optical_element).upper()
        meta.setdefault("optical_element", element)
        meta.setdefault("kind", "grism" if element == "GRISM" else ("prism" if element == "PRISM" else "direct"))
        meta.setdefault("exptime", float(getattr(model.meta.exposure, "exposure_time", np.nan)))
        meta.setdefault("field", str(getattr(model.meta.observation, "visit_id", "")) or "romancal")
        meta.setdefault("roll", float(getattr(model.meta.pointing, "pa_aperture", getattr(model.meta.wcsinfo, "roll_ref", 0.0))))
        meta.setdefault("dither", "")
        header = fits.Header()
        gwcs_obj = model.meta.wcs
        if gwcs_obj is not None:
            ny, nx = sci.shape
            sip_header = gwcs_obj.to_fits_sip(bounding_box=((0, nx - 1), (0, ny - 1)), max_pix_error=0.05, degree=None)
            header.update(sip_header)
    sci = np.where(np.isfinite(sci), sci, np.nan).astype(np.float32)
    return Exposure(sci=sci, err=err, dq=dq, header=header, meta=meta, path=path)


def _replace_wcs(header: fits.Header, wcs: WCS) -> fits.Header:
    header = header.copy()
    for key in list(header.keys()):
        if re.match(r"^(CRPIX|CRVAL|CTYPE|CUNIT|CDELT|CD\d_\d|PC\d_\d|[AB]P?_\d+_\d+|[AB]P?_ORDER|A_DMAX|B_DMAX|LONPOLE|LATPOLE|WCSAXES|RADESYS|EQUINOX|MJDREF|ORIENTAT|PA_APER|RA_APER|DEC_APER)", key):
            del header[key]
    header.update(wcs.to_header(relax=True))
    return header


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def write_exposure(exposure: Exposure, path: str | Path, history: list[str] | None = None) -> Path:
    """Write an :class:`Exposure` as FITS (PRIMARY + SCI/ERR/DQ [+ EMLINE])."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    primary = fits.PrimaryHDU()
    meta = exposure.meta
    for key, name in [("RG_KIND", "kind"), ("RG_SCA", "sca"), ("RG_FIELD", "field"), ("RG_ROLL", "roll"),
                      ("RG_DITH", "dither"), ("RG_ELEM", "optical_element"), ("RG_FLAV", "flavour"), ("EXPTIME", "exptime")]:
        if meta.get(name) is not None:
            primary.header[key] = meta[name]
    if exposure.path is not None:
        primary.header["RG_SRC"] = (Path(exposure.path).name, "input rate image")
    for line in history or []:
        primary.header["HISTORY"] = line
    hdus = [
        primary,
        fits.ImageHDU(exposure.sci.astype(np.float32), header=exposure.header, name="SCI"),
        fits.ImageHDU(exposure.err.astype(np.float32), header=exposure.header, name="ERR"),
        fits.ImageHDU(exposure.dq.astype(np.uint32), name="DQ"),
    ]
    if exposure.emline is not None:
        hdus.append(fits.ImageHDU(exposure.emline.astype(np.float32), header=exposure.header, name="EMLINE"))
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return path

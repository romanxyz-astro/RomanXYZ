"""Readers and writers for Roman WFI count-rate images.

Everything downstream works on :class:`Exposure`: SCI/ERR/DQ arrays in e-/s,
a FITS header carrying a celestial WCS, and a small metadata dict.  Two input
flavours are understood:

* FITS with SCI/ERR/DQ extensions (the Wang et al. 2022 HLSS simulations).
  Their header WCS is known to be wrong (aXeSIM placeholder values), so when a
  truth catalog sits next to the image a TAN-SIP WCS is fitted from its
  pixel/sky pairs (``wcs_from_truth``) -- the simulation release notes direct
  users to the catalog for positions.
* romancal / romanisim (I-Sim) L2 ASDF (``roman_datamodels`` ``ImageModel``):
  ``data``/``err``/``dq`` in DN/s (MJy/sr once romancal's flux step has run),
  converted to e-/s with ONE gain per detector: the median of the gain reference named in
  ``meta.ref_file.gain`` (looked up in ``$CRDS_PATH``) or a configured gain (see :func:`asdf_scalar_gain`);
  the gwcs becomes an approximate FITS-SIP header.  Labels (grism vs direct,
  SCA, field, roll, exposure) come from ``meta`` (see :func:`asdf_labels`).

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


def read_exposure(path: str | Path, wcs_from_truth: bool = True, kind: str | None = None, asdf_options: dict | None = None) -> Exposure:
    """Read a rate image (FITS or ASDF) into an :class:`Exposure` (SCI/ERR in e-/s).

    ``asdf_options``: ``gain_e_per_dn`` (overrides the CRDS gain reference) and
    ``crds_path`` (defaults to ``$CRDS_PATH``).
    """

    path = Path(path)
    meta = parse_filename(path)
    if path.suffix == ".asdf":
        opts = asdf_options or {}
        exposure = _read_asdf(path, meta, gain=opts.get("gain_e_per_dn"), crds_path=opts.get("crds_path"),
                              smooth_poisson=int(opts.get("smooth_poisson_variance", 25) or 0))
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
        for key in ("RG_KIND", "RG_SCA", "RG_FIELD", "RG_ROLL", "RG_DITH", "RG_ELEM", "RG_FLAV", "EXPTIME", "RG_ZP", "RG_MJD"):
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
    "RG_ZP": "zeropoint_ab",
    "RG_MJD": "mjd",
}


_MISSING = {"", "?", "-999999", "None", "none", "N/A"}


def _valid(value) -> bool:
    return value is not None and str(value).strip() not in _MISSING


def asdf_labels(model, path: Path) -> dict:
    """Manifest labels of a roman_datamodels L2 image.

    ``kind`` follows ``exposure.type`` (``WFI_SPECTRAL`` -> grism/prism by
    ``optical_element``) and the optical element.  ``field`` is the APT
    program/plan/pass/segment/observation/visit when set, else empty (the
    grouping then falls back to sky position).  ``roll`` is the V3 position
    angle ``wcsinfo.roll_ref``; ``dither`` is the exposure number.
    """

    meta = model.meta
    element = str(meta.instrument.optical_element).upper()
    etype = str(getattr(meta.exposure, "type", "")).upper()
    if element in ("GRISM", "PRISM"):
        kind = element.lower()
    elif etype == "WFI_SPECTRAL":
        kind = "prism" if "prism" in path.name.lower() else "grism"
    else:
        kind = "grism" if "grism" in path.name.lower() else "direct"  # some simulations carry placeholder metadata
    obs = meta.observation
    parts = [getattr(obs, k, None) for k in ("program", "execution_plan", "pass", "segment", "observation", "visit")]
    field = "_".join(str(v) for v in parts) if all(_valid(v) for v in parts) else ""
    exposure = getattr(obs, "exposure", None)
    roll = getattr(meta.wcsinfo, "roll_ref", None)
    return {"kind": kind, "optical_element": element if kind == "direct" else kind.upper(),
            "sca": int(str(meta.instrument.detector).upper().replace("WFI", "")),
            "field": field, "roll": float(roll) if _valid(roll) else np.nan,
            "dither": f"e{exposure}" if _valid(exposure) else re.sub(r"[^0-9T]", "", str(getattr(meta.exposure, "start_time", ""))),
            "exptime": float(getattr(meta.exposure, "exposure_time", np.nan)),
            "ra_center": float(getattr(meta.wcsinfo, "ra_ref", np.nan)), "dec_center": float(getattr(meta.wcsinfo, "dec_ref", np.nan)),
            "flavour": "romancal",
            "guide_mode": str(getattr(getattr(meta, "guide_star", None), "guide_mode", "") or ""),
            "mjd": _start_mjd(meta.exposure)}


def _start_mjd(exposure) -> float:
    """Exposure start MJD (``meta.exposure.start_time``, an astropy Time or ISO string); NaN if absent.  Selects the
    in-flight sensitivity epoch (grism/sensitivity.py ``epochs``)."""

    t = getattr(exposure, "start_time", None)
    if t is None:
        return np.nan
    try:
        if hasattr(t, "mjd"):
            return float(t.mjd)
        from astropy.time import Time

        return float(Time(str(t)).mjd)
    except Exception:  # noqa: BLE001
        return np.nan


def asdf_gain(model, gain=None, crds_path=None) -> np.ndarray | float:
    """Gain in e-/DN: ``gain`` if given, else the reference file named in ``meta.ref_file.gain`` under ``$CRDS_PATH``."""

    import os

    if gain is not None:
        return float(gain)
    ref = str(getattr(getattr(model.meta, "ref_file", None), "gain", "") or "")
    root = crds_path or os.environ.get("CRDS_PATH")
    if ref.startswith("crds://") and root:
        path = Path(root) / "references" / "roman" / "wfi" / ref[len("crds://"):]
        if path.exists():
            import asdf

            with asdf.open(path, lazy_load=False, memmap=False) as af:
                data = np.asarray(af.tree["roman"]["data"], dtype=np.float32)
            ny, nx = model.data.shape
            if data.shape != (ny, nx):  # reference files include the 4-pixel reference border
                b = (data.shape[0] - ny) // 2
                data = data[b:b + ny, b:b + nx]
            return data
    raise ValueError(f"no gain for {getattr(model.meta, 'filename', 'ASDF file')}: set asdf.gain_e_per_dn, or CRDS_PATH "
                     f"with the reference {ref or '(none named)'}")


def asdf_scalar_gain(model, gain=None, crds_path=None) -> float:
    """One gain per detector (e-/DN) for the L2 DN/s -> e-/s conversion: ``gain`` if given, else the median of the CRDS
    gain map (:func:`asdf_gain`), the same number the AB zero point uses (``meta["gain_median"]``).

    L2 rates are flat-fielded: a uniform sky is uniform in DN/s, and romancal's ``photom`` conversion applies to every
    pixel alike.  Multiplying by the per-pixel gain map instead (earlier versions) imprinted the map (5% MAD,
    128-pixel amplifier-channel structure) times the sky on every frame: +41% pixel noise and 4x column stripes in
    the First Look (program 1061) F213 frames."""

    return float(np.nanmedian(np.asarray(asdf_gain(model, gain, crds_path), dtype=np.float64)))


def smoothed_poisson_err(err, var_poisson, size: int = 25):
    """``err`` with its Poisson part replaced by a running median of ``var_poisson`` along detector y (``size`` rows).

    The L2 Poisson variance is computed from each pixel's own measured rate, so pixels that fluctuated low get small
    errors: inverse-variance weights then lean negative (by a few per cent to ~0.1 of the pixel noise, which can
    exceed the whole signal of a faint source).  Along y -- the dispersion direction -- traces vary slowly, so the median
    keeps their cross-dispersion profile while it breaks the link between a pixel's weight and its own noise."""

    from scipy.ndimage import median_filter

    err = np.asarray(err, float)
    vp = np.asarray(var_poisson, float)
    other = np.clip(err ** 2 - np.nan_to_num(vp), 0.0, None)
    vps = median_filter(np.nan_to_num(np.clip(vp, 0.0, None)), size=(int(size), 1), mode="nearest")
    out = np.minimum(np.sqrt(other + vps), np.finfo(np.float32).max)     # flagged pixels: huge errors stay finite
    return np.where(np.isfinite(err) & np.isfinite(vp), out, err).astype(np.float32)


def _read_asdf(path: Path, meta: dict, gain=None, crds_path=None, smooth_poisson: int = 25) -> Exposure:
    import roman_datamodels as rdm

    with rdm.open(path) as model:
        meta.update({k: v for k, v in asdf_labels(model, path).items() if k not in meta or not meta[k]})
        scale = np.float32(asdf_scalar_gain(model, gain, crds_path))   # e- per DN: one value per detector (flat-fielded rates)
        cal = getattr(model.meta, "cal_step", None)
        flux_done = str(getattr(cal, "flux", "")).upper() == "COMPLETE" if cal is not None else False
        if flux_done:  # MJy/sr -> DN/s
            scale = scale / np.float32(model.meta.photometry.conversion_megajanskys)
        sci = np.asarray(model.data, dtype=np.float32) * scale
        err = np.asarray(model.err, dtype=np.float32)
        vp = getattr(model, "var_poisson", None) if smooth_poisson else None
        if vp is not None:
            err = smoothed_poisson_err(err, vp, smooth_poisson)
            meta["err_poisson_smoothed"] = int(smooth_poisson)
        err = err * scale
        dq = np.asarray(model.dq, dtype=np.uint32)
        meta["gain_median"] = float(scale)
        ph = getattr(model.meta, "photometry", None)
        try:   # AB zero point of this exposure in e-/s (as scripts/zeropoint_from_l2.py); per band, from its own keywords
            conv = float(ph.conversion_megajanskys) * 1e6 * float(ph.pixel_area) / 3631.0 / meta["gain_median"]
            meta["zeropoint_ab"] = float(-2.5 * np.log10(conv)) if np.isfinite(conv) and conv > 0 else None
        except (AttributeError, TypeError, ValueError):
            meta["zeropoint_ab"] = None
        meta.update(asdf_pointing(model))
        header = fits.Header()
        gwcs_obj = model.meta.wcs
        if gwcs_obj is not None:
            ny, nx = sci.shape
            sip_header = gwcs_obj.to_fits_sip(bounding_box=((0, nx - 1), (0, ny - 1)), max_pix_error=0.05, degree=None)
            header.update(sip_header)
    bad = ~np.isfinite(sci) | ~np.isfinite(err) | (err <= 0)
    dq = dq | np.where(bad, np.uint32(1), np.uint32(0))  # DO_NOT_USE
    sci = np.where(np.isfinite(sci), sci, np.nan).astype(np.float32)
    return Exposure(sci=sci, err=err, dq=dq, header=header, meta=meta, path=path)


#: L2 pointing keywords copied to the prepared frames (header key, meta name): the gdps trace backend places each
#: trace from the source's sky position and the exposure's WFI_CEN pointing (grism/trace.py ``gdps_pointing``).
POINTING_KEYS = (("RG_V1RA", "ra_v1"), ("RG_V1DEC", "dec_v1"), ("RG_V3PA", "pa_v3"), ("RG_TAPER", "target_aperture"),
                 ("RG_TRA", "target_ra"), ("RG_TDEC", "target_dec"), ("RG_PAAP", "pa_aperture"), ("RG_VASC", "va_scale"),
                 ("RG_CALV", "cal_version"))


def asdf_pointing(model) -> dict:
    """``meta.pointing`` (V1 / target keywords), the velocity-aberration scale and the romancal version of an L2 image."""

    meta = model.meta
    p = getattr(meta, "pointing", None)
    out = {}
    for name in ("ra_v1", "dec_v1", "pa_v3", "target_ra", "target_dec", "pa_aperture"):
        v = getattr(p, name, None) if p is not None else None
        if _valid(v):
            out[name] = float(v)
    if p is not None and _valid(getattr(p, "target_aperture", None)):
        out["target_aperture"] = str(p.target_aperture)
    k = getattr(getattr(meta, "velocity_aberration", None), "scale_factor", None)
    if _valid(k):
        out["va_scale"] = float(k)
    if _valid(getattr(meta, "calibration_software_version", None)):
        out["cal_version"] = str(meta.calibration_software_version)
    return out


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
                      ("RG_DITH", "dither"), ("RG_ELEM", "optical_element"), ("RG_FLAV", "flavour"), ("EXPTIME", "exptime"),
                      ("RG_ZP", "zeropoint_ab"), ("RG_MJD", "mjd"), *POINTING_KEYS]:
        if meta.get(name) is not None and not (name == "mjd" and not np.isfinite(float(meta[name]))):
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

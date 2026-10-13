"""Emission-line maps on the sky (grizli-style line maps), from the kinematic stamps.

Around an emission line the dispersed image of a galaxy is its line-emitting
morphology, placed by the trace at the line wavelength.  For each target and
line, every exposure's stamp (``SCI - CONTAM - CONT``) is sampled on a common
north-up sky grid through that exposure's own map, ``(x, y) = line_pixel +
M (xi, eta)``, converted to line flux per map pixel, and the exposures are
combined with inverse-variance weights.  Exposures at different roll angles
see the galaxy at different orientations on the detector, so the combination
needs this mapping; a plain stack of the stamps would not line up.

Each map pixel is ``counts / sens * pixscale^2 * |det M|``: counts per detector
pixel over the sensitivity at the line (e-/s per erg s^-1 cm^-2 A^-1, so a line
of flux F gives F x sens), times the map-pixel area in detector pixels.  Units:
10^-17 erg s^-1 cm^-2 per map pixel.  The line's own width and the source's
velocity field shift light along the dispersion by up to ~1 px (300 km/s); that
smearing is not removed.  Noise is propagated exactly through the bilinear
sampling of each exposure (but neighbouring map pixels are correlated).

Product: ``grism/linemaps/linemap_<group>_ID<id>.fits`` with, per line, ``<LINE>``,
``<LINE>_ERR`` and ``<LINE>_NEXP`` images carrying a TAN WCS centred on the source.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .. import __version__


def linemap_path(output_dir, target: str, source_id) -> Path:
    return Path(output_dir) / f"linemap_{target}_ID{source_id}.fits"


def extname(line: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", line).upper()


def _bilinear(img, var, ok, x, y):
    """Bilinear samples of ``img`` at (x, y) (FITS order arrays), their exact variance, and validity."""

    ny, nx = img.shape
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    val = np.zeros(x.shape)
    v = np.zeros(x.shape)
    good = np.ones(x.shape, bool)
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        inside = (xi >= 0) & (xi < nx) & (yi >= 0) & (yi < ny)
        xi, yi = np.clip(xi, 0, nx - 1), np.clip(yi, 0, ny - 1)
        good &= inside & ok[yi, xi]
        val += w * img[yi, xi]
        v += w ** 2 * var[yi, xi]
    return val, v, good


def line_map(stamps, pixscale: float = 0.055, size_arcsec: float = 4.0):
    """Combined sky-plane map of one line from a list of :class:`romanxyz.stamp_reader.GrismStamp`.

    Returns ``(map, err, nexp)`` in 10^-17 erg s^-1 cm^-2 per map pixel; pixel (j, i)
    is at xi = -(i - c) * pixscale (east to the left), eta = (j - c) * pixscale.
    """

    n = int(round(size_arcsec / pixscale)) | 1
    c = (n - 1) / 2.0
    jj, ii = np.mgrid[:n, :n]
    xi, eta = -(ii - c) * pixscale, (jj - c) * pixscale
    num = np.zeros((n, n))
    wsum = np.zeros((n, n))
    nexp = np.zeros((n, n), int)
    for st in stamps:
        data, var, mask = st.combined(decontaminate=True, subtract_continuum=True)
        px, py = st.predict_pixel(xi.ravel(), eta.ravel())
        val, v, good = _bilinear(data, var, mask, px, py)
        scale = pixscale ** 2 * abs(np.linalg.det(st.sky_to_pixel)) / float(st.meta["sens"]) / 1e-17
        f, fv = val * scale, v * scale ** 2
        good &= np.isfinite(f) & np.isfinite(fv) & (fv > 0)
        w = np.where(good, 1.0 / np.where(good, fv, 1.0), 0.0)
        num += (w * np.where(good, f, 0.0)).reshape(n, n)
        wsum += w.reshape(n, n)
        nexp += good.reshape(n, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(wsum > 0, num / wsum, np.nan)
        err = np.where(wsum > 0, 1.0 / np.sqrt(wsum), np.nan)
    return out, err, nexp


def write_line_maps(stamp_file, output_path, pixscale: float = 0.055, size_arcsec: float = 4.0, lines=None, config=None,
                    aperture_arcsec: float = 1.0):
    """All line maps of one stamp product; returns the path, or None when it has no stamps."""

    from astropy.io import fits

    from ..restricted import stamp_header
    from ..stamp_reader import read_stamps

    prod = read_stamps(stamp_file)
    if not prod.stamps:
        return None
    ra0, dec0 = float(prod.header["RA0"]), float(prod.header["DEC0"])
    prim = fits.PrimaryHDU()
    for key in ("ID", "RA0", "DEC0", "Z", "Z_SRC"):
        if key in prod.header:
            prim.header[key] = prod.header[key]
    prim.header["PIPELINE"] = ("RomanXYZ", "pipeline that made this file")
    prim.header["PIPEVER"] = (__version__, "pipeline version")
    prim.header["PRODUCT"] = ("LINE_MAPS", "emission-line maps on the sky")
    prim.header["PIXSCALE"] = (pixscale, "map pixel [arcsec]")
    prim.header["BUNIT"] = "1e-17 erg/s/cm2/pixel"
    prim.header["COMMENT"] = "SCI - CONTAM - CONT of every exposure, mapped with its own sky -> pixel map, inverse-variance combined"
    stamp_header(prim.header, config or {})
    hdus = [prim]
    n = int(round(size_arcsec / pixscale)) | 1
    for line in (lines or prod.lines):
        sts = prod.select(line=line)
        if not sts:
            continue
        m, e, k = line_map(sts, pixscale, size_arcsec)
        hdr = fits.Header()
        hdr["CTYPE1"], hdr["CTYPE2"] = "RA---TAN", "DEC--TAN"
        hdr["CRVAL1"], hdr["CRVAL2"] = ra0, dec0
        hdr["CRPIX1"] = hdr["CRPIX2"] = (n + 1) / 2.0
        hdr["CD1_1"], hdr["CD1_2"], hdr["CD2_1"], hdr["CD2_2"] = -pixscale / 3600, 0.0, 0.0, pixscale / 3600
        hdr["LINE"] = line
        hdr["LAMOBS"] = (float(sts[0].meta["lam_obs_um"]), "observed wavelength [um]")
        hdr["NEXPTOT"] = (len(sts), "exposures with a stamp of this line")
        jj, ii = np.mgrid[:n, :n]
        ap = (np.hypot(ii - (n - 1) / 2, jj - (n - 1) / 2) * pixscale < aperture_arcsec) & (k > 0)
        hdr["LAPER"] = (aperture_arcsec, "radius of the LFLUX aperture [arcsec]")
        hdr["LFLUX"] = (float(np.nansum(m[ap])), "line flux in r < LAPER [1e-17 erg/s/cm2]")
        hdr["LFLUXERR"] = (float(np.sqrt(np.nansum(e[ap] ** 2))), "1-sigma of LFLUX (map pixels taken as independent)")
        name = extname(line)
        hdus += [fits.ImageHDU(m.astype(np.float32), header=hdr, name=name),
                 fits.ImageHDU(e.astype(np.float32), header=hdr, name=f"{name}_ERR"),
                 fits.ImageHDU(k.astype(np.int16), header=hdr, name=f"{name}_NEXP")]
    if len(hdus) == 1:
        return None
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList(hdus).writeto(output_path, overwrite=True)
    return Path(output_path)


def make_line_maps(stamps_dir, output_dir, target: str, cfg: dict | None = None, overwrite: bool = False) -> list[dict]:
    cfg = cfg or {}
    out = []
    for f in sorted(Path(stamps_dir).glob(f"stamps_{target}_ID*.fits")):
        sid = f.stem.split("_ID")[-1]
        path = linemap_path(output_dir, target, sid)
        if path.exists() and not overwrite:
            out.append({"source_id": sid, "status": "skipped_existing"})
            continue
        try:
            res = write_line_maps(f, path, float(cfg.get("pixscale", 0.055)), float(cfg.get("size_arcsec", 4.0)), cfg.get("lines"), cfg,
                                  aperture_arcsec=float(cfg.get("aperture_arcsec", 1.0)))
            out.append({"source_id": sid, "status": "completed" if res else "skipped_no_stamps"})
        except Exception as exc:  # noqa: BLE001 - recorded per source
            out.append({"source_id": sid, "status": "error", "notes": str(exc)})
    return out

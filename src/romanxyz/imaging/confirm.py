"""Repeat confirmation of merged-catalog sources.

The merged catalog keeps each source's row from the direct exposure where its S/N is highest, so anything at the
S/N cut in one exposure -- a spike or halo fragment, a non-repeating hot pixel, a split segment -- becomes a
source.  Here every source is checked against the other exposures of the detection band:

* ``n_cover``: detection-band frames whose footprint (``edge_pix`` inside the detector) covers the source;
* ``n_det``: frames whose own catalog detects it within ``match_arcsec`` (down to that catalog's limit);
* ``repeat_confirmed``: ``n_cover < min_cover`` (too little coverage to judge: kept), or detected at least twice
  and in at least ``min_fraction`` of the covering frames.

Footprints are geometric (no bad-pixel or depth mask).  The columns are added in place, so source IDs stay as
they are; the grism source selection (``grism.source_selection.require_repeat``) uses ``repeat_confirmed``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.table import Table
from ..skyproj import project_to_frame


def repeat_detections(merged: Table, frames: list[tuple[str, str]], match_arcsec: float = 0.25, edge_pix: float = 8.0,
                      min_cover: int = 3, min_fraction: float = 0.25) -> Table:
    """Add ``n_cover``, ``n_det``, ``repeat_confirmed`` to ``merged`` (in place, returned).

    ``frames``: ``(prepared_fits, catalog_ecsv)`` of each detection-band exposure frame.
    """

    import warnings

    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.io import fits
    from astropy.wcs import WCS

    n = len(merged)
    n_cover, n_det = np.zeros(n, int), np.zeros(n, int)
    if n:
        ra, dec = np.asarray(merged["RA"], float), np.asarray(merged["DEC"], float)
        for prep, cat in frames:
            if not (Path(prep).exists() and Path(cat).exists()):
                continue
            hdr = fits.getheader(prep, "SCI")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w = WCS(hdr).celestial
            nx, ny = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
            x, y = project_to_frame(w, ra, dec, shape=(ny, nx), margin_pix=100.0)       # NaN: not on this frame
            inside = (np.isfinite(x) & np.isfinite(y) & (x >= edge_pix) & (x < nx - edge_pix)
                      & (y >= edge_pix) & (y < ny - edge_pix))
            if not inside.any():
                continue
            n_cover[inside] += 1
            t = Table.read(cat, format="ascii.ecsv")
            if not len(t):
                continue
            idx = np.flatnonzero(inside)
            _, sep, _ = SkyCoord(ra[idx], dec[idx], unit="deg").match_to_catalog_sky(
                SkyCoord(np.asarray(t["RA"], float), np.asarray(t["DEC"], float), unit="deg"))
            n_det[idx[sep < match_arcsec * u.arcsec]] += 1
    merged["n_cover"], merged["n_det"] = n_cover, n_det
    merged["repeat_confirmed"] = (n_cover < int(min_cover)) | ((n_det >= 2) & (n_det >= float(min_fraction) * n_cover))
    merged.meta["repeat_confirmation"] = {"band": merged.meta.get("detection_band", ""), "match_arcsec": float(match_arcsec),
                                          "edge_pix": float(edge_pix), "min_cover": int(min_cover),
                                          "min_fraction": float(min_fraction)}
    return merged


def covered(ra, dec, frames: list[tuple[str, str]], edge_pix: float = 8.0) -> np.ndarray:
    """Number of frames (``(prepared_fits, _)``) whose footprint, ``edge_pix`` inside the detector, covers each position."""

    import warnings

    from astropy.io import fits
    from astropy.wcs import WCS

    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    n = np.zeros(len(ra), int)
    for prep, _ in frames:
        if not Path(prep).exists():
            continue
        hdr = fits.getheader(prep, "SCI")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = WCS(hdr).celestial
        nx, ny = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
        x, y = project_to_frame(w, ra, dec, shape=(ny, nx), margin_pix=100.0)           # NaN: not on this frame
        n += np.isfinite(x) & np.isfinite(y) & (x >= edge_pix) & (x < nx - edge_pix) & (y >= edge_pix) & (y < ny - edge_pix)
    return n


def detection_frames(direct_rows, prepared_dir: Path, catalog_dir: Path, band) -> list[tuple[str, str]]:
    """``(prepared, catalog)`` of the direct frames of ``band`` (a name or a list of names; all frames if empty)."""

    bands = {str(b).upper() for b in ([band] if isinstance(band, str) else (band or []))}
    out = []
    for r in direct_rows:
        elem = str(r["optical_element"]).upper() if "optical_element" in r.colnames else ""
        if bands and elem and elem not in bands:
            continue
        stem = Path(str(r["filepath"])).stem
        out.append((str(prepared_dir / f"{stem}_bkgsub.fits"), str(catalog_dir / f"{stem}_cat.ecsv")))
    return out


def summary(merged: Table, snr_cut: float = 10.0) -> str:
    """Counts only: confirmed / rejected / exempt among sources above ``snr_cut``."""

    snr = np.asarray(merged["snr"], float)
    sel = np.isfinite(snr) & (snr >= snr_cut)
    conf = np.asarray(merged["repeat_confirmed"], bool)
    exempt = np.asarray(merged["n_cover"]) < merged.meta.get("repeat_confirmation", {}).get("min_cover", 3)
    return (f"S/N >= {snr_cut:g}: {int(sel.sum())} sources; repeat-confirmed {int((sel & conf & ~exempt).sum())}, "
            f"exempt (low coverage) {int((sel & exempt).sum())}, rejected {int((sel & ~conf).sum())}")

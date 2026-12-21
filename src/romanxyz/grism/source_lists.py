"""Map direct-image sources into grism exposures (port of SAPPHIRES wfss/source_lists.py).

SAPPHIRES projects catalog RA/Dec through the grism exposure's WCS and keeps a
source when the NIRCam pick-off-mirror spectral-coverage map exceeds 5%.
Roman has no pick-off mirror, so coverage is computed from the trace model:
the fraction of the order-1 trace (within the extraction wavelength range)
that lands on the detector.  Sources outside the SCA in the direct frame are
kept if their trace still falls on it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.table import Table


def select_extraction_sources(catalog: Table, min_snr: float = 0.0, max_sources: int = 0,
                              min_flux_radius: float = 0.0, require_repeat: bool = False, ids_file: str = "") -> tuple[Table, str]:
    """Thin the direct catalog to sources worth an extraction (SAPPHIRES direct_catalog.py).

    ``min_flux_radius`` (px, half-light radius): keep only sources larger than this, e.g. 1 to drop point
    sources and residual hot pixels.
    """

    n_in = len(catalog)
    table = catalog
    applied = []
    if ids_file:                                   # an explicit list wins: no other cut
        p = Path(ids_file)
        ids = (np.asarray(Table.read(p, format="ascii.ecsv")["ID"], int) if p.suffix == ".ecsv"
               else np.loadtxt(p, dtype=int, ndmin=1))
        table = table[np.isin(np.asarray(table["ID"], int), ids)]
        return table, f"{n_in} -> {len(table)} sources (ID list {p.name})"
    if min_flux_radius and min_flux_radius > 0 and "flux_radius" in table.colnames:
        r = np.asarray(table["flux_radius"], dtype=float)
        table = table[np.isfinite(r) & (r > float(min_flux_radius))]
        applied.append(f"flux_radius>{float(min_flux_radius):g} px")
    if min_snr and min_snr > 0 and "snr" in table.colnames:
        snr = np.asarray(table["snr"], dtype=float)
        table = table[np.isfinite(snr) & (snr >= float(min_snr))]
        applied.append(f"snr>={float(min_snr):g}")
    if require_repeat and "repeat_confirmed" in table.colnames:      # imaging/confirm.py
        table = table[np.asarray(table["repeat_confirmed"], bool)]
        applied.append("repeat-confirmed")
    if max_sources and max_sources > 0 and len(table) > int(max_sources):
        flux = np.nan_to_num(np.asarray(table["kron_flux"], dtype=float), nan=-np.inf)
        table = table[np.sort(np.argsort(flux, kind="stable")[::-1][: int(max_sources)])]
        applied.append(f"brightest {int(max_sources)} by kron_flux")
    note = f"{n_in} -> {len(table)} sources" + (f" ({', '.join(applied)})" if applied else " (no selection)")
    return table, note


def trace_coverage(trace_model, sca: int, x0, y0, npix: int = 4088, edge: int = 4, aperture: int = 10) -> np.ndarray:
    """Fraction of each source's trace that falls on the detector."""

    xb, yb, xr, yr = trace_model.trace_extent(sca, x0, y0)
    length = yr - yb
    with np.errstate(invalid="ignore"):
        y_lo = np.clip(yb, edge, npix - 1 - edge)
        y_hi = np.clip(yr, edge, npix - 1 - edge)
        frac = np.clip((y_hi - y_lo) / length, 0.0, 1.0)
        x_mid = 0.5 * (xb + xr)
        on_x = (x_mid >= aperture + 1) & (x_mid <= npix - 2 - aperture)
    return np.where(np.isfinite(frac) & on_x, frac, 0.0)


def build_grism_source_list(header, sca: int, catalog: Table, trace_model, output_path: str | Path,
                            min_coverage: float = 0.3, npix: int = 4088, aperture: int = 10,
                            x_margin: float = 200.0, y_margin: float = 1100.0) -> Path:
    """Write ``<grism>_sources.ecsv`` (ID, x0, y0, coverage) for one grism exposure."""

    from astropy.wcs import WCS

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    from ..skyproj import project_to_frame

    # guarded projection: far-off sources are not projected, non-converged SIP inversions are dropped (NaN)
    x, y = project_to_frame(WCS(header), np.asarray(catalog["RA"], float), np.asarray(catalog["DEC"], float),
                            shape=(npix, npix), margin_pix=max(x_margin, y_margin) + 1000.0)
    near = (x > -x_margin) & (x < npix + x_margin) & (y > -y_margin) & (y < npix + y_margin)
    idx = np.where(near)[0]
    out = Table(names=["ID", "x0", "y0", "coverage"], dtype=[int, float, float, float])
    if idx.size:
        cov = trace_coverage(trace_model, sca, x[idx], y[idx], npix=npix, aperture=aperture)
        keep = cov >= float(min_coverage)
        out = Table({"ID": np.asarray(catalog["ID"])[idx][keep], "x0": x[idx][keep], "y0": y[idx][keep], "coverage": cov[keep]})
    out.meta["sca"] = int(sca)
    out.meta["n_catalog"] = len(catalog)
    out.write(output_path, format="ascii.ecsv", overwrite=True)
    return output_path

"""1-D extraction from combined 2-D spectra.

Two estimators are written side by side for every source:

``boxcar`` (SAPPHIRES ``wfss/extract1d.py``)
    Sum of ``2 * aperture + 1`` cross-dispersion rows, the box re-centred on
    the source's measured profile.  Simple and model-free, but it misses the
    wings of extended sources.

``optimal`` (Horne 1986)
    ``F = sum_k c_k S_k`` with ``c_k = (P_k / V_k) / sum_k (P_k^2 / V_k)``, where
    ``P`` is the source's spatial profile normalised over the full 2-D aperture
    (measured per wavelength chunk from the contamination-subtracted spectrum).
    It recovers the total flux in the aperture at higher S/N.

Errors include the nearest-neighbour covariances carried in the 2-D products
(``COVX2D`` across the trace, ``COVL2D`` along wavelength):
``var(F) = sum_k c_k^2 V_k + 2 sum_k c_k c_{k+1} COVX_k``, and ``*_cov`` columns
give ``cov(F_j, F_{j+1})`` between neighbouring wavelength bins.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .. import __version__

COLUMNS = ["wavelength_um", "flux", "fluxerr", "line_flux", "contam", "flux_cov",
           "flux_opt", "fluxerr_opt", "line_flux_opt", "contam_opt", "flux_cov_opt",
           "contam_err", "contam_err_opt"]


def cross_dispersion_center(spec2d, wht2d, nominal: float, max_shift: float = 3.0, min_snr: float = 5.0) -> tuple[float, float]:
    """Weighted cross-dispersion centroid of the wavelength-collapsed profile, and its peak S/N."""

    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.nan_to_num(wht2d)
        prof = np.nansum(np.nan_to_num(spec2d) * w, axis=1) / np.nansum(w, axis=1)
        prof_err = 1.0 / np.sqrt(np.nansum(w, axis=1))
    rows = np.arange(prof.size)
    window = np.abs(rows - nominal) <= max_shift + 1.5
    if not np.any(window) or not np.any(np.isfinite(prof[window])):
        return float(nominal), 0.0
    peak = rows[window][np.nanargmax(prof[window])]
    snr = float(prof[peak] / prof_err[peak]) if np.isfinite(prof_err[peak]) and prof_err[peak] > 0 else 0.0
    if snr < min_snr:
        return float(nominal), snr
    sel = np.abs(rows - peak) <= 2
    weights = np.clip(np.nan_to_num(prof[sel]), 0, None)
    if weights.sum() <= 0:
        return float(nominal), snr
    center = float(np.sum(rows[sel] * weights) / weights.sum())
    return float(np.clip(center, nominal - max_shift, nominal + max_shift)), snr


def _profile_from(data, wht, center: float | None = None, max_shift: float = 3.0):
    """Weighted mean cross-dispersion profile of ``data`` (rows x bins), normalised to unit sum, and its S/N.

    The profile keeps the contiguous run of positive rows around its peak and
    is zero beyond.  Real PSF/galaxy wings are positive and stay in, so the
    optimal estimate returns the flux of the whole run (truncating at a S/N
    threshold instead would return only the core flux).  Where the wing goes
    negative -- noise, or a contamination model that over-subtracts a
    neighbour -- the run ends: negative wing values would shrink the
    normalisation and bias the flux low by the over-subtracted fraction.
    """

    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(np.isfinite(data), wht, 0.0)
        den = w.sum(axis=1)
        prof = np.where(den > 0, np.nansum(np.nan_to_num(data) * w, axis=1) / den, 0.0)
        err2 = np.where(den > 0, 1.0 / np.where(den > 0, den, 1.0), 0.0)
    keep = np.zeros(prof.size, bool)
    near = np.ones(prof.size, bool) if center is None else np.abs(np.arange(prof.size) - center) <= max_shift
    if np.any((prof > 0) & near):
        peak = int(np.argmax(np.where(near, prof, -np.inf)))  # the source, not a brighter neighbour
        lo, hi = peak, peak
        while lo > 0 and prof[lo - 1] > 0:
            lo -= 1
        while hi < prof.size - 1 and prof[hi + 1] > 0:
            hi += 1
        keep[lo:hi + 1] = True
    prof = np.where(keep, prof, 0.0)
    total, total_err = prof.sum(), np.sqrt(err2[keep].sum())
    snr = float(total / total_err) if total_err > 0 else 0.0
    return (prof / total if total > 0 else np.zeros_like(prof)), snr


def spatial_profile(spec2d, wht2d, n_chunks: int = 8, min_snr: float = 10.0, fallback_sigma: float = 1.0,
                    fallback_center: float | None = None) -> np.ndarray:
    """Normalised spatial profile ``P[k, j]`` (rows x wavelength bins) for optimal extraction.

    The profile is measured in ``n_chunks`` wavelength chunks; chunks reaching
    ``min_snr`` are interpolated linearly in wavelength (the PSF widens with
    wavelength).  If no chunk qualifies, one wavelength-averaged profile is
    used; if that is still too faint, a Gaussian of width ``fallback_sigma``.
    Each column sums to one over the aperture.
    """

    n_rows, n_bins = spec2d.shape
    valid_cols = np.where((np.nansum(wht2d, axis=0) > 0) & np.any(np.isfinite(spec2d), axis=0))[0]
    out = np.zeros((n_rows, n_bins))
    if valid_cols.size == 0:
        return out
    edges = np.linspace(valid_cols[0], valid_cols[-1] + 1, n_chunks + 1).astype(int)
    centers, profiles = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        p, snr = _profile_from(spec2d[:, a:b], wht2d[:, a:b], fallback_center)
        if snr >= min_snr:
            centers.append(0.5 * (a + b - 1))
            profiles.append(p)
    if len(profiles) >= 2:
        prof = np.array(profiles)
        cols = np.arange(n_bins)
        for k in range(n_rows):
            out[k] = np.interp(cols, centers, prof[:, k])
    else:
        p, snr = (profiles[0], min_snr) if profiles else _profile_from(spec2d, wht2d, fallback_center)
        if snr < min_snr:
            c = (n_rows - 1) / 2.0 if fallback_center is None else fallback_center
            p = np.exp(-0.5 * ((np.arange(n_rows) - c) / max(fallback_sigma, 0.3)) ** 2)
        out[:] = p[:, None]
    norm = out.sum(axis=0)
    return np.where(norm > 0, out / np.where(norm > 0, norm, 1.0), 0.0)


def weighted_sum(planes: dict, weights: np.ndarray, var: np.ndarray, covx: np.ndarray, covl: np.ndarray):
    """``sum_k c_k X_k`` for each plane, plus its variance and neighbour-bin covariance.

    ``weights`` (rows x bins) are the extraction coefficients ``c``; ``var``,
    ``covx`` (rows k,k+1) and ``covl`` (bins j,j+1) describe the 2-D noise.
    """

    good = np.isfinite(var) & (var > 0) & (weights != 0)
    c = np.where(good, weights, 0.0)
    out = {name: np.nansum(np.where(good, plane, 0.0) * c, axis=0) for name, plane in planes.items()}
    v = np.where(good, var, 0.0)
    variance = np.sum(c ** 2 * v, axis=0) + 2.0 * np.sum(c[:-1] * c[1:] * covx[:-1], axis=0)
    cov_next = np.zeros(var.shape[1])
    cov_next[:-1] = np.sum(c[:, :-1] * c[:, 1:] * covl[:, :-1], axis=0)
    return out, np.clip(variance, 0.0, None), cov_next


def extract_1d_spectrum(spec2d_path, output_path=None, aperture: int = 2, recenter: bool = True, recenter_max: float = 3.0,
                        min_valid_pixels: int = 150, optimal: bool = True):
    """Write the boxcar (and optimal) 1-D spectrum of a ``spec_2d_*_comb.fits`` product.

    Returns the output path, or ``None`` when fewer than ``min_valid_pixels``
    wavelength bins carry data.
    """

    from astropy.io import ascii, fits
    from astropy.table import Table

    spec2d_path = Path(spec2d_path)
    with fits.open(spec2d_path) as hdul:
        spec2d = np.asarray(hdul["SPEC2D"].data, dtype=float)
        line2d = np.asarray(hdul["LINE2D"].data, dtype=float)
        contam2d = np.asarray(hdul["CONTAM2D"].data, dtype=float) if "CONTAM2D" in hdul else np.zeros_like(line2d)
        contamerr2d = np.asarray(hdul["CONTAMERR2D"].data, dtype=float) if "CONTAMERR2D" in hdul else np.zeros_like(line2d)
        wht2d = np.nan_to_num(np.asarray(hdul["WHT2D"].data, dtype=float))
        covx = np.nan_to_num(np.asarray(hdul["COVX2D"].data, dtype=float)) if "COVX2D" in hdul else np.zeros_like(spec2d)
        covl = np.nan_to_num(np.asarray(hdul["COVL2D"].data, dtype=float)) if "COVL2D" in hdul else np.zeros_like(spec2d)
        header = hdul["SPEC2D"].header
        primary = hdul[0].header.copy()
    wave = header["WAVE_1"] + np.arange(header["NAXIS1"]) * header["D_WAVE"]
    has_data = (wht2d.sum(axis=0) > 0) & np.any(np.isfinite(spec2d), axis=0)
    if has_data.sum() < min_valid_pixels:
        return None
    with np.errstate(divide="ignore"):
        var = np.where(wht2d > 0, 1.0 / np.where(wht2d > 0, wht2d, 1.0), np.inf)
    planes = {"flux": spec2d, "line_flux": line2d, "contam": contam2d, "contam_err": contamerr2d}  # contam_err: correlated, summed linearly

    nominal = (spec2d.shape[0] - 1) / 2.0
    center, prof_snr = cross_dispersion_center(spec2d, wht2d, nominal, recenter_max) if recenter else (nominal, 0.0)
    yc = int(round(center))
    box = np.zeros_like(spec2d)
    box[max(yc - aperture, 0):yc + aperture + 1] = 1.0
    res, bvar, bcov = weighted_sum(planes, box, var, covx, covl)
    complete = np.sum((box > 0) & np.isfinite(var) & (wht2d > 0), axis=0) == (2 * aperture + 1)
    columns = {"wavelength_um": wave, "flux": res["flux"], "fluxerr": np.sqrt(bvar), "line_flux": res["line_flux"],
               "contam": res["contam"], "flux_cov": bcov}
    columns["contam_err"] = res["contam_err"]
    for name in ("flux", "fluxerr", "line_flux", "contam", "flux_cov", "contam_err"):
        columns[name] = np.where(complete & has_data, columns[name], np.nan)

    if optimal:
        sigma = _catalog_sigma(primary)
        P = spatial_profile(spec2d - contam2d, wht2d, fallback_sigma=sigma, fallback_center=center)
        with np.errstate(invalid="ignore", divide="ignore"):
            num = np.where(np.isfinite(var), P / var, 0.0)
            den = np.sum(P * num, axis=0)
            c = np.where(den > 0, num / den, 0.0)
        ores, ovar, ocov = weighted_sum(planes, c, var, covx, covl)
        ok = (den > 0) & has_data
        columns.update({"flux_opt": np.where(ok, ores["flux"], np.nan), "fluxerr_opt": np.where(ok, np.sqrt(ovar), np.nan),
                        "line_flux_opt": np.where(ok, ores["line_flux"], np.nan), "contam_opt": np.where(ok, ores["contam"], np.nan),
                        "contam_err_opt": np.where(ok, ores["contam_err"], np.nan),
                        "flux_cov_opt": np.where(ok, ocov, np.nan)})
    else:
        columns.update({name: np.full(wave.size, np.nan) for name in COLUMNS[6:] if name not in columns})

    table = Table([columns[name] for name in COLUMNS], names=COLUMNS)
    table["wavelength_um"].info.format = ".5f"
    for name in COLUMNS[1:]:
        table[name].info.format = ".6g"
    table.meta["comments"] = ["-" * 70]
    for card in list(primary.cards)[4:]:
        table.meta["comments"].append(" = ".join(map(str, card[:2])))
    table.meta["comments"].extend([
        "-" * 70,
        f"Flux unit: f_lambda in {header.get('BUNIT', '1e-17 erg/s/cm2/A')}; *_cov in its square",
        f"Boxcar: rows {max(yc - aperture, 0)}-{yc + aperture} (nominal centre {nominal:.0f}; profile S/N {prof_snr:.1f})",
        "Optimal: Horne (1986) weights from the contamination-subtracted profile over the full aperture",
        "flux: total (contamination NOT removed); line_flux: continuum-filtered; contam: neighbour model in the same weights",
        "contam_err: 1-sigma systematic uncertainty of contam (decontaminated flux - contam has error fluxerr (+) contam_err)",
        "flux_cov: covariance with the next wavelength bin",
        f"Produced with RomanXYZ {__version__}: Roman eXtraction by YZ, {time.strftime('%Y-%m-%d')}",
        "-" * 70,
    ])
    if output_path is None:
        output_path = spec2d_path.with_name(spec2d_path.name.replace("spec_2d", "spec_1d").replace(".fits", ".dat"))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ascii.write(table, output_path, format="commented_header", overwrite=True)
    return output_path


def read_1d_spectrum(path):
    """Read a RomanXYZ 1-D product into an astropy Table."""

    from astropy.io import ascii

    return ascii.read(path, format="commented_header")


def _catalog_sigma(primary) -> float:
    """Gaussian cross-dispersion sigma from the catalog shape copied into the header (fallback 1 px)."""

    from .contamination import cross_sigma

    try:
        return float(cross_sigma(primary["A"], primary["B"], primary["THETA"]))
    except KeyError:
        return 1.0

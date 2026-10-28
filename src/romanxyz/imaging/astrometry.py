"""Astrometric matching and WCS correction (ported from SAPPHIRES imaging/astrometry.py).

The solve is SAPPHIRES's: bright DAOStarFinder detections are cross-matched to
a reference catalog, a 2-D offset histogram isolates the true matches, and a
shift (dRA, dDEC, arcsec) plus a small rotation (theta, deg) is fitted.  The
same correction is applied to the direct image and, through ``pair_key``, to
its grism partner -- as SAPPHIRES applies ``astrometry_row`` in
``build_grism_source_list``.

Reference catalogs: an explicit ECSV/FITS with ra/dec (Gaia for real data), or
for the Wang et al. 2022 simulations the truth catalog (``reference_from_truth``).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from astropy.table import Table

OFFSET_COLUMNS = ["pair_key", "file", "n_detected", "n_match", "dRA", "dDEC", "dRA_err", "dDEC_err",
                  "theta", "theta_err", "residual_rms_arcsec", "status", "notes"]


def detect_point_sources(sci: np.ndarray, header, config: dict | None = None) -> Table:
    """DAOStarFinder detections with sky positions (port of ``detect_sources_in_cal``)."""

    from astropy import wcs
    from astropy.stats import SigmaClip, sigma_clipped_stats
    from photutils.background import Background2D, MedianBackground
    from photutils.detection import DAOStarFinder

    config = config or {}
    box_size = tuple(config.get("box_size", (64, 64)))
    filter_size = tuple(config.get("filter_size", (5, 5)))
    sigma = float(config.get("sigma", 3.0))
    maxiters = int(config.get("maxiters", 10))
    fwhm = float(config.get("fwhm", 1.5))
    threshold = float(config.get("threshold", 10.0))

    detect_img = np.nan_to_num(np.asarray(sci, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    bkg = Background2D(detect_img, box_size, filter_size=filter_size,
                       sigma_clip=SigmaClip(sigma=sigma, maxiters=maxiters), bkg_estimator=MedianBackground())
    sl = _central_slice(detect_img.shape)
    detect_std = sigma_clipped_stats(detect_img[sl].ravel()[::5], sigma=sigma, maxiters=maxiters)[-1]
    detect_std = detect_std if np.isfinite(detect_std) and detect_std > 0 else float(np.nanstd(detect_img))
    found = DAOStarFinder(fwhm=fwhm, threshold=threshold)((detect_img - bkg.background) / detect_std)
    if found is None:
        found = Table(names=["x_centroid", "y_centroid", "peak"], dtype=[float, float, float])
    if len(found):
        sky = wcs.utils.pixel_to_skycoord(found["x_centroid"], found["y_centroid"], wcs.WCS(header))
        found["ra"], found["dec"] = sky.ra.deg, sky.dec.deg
    else:
        found["ra"], found["dec"] = [], []
    return found


def apply_wcs_correction(header, solution: dict):
    """Return a copy of ``header`` with the solved shift/rotation applied (port)."""

    hdr = header.copy()
    cos_dec = np.cos(np.deg2rad(float(hdr["CRVAL2"])))
    hdr["CRVAL1"] -= solution["dRA"] / cos_dec / 3600.0
    hdr["CRVAL2"] -= solution["dDEC"] / 3600.0
    matrix_keys = ("PC1_1", "PC1_2", "PC2_1", "PC2_2") if "PC1_1" in hdr else ("CD1_1", "CD1_2", "CD2_1", "CD2_2")
    if all(key in hdr for key in matrix_keys):
        matrix = np.array([[hdr[matrix_keys[0]], hdr[matrix_keys[1]]], [hdr[matrix_keys[2]], hdr[matrix_keys[3]]]])
        t = np.deg2rad(-solution["theta"])
        rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        matrix = np.matmul(matrix, rot)
        hdr[matrix_keys[0]], hdr[matrix_keys[1]] = matrix[0]
        hdr[matrix_keys[2]], hdr[matrix_keys[3]] = matrix[1]
    hdr["RG_ASTRO"] = (True, "astrometric correction applied")
    hdr["HISTORY"] = f"Astrometry correction by RomanXYZ on {time.strftime('%Y/%m/%d')}"
    hdr["HISTORY"] = f"dRA={solution['dRA']:.5f} arcsec, dDEC={solution['dDEC']:.5f} arcsec, theta={solution['theta']:.7f} deg"
    return hdr


def reference_from_truth(truth_files, mag_max: float = 22.0) -> Table:
    """Build an astrometric reference catalog from simulation truth tables."""

    from ..io import read_mot, valid_sky

    rows = []
    for path in sorted(set(str(p) for p in truth_files if str(p))):
        mot = read_mot(path)
        ok = valid_sky(np.asarray(mot["RA"], float), np.asarray(mot["DEC"], float)) & (mot["MAG_F158W"] < mag_max)
        rows.append(Table({"id": mot["NUMBER"][ok], "ra": mot["RA"][ok], "dec": mot["DEC"][ok], "mag": mot["MAG_F158W"][ok]}))
    if not rows:
        return Table(names=["id", "ra", "dec", "mag"])
    from astropy.table import unique, vstack

    return unique(vstack(rows), keys="id")


def solve_astrometric_offset(
    cal_file: str | Path,
    sources: Table,
    ref_ra,
    ref_dec,
    plots_dir: str | Path | None = None,
    config: dict | None = None,
    plot_label: str | None = None,
    center: tuple[float, float] | None = None,
) -> dict:
    """Cross-match detections to a reference catalog and solve shifts/rotation."""

    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astropy.stats import SigmaClip, sigma_clipped_stats
    from scipy import optimize

    config = config or {}
    n_bright = int(config.get("n_bright", 500))
    radius = float(config.get("radius_arcsec", 0.5))
    dbin = float(config.get("histogram_bin_arcsec", 0.5))
    min_n_match = int(config.get("min_n_match", 3))
    solve_rotation = bool(config.get("solve_rotation", True))

    if len(sources) == 0:
        raise ValueError("No sources detected for astrometry")
    order = np.argsort(np.asarray(sources["peak"], dtype=float))[-n_bright:]
    detections = sources[order]
    det_coord = SkyCoord(detections["ra"], detections["dec"], unit=(u.deg, u.deg))
    crval1, crval2 = (float(v) for v in center)
    center = SkyCoord(crval1, crval2, unit=(u.deg, u.deg))

    ref_coord = SkyCoord(ref_ra, ref_dec, unit=(u.deg, u.deg))
    ref_coord = ref_coord[center.separation(ref_coord) < float(config.get("reference_search_arcmin", 6.0)) * u.arcmin]
    if len(ref_coord) < min_n_match:
        raise ValueError(f"Reference catalog has too few sources near {Path(cal_file).name}")

    idx_det, d2d, _ = ref_coord.match_to_catalog_sky(det_coord)
    keep_ref = np.where(d2d < radius * u.arcsec)[0]
    idx_det = idx_det[keep_ref]
    if len(idx_det) < min_n_match:
        raise ValueError(f"Too few matched sources ({len(idx_det)}) for {Path(cal_file).name}")

    ra_offset = ((det_coord[idx_det].ra - ref_coord[keep_ref].ra) * np.cos(ref_coord[keep_ref].dec)).to(u.arcsec).value
    dec_offset = (det_coord[idx_det].dec - ref_coord[keep_ref].dec).to(u.arcsec).value
    clipped_idx = _histogram_clip(ra_offset, dec_offset, dbin)
    ra_clip = ra_offset[clipped_idx]
    dec_clip = dec_offset[clipped_idx]
    idx_det_clip = idx_det[clipped_idx]
    if len(ra_clip) < min_n_match:
        raise ValueError(f"Too few clipped matches ({len(ra_clip)}) for {Path(cal_file).name}")

    d_ra, ra_std = sigma_clipped_stats(ra_clip)[1:]
    d_dec, dec_std = sigma_clipped_stats(dec_clip)[1:]
    theta = theta_err = 0.0
    if solve_rotation and len(ra_clip) >= max(min_n_match, 4):
        try:
            sigma_clip = SigmaClip(sigma=3.0)
            linear = lambda x, k, b: x * k + b
            det_used = det_coord[idx_det_clip]
            poly_dec_dra = optimize.curve_fit(linear, det_used.dec.value, ra_clip)[0]
            poly_ra_ddec = optimize.curve_fit(linear, det_used.ra.value, dec_clip)[0]
            keep = np.where(~np.ma.getmaskarray(sigma_clip(np.polyval(poly_dec_dra, det_used.dec.value) - ra_clip)))[0]
            poly_dec_dra, pcov_dec_dra = optimize.curve_fit(linear, det_used.dec.value[keep], ra_clip[keep])
            keep2 = np.where(~np.ma.getmaskarray(sigma_clip(np.polyval(poly_ra_ddec, det_used.ra.value) - dec_clip)))[0]
            poly_ra_ddec, pcov_ra_ddec = optimize.curve_fit(linear, det_used.ra.value[keep2], dec_clip[keep2])
            perr_dec_dra = np.sqrt(np.diag(pcov_dec_dra))
            perr_ra_ddec = np.sqrt(np.diag(pcov_ra_ddec))
            cos_factor = np.cos(np.deg2rad(np.median(det_used.dec.value)))
            theta = (poly_dec_dra[0] / perr_dec_dra[0] - poly_ra_ddec[0] / perr_ra_ddec[0]) / (
                1 / perr_dec_dra[0] + cos_factor / perr_ra_ddec[0]
            ) / 3600.0
            theta_err = math.sqrt(perr_dec_dra[0] ** 2 + (perr_ra_ddec[0] / cos_factor) ** 2) / 2.0 / 3600.0
            theta = float(np.rad2deg(theta))
            theta_err = float(np.rad2deg(theta_err))
            d_ra = float(crval2 * poly_dec_dra[0] + poly_dec_dra[1])
            d_dec = float(crval1 * poly_ra_ddec[0] + poly_ra_ddec[1])
        except Exception:
            theta = theta_err = 0.0

    residual_rms = float(np.sqrt(np.nanmean((ra_clip - d_ra) ** 2 + (dec_clip - d_dec) ** 2)))
    if plots_dir:
        write_astrometry_plot(cal_file, ra_offset, dec_offset, ra_clip, dec_clip, d_ra, d_dec, plots_dir, plot_label=plot_label)
    return {
        "n_detected": len(sources),
        "n_match": int(len(ra_clip)),
        "dRA": float(d_ra),
        "dDEC": float(d_dec),
        "dRA_err": float(ra_std / np.sqrt(len(ra_clip))),
        "dDEC_err": float(dec_std / np.sqrt(len(dec_clip))),
        "theta": float(theta),
        "theta_err": float(theta_err),
        "residual_rms_arcsec": residual_rms,
    }


def write_astrometry_plot(cal_file, ra_offset, dec_offset, ra_clip, dec_clip, d_ra, d_dec, plots_dir, plot_label: str | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    stem = plot_label or Path(cal_file).stem
    path = plots_dir / f"{stem}_astrometry.png"
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    ax.plot(ra_offset, dec_offset, marker=".", color="0.6", ls="none")
    ax.plot(ra_clip, dec_clip, marker=".", color="black", ls="none")
    ax.plot(d_ra, d_dec, marker="+", color="red", ms=18, mew=2, ls="none")
    ax.axhline(0, color="0.6", ls="--")
    ax.axvline(0, color="0.6", ls="--")
    lim = max(0.5, min(2.5, np.nanmax(np.abs([ra_offset, dec_offset])) * 1.1))
    ax.set(xlabel="dRA arcsec", ylabel="dDec arcsec", xlim=(-lim, lim), ylim=(-lim, lim), aspect=1)
    ax.set_title(stem)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def _histogram_clip(ra_offset, dec_offset, dbin):
    ra_bins = np.arange(ra_offset.min() - 0.01 - dbin / 2, ra_offset.max() + dbin + 0.01, dbin)
    dec_bins = np.arange(dec_offset.min() - 0.01 - dbin / 2, dec_offset.max() + dbin + 0.01, dbin)
    hist = np.histogram2d(ra_offset, dec_offset, bins=(ra_bins, dec_bins))[0]
    idx_ra, idx_dec = np.where(hist == np.nanmax(hist))
    idx_ra, idx_dec = int(idx_ra[0]), int(idx_dec[0])
    return np.where(
        (ra_offset > ra_bins[idx_ra] - 1.5 * dbin)
        & (ra_offset < ra_bins[idx_ra] + 1.5 * dbin)
        & (dec_offset > dec_bins[idx_dec] - 1.5 * dbin)
        & (dec_offset < dec_bins[idx_dec] + 1.5 * dbin)
    )[0]


def _central_slice(shape):
    y0, x0 = int(shape[0] * 0.1), int(shape[1] * 0.1)
    y1, x1 = int(shape[0] * 0.9), int(shape[1] * 0.9)
    return np.s_[y0:y1, x0:x1]


def read_reference_coordinates(reference_catalog: str | Path):
    table = Table.read(reference_catalog)
    lower = {name.lower(): name for name in table.colnames}
    if "ra" in lower and "dec" in lower:
        return np.asarray(table[lower["ra"]], dtype=float), np.asarray(table[lower["dec"]], dtype=float)
    if "skycoord" in lower:
        coord = table[lower["skycoord"]]
        return coord.ra.deg, coord.dec.deg
    raise ValueError("Astrometric reference catalog must have ra/dec columns or a skycoord column")



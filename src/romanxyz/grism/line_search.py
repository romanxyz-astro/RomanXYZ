"""Emission-line search on 1-D spectra (SAPPHIRES wfss/line_search.py, generalised).

SAPPHIRES searches LW spectra for the [OIII] doublet.  Roman's 1.0-1.93 um
window carries Halpha (0.5 < z < 1.9), [OIII]+Hbeta (1.0 < z < 2.8) and [OII]
(1.7 < z < 4.2).  The peak finder and Gaussian fit are SAPPHIRES's; the
identification scores every (anchor line, redshift) hypothesis by the S/N of
the other lines found at their predicted positions and keeps the best.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Vacuum rest wavelengths (A).
LINES = {
    "Halpha": 6564.61,
    "[NII]6585": 6585.27,
    "[SII]6718": 6718.29,
    "[SII]6733": 6732.67,
    "[OIII]5008": 5008.24,
    "[OIII]4960": 4960.30,
    "Hbeta": 4862.68,
    "Hgamma": 4341.68,
    "[OII]3728": 3728.48,
    "[NeIII]3870": 3870.86,
}
ANCHORS = ("Halpha", "[OIII]5008", "[OII]3728", "Hbeta")
#: Roman grism resolution R = 460 lambda/um, i.e. a constant ~21.7 A FWHM.
RESOLUTION_FWHM_A = 1e4 / 460.0


def gaussian(x, amp, cen, wid):
    return amp * np.exp(-((x - cen) ** 2) / (2 * wid**2))


def find_peaks(wave, flux, error, snr_threshold: float = 3.0):
    from scipy import signal

    snr = flux / error
    peaks, _ = signal.find_peaks(np.nan_to_num(snr), height=snr_threshold)
    return np.asarray([p for p in peaks if 1 < p < len(snr) - 2 and snr[p - 1] > 1.5 and snr[p + 1] > 1.5])


def fit_gaussian(wave, flux, peak_idx, half_width: int = 12):
    from scipy import optimize

    sl = slice(max(peak_idx - half_width, 0), peak_idx + half_width + 1)
    p0 = [flux[peak_idx], wave[peak_idx], RESOLUTION_FWHM_A / 2.355]
    return optimize.curve_fit(gaussian, wave[sl], flux[sl], p0=p0, maxfev=2000)[0]


def window_sigma(error, cov, sl) -> float:
    """1-sigma error of ``sum(flux[sl])`` including neighbouring-bin covariance ``cov``."""

    var = np.nansum(error[sl] ** 2)
    if cov is not None:
        c = np.nan_to_num(cov[sl])
        var += 2.0 * np.sum(c[:-1])  # cov[j] pairs bin j with j+1, both inside the window
    return float(np.sqrt(var)) if var > 0 else 0.0


def process_spectrum(wave, flux, error, min_snr: float = 5.0, cov=None):
    """Detected lines as ``(centre_A, fwhm_A, snr, flux)``; flux in spectrum units x A."""

    lines = []
    for peak in find_peaks(wave, flux, error):
        try:
            amp, cen, wid = fit_gaussian(wave, flux, peak)
        except Exception:  # noqa: BLE001 - failed fits are just not lines
            continue
        fwhm = 2.355 * abs(wid)
        line_flux = amp * abs(wid) * np.sqrt(2 * np.pi)
        dlam = np.nanmedian(np.diff(wave))
        flux_err = window_sigma(error, cov, slice(max(peak - 2, 0), peak + 3)) * dlam
        snr = line_flux / flux_err if flux_err > 0 else 0.0
        if snr >= min_snr and 0.5 * RESOLUTION_FWHM_A <= fwhm <= 8 * RESOLUTION_FWHM_A and wave[0] < cen < wave[-1]:
            lines.append((float(cen), float(fwhm), float(snr), float(line_flux)))
    return lines


def _snr_at(wave, flux, error, center, half: int = 2, cov=None):
    i = int(np.argmin(np.abs(wave - center)))
    if i <= half or i >= len(wave) - half - 1 or abs(wave[i] - center) > 30:
        return np.nan
    sl = slice(i - half, i + half + 1)
    sigma = window_sigma(error, cov, sl)
    return float(np.nansum(flux[sl]) / sigma) if sigma > 0 else np.nan


def identify_redshift(wave, flux, error, detected, partner_snr: float = 2.0, cov=None):
    """Best (anchor, z) hypothesis.  Returns a dict or ``None``."""

    best = None
    for cen, fwhm, snr, line_flux in sorted(detected, key=lambda line: -line[2]):
        for anchor in ANCHORS:
            z = cen / LINES[anchor] - 1.0
            if z < 0:
                continue
            score, partners = snr, []
            for name, rest in LINES.items():
                if name == anchor:
                    continue
                obs = rest * (1 + z)
                if not (wave[0] + 20 < obs < wave[-1] - 20):
                    continue
                # Blended with the anchor at R~460: [NII] next to Halpha, 4960 is resolved from 5008.
                if abs(obs - cen) < 1.5 * RESOLUTION_FWHM_A:
                    continue
                s = _snr_at(wave, flux, error, obs, cov=cov)
                if np.isfinite(s) and s >= partner_snr:
                    score += s
                    partners.append(name)
            if anchor == "[OIII]5008" and "[OIII]4960" not in partners:
                continue  # require the doublet partner, as SAPPHIRES does
            if anchor == "[OII]3728" and not partners:
                continue  # a lone line is never called [OII]
            if anchor == "Hbeta" and "[OIII]5008" not in partners:
                continue
            # Prior: a lone line is Halpha (the dominant Roman population).
            prior = 0.5 if anchor == "Halpha" else 0.0
            cand = {"z": z, "anchor": anchor, "center_A": cen, "fwhm_A": fwhm, "snr": snr, "line_flux": line_flux,
                    "n_lines": 1 + len(partners), "partners": ",".join(partners), "score": score + prior}
            if best is None or cand["score"] > best["score"]:
                best = cand
    return best


def read_1d_spectrum(path, estimator: str = "optimal"):
    """``wave_A, line_flux, error, total_flux, contam, cov`` for one estimator of a RomanXYZ 1-D product.

    ``estimator`` is ``"optimal"`` or ``"boxcar"``; files without optimal
    columns (or with them all blank) fall back to the boxcar.
    """

    from .extract1d import read_1d_spectrum as read_table

    t = read_table(path)
    suffix = "_opt" if estimator == "optimal" and "flux_opt" in t.colnames and np.isfinite(np.asarray(t["flux_opt"], float)).any() else ""
    col = lambda name: np.asarray(t[name + suffix], dtype=float) if name + suffix in t.colnames else np.zeros(len(t))  # noqa: E731
    cov = col("flux_cov")
    err = np.asarray(t["fluxerr" + suffix], dtype=float)
    return (np.asarray(t["wavelength_um"], float) * 1e4, col("line_flux"), err, col("flux"), col("contam"), cov)


def contamination_fraction(wave, total, contam, center, half_window: float = 100.0) -> float:
    """Share of the continuum near ``center`` that the model attributes to neighbours."""

    near = np.abs(wave - center) < half_window
    if not np.any(near):
        return np.nan
    c = float(np.nanmedian(contam[near]))
    t = float(np.nanmedian(np.abs(total[near])))
    return c / max(t, c, 1e-6)


def search_lines_in_file(path, min_snr: float = 5.0, estimator: str = "optimal", edge_A: float = 500.0):
    """Search the continuum-filtered (line_flux) spectrum of one estimator; flux in 1e-17 cgs/A.

    Peaks within ``edge_A`` of either end of the spectrum's usable range are not
    lines: the continuum filter and the falling sensitivity leave residuals there
    (as in :mod:`romanxyz.post.lineid`, whose edge zone is the same 0.05 um).
    """

    wave, flux, error, total, contam, cov = read_1d_spectrum(path, estimator)
    ok = np.isfinite(flux) & np.isfinite(error) & (error > 0)
    med = np.nanmedian(error[ok]) if ok.any() else np.nan
    ok &= error < 10 * med
    wave, flux, error, total, contam, cov = wave[ok], flux[ok], error[ok], total[ok], contam[ok], cov[ok]
    if wave.size < 50:
        return None, []
    # Covariance pairs adjacent bins; keep it only where the kept bins are adjacent.
    adjacent = np.r_[np.diff(wave) < 1.5 * np.nanmedian(np.diff(wave)), False]
    cov = np.where(adjacent, np.nan_to_num(cov), 0.0)
    lines = process_spectrum(wave, flux, error, min_snr=min_snr, cov=cov)
    lo, hi = float(wave.min()) + edge_A, float(wave.max()) - edge_A
    lines = [ln for ln in lines if lo < ln[0] < hi]
    best = identify_redshift(wave, flux, error, lines, cov=cov)
    if best is not None:
        best["contam_frac"] = contamination_fraction(wave, total, contam, best["center_A"])
    return best, lines


def scattered_light_at(spec2d_path, center_A: float, half_rows: int = 3, half_pix: int = 3) -> tuple[bool, float]:
    """``(line_flag, SCATFRAC)``: does the line at ``center_A`` touch bright-star halo / ghost pixels (DQ bit
    :data:`romanxyz.grism.background.SCATTERED_LIGHT`, central +-``half_rows`` rows, +-``half_pix`` px) in any
    exposure, and the spectrum's overall share of such pixels (header ``SCATFRAC``)."""

    from astropy.io import fits

    from .background import SCATTERED_LIGHT

    flag = False
    with fits.open(spec2d_path, memmap=True, lazy_load_hdus=True) as h:   # only the small DQ2D-k, WAVE-k planes and headers are read
        frac = float(h[0].header.get("SCATFRAC", 0.0))
        for k in range(len(h)):
            name = h[k].name
            if not (name.startswith("DQ2D-") and name[5:].isdigit()) or f"WAVE-{name[5:]}" not in h:
                continue
            wave = np.asarray(h[f"WAVE-{name[5:]}"].data["wavelength"], float) * 1e4
            if not (wave.min() <= center_A <= wave.max()):
                continue
            j = int(np.argmin(np.abs(wave - center_A)))
            dq = np.asarray(h[name].data).astype(np.int64)
            mid = dq.shape[0] // 2
            box = dq[mid - half_rows:mid + half_rows + 1, max(j - half_pix, 0):j + half_pix + 1]
            flag |= bool(np.any(box & SCATTERED_LIGHT))
    return flag, frac


def order0_index(source_list_path, trace_cfg: dict, mags: dict, mag_limit: float = 22.0):
    """``(frame_name, xy, ids)``: the order-0 image centres (sensitivity-weighted) of the sources brighter than
    ``mag_limit`` in one grism frame, with the calibrated placement (the order-1 translation, applied rigidly)."""

    from astropy.table import Table

    from .sensitivity import Sensitivity
    from .trace import build_trace_model

    sl = Table.read(source_list_path, format="ascii.ecsv")
    sca = int(sl.meta["sca"])
    tm0 = build_trace_model({**trace_cfg, "order": "0", "wave_range_um": (0.95, 1.95)}).for_frame(source_list_path)
    se0 = Sensitivity({"backend": "optical_model", "order": "0"})
    xy, ids = [], []
    for r in sl:
        if not mags.get(int(r["ID"]), 99.0) <= mag_limit:
            continue
        dxs, dys, w = tm0.trace(sca, float(r["x0"]), float(r["y0"]))
        if dxs.size < 3:
            continue
        s = np.clip(se0(sca, w), 0, None)
        if s.sum() <= 0:
            continue
        s = s / s.sum()
        xy.append((float(r["x0"]) + np.sum(dxs * s), float(r["y0"]) + np.sum(dys * s)))
        ids.append(int(r["ID"]))
    name = Path(source_list_path).name.replace("_sources.ecsv", "_prep.fits")
    return name, np.asarray(xy, float).reshape(-1, 2), np.asarray(ids, int)


def order0_hit(spec2d_path, center_A: float, trees: dict, own_id: int, radius_pix: float = 5.0) -> bool:
    """Does the line at ``center_A`` fall within ``radius_pix`` of another source's order-0 image in any exposure?
    (``trees``: frame name -> (cKDTree of order-0 centres, ids), from :func:`order0_index`.)"""

    from astropy.io import fits

    from .extract2d import frame_header

    with fits.open(spec2d_path, memmap=True, lazy_load_hdus=True) as h:   # only the small DQ2D-k, WAVE-k planes and headers are read
        for i in range(len(h)):
            name = h[i].name
            if not (name.startswith("WAVE-") and name[5:].isdigit()) or frame_header(h, name[5:]) is None:
                continue
            frame = frame_header(h, name[5:]).get("DATAPATH")
            if frame not in trees:
                continue
            w = np.asarray(h[i].data["wavelength"], float) * 1e4
            if not (w.min() <= center_A <= w.max()):
                continue
            j = int(np.argmin(np.abs(w - center_A)))
            tree, ids = trees[frame]
            for k in tree.query_ball_point([float(h[i].data["xs"][j]), float(h[i].data["ys"][j])], radius_pix):
                if ids[k] != own_id:
                    return True
    return False

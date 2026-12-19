"""Emission-line search on 1-D spectra (SAPPHIRES wfss/line_search.py, generalised).

SAPPHIRES searches LW spectra for the [OIII] doublet.  Roman's 1.0-1.93 um
window carries Halpha (0.5 < z < 1.9), [OIII]+Hbeta (1.0 < z < 2.8) and [OII]
(1.7 < z < 4.2), and for bright z < 0.8 galaxies [SIII], HeI 10830 and Pabeta
(anchors only as a pattern of >= 3 lines, :data:`LOWZ_ANCHORS`).  The adopted
redshift is not this one: post/zbest.py combines the post line ID, photo-z and a
magnitude-size prior (``z_best``); the line search finds and ranks the lines.  The peak finder and Gaussian fit are SAPPHIRES's; the
identification scores every (anchor line, redshift) hypothesis by the S/N of
the other lines found at their predicted positions.

Ranking (:func:`rank_candidates`): a contaminated feature often outscores the
real line (against spectroscopic truth, failures are far more contaminated than successes),
so the score is weighted by ``1 - contam_frac`` (``score_eff``), and lines
with ``contam_frac > max_contam_frac`` or on a sharp edge of the
contamination model (``contam_edge``, :func:`contamination_edge`) go after
the others.  The best ``n_keep`` distinct redshifts are kept (``rank`` 1..n);
:func:`best_per_source` picks rank 1 from a ``line_candidates.ecsv``.
"""

from __future__ import annotations

import warnings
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
    # z < 0.8: the near-IR lines of bright nearby galaxies (e.g. a nearby galaxy's HeI 10830 read as Halpha)
    "[SIII]9071": 9071.10,
    "[SIII]9533": 9533.20,
    "HeI10833": 10833.2,
    "Pagamma": 10941.1,
    "[FeII]12570": 12570.24,
    "Pabeta": 12821.6,
    "[FeII]16440": 16439.99,
}
ANCHORS = ("Halpha", "[OIII]5008", "[OII]3728", "Hbeta", "[SIII]9533", "HeI10833", "Pabeta")
#: Low-z anchors are never a lone line: they need ``LOWZ_MIN_PARTNERS`` partners at S/N >= ``LOWZ_PARTNER_SNR`` among
#: the low-z lines (a 2-sigma partner turns up by chance among ~5 predicted positions in ~10-20% of lone lines).
LOWZ_ANCHORS = ("[SIII]9533", "HeI10833", "Pabeta")
LOWZ_LINES = ("[SIII]9071", "[SIII]9533", "HeI10833", "Pagamma", "[FeII]12570", "Pabeta", "[FeII]16440")
LOWZ_MIN_PARTNERS, LOWZ_PARTNER_SNR = 2, 3.0
#: Roman grism resolution R = 460 lambda/um, i.e. a constant ~21.7 A FWHM.
RESOLUTION_FWHM_A = 1e4 / 460.0
#: widest accepted line (FWHM, A).  v1.0p (PI 2026-12-15): 16x the resolution (~350 A, ~6,500 km/s at 1.6 um); the
#: earlier 8x (174 A) dropped broad-line AGN once the line-masked continuum filter kept their full Halpha profile.
MAX_FWHM_FACTOR = 16.0
#: lines whose first fit is broader than this (A) are refitted over a wider window (BROAD_HALF_WIDTH pixels).
BROAD_REFIT_FWHM_A = 8 * RESOLUTION_FWHM_A   # only lines the old cap rejected: accepted lines are unchanged
BROAD_HALF_WIDTH = 36
#: lines wider than the old cap (8x resolution) need this S/N (measured over their fitted width).
MIN_SNR_BROAD = 15.0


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


def process_spectrum(wave, flux, error, min_snr: float = 5.0, cov=None, broad: bool = False):
    """Detected lines as ``(centre_A, fwhm_A, snr, flux)``; flux in spectrum units x A.  ``broad`` (default off: the
    v1.0p science run): also accept lines up to MAX_FWHM_FACTOR x the resolution (refit over a wider window, S/N >= MIN_SNR_BROAD
    over the fitted width) - used only for the broad-line AGN supplement; the pipeline cap is 8x."""

    lines = []
    for peak in find_peaks(wave, flux, error):
        try:
            amp, cen, wid = fit_gaussian(wave, flux, peak)
        except Exception:  # noqa: BLE001 - failed fits are just not lines
            continue
        fwhm = 2.355 * abs(wid)
        if broad and fwhm > BROAD_REFIT_FWHM_A:    # broad: the +-12 px window clips the wings -> refit wider
            try:
                amp, cen, wid = fit_gaussian(wave, flux, peak, half_width=BROAD_HALF_WIDTH)
                fwhm = 2.355 * abs(wid)
            except Exception:  # noqa: BLE001 - keep the first fit
                pass
        line_flux = amp * abs(wid) * np.sqrt(2 * np.pi)
        dlam = np.nanmedian(np.diff(wave))
        flux_err = window_sigma(error, cov, slice(max(peak - 2, 0), peak + 3)) * dlam
        snr = line_flux / flux_err if flux_err > 0 else 0.0
        if broad and fwhm > 8 * RESOLUTION_FWHM_A and np.isfinite(cen) and dlam > 0:   # broad lines: S/N over the fitted width
            j = int(np.clip(np.searchsorted(wave, cen), 0, len(wave) - 1)); hw = max(2, int(round(0.75 * fwhm / dlam)))
            bw = slice(max(j - hw, 0), j + hw + 1)
            berr = window_sigma(error, cov, bw) * dlam
            bflux = float(np.nansum(flux[bw]) * dlam)
            snr = min(snr, bflux / berr) if berr > 0 else 0.0
        need = max(min_snr, MIN_SNR_BROAD) if fwhm > 8 * RESOLUTION_FWHM_A else min_snr
        cap = MAX_FWHM_FACTOR if broad else 8.0
        if snr >= need and 0.5 * RESOLUTION_FWHM_A <= fwhm <= cap * RESOLUTION_FWHM_A and wave[0] < cen < wave[-1]:
            lines.append((float(cen), float(fwhm), float(snr), float(line_flux)))
    return _dedup_broad(lines) if broad else lines


def _dedup_broad(lines):
    """v1.0p: several peaks of one broad line refit to the same broad Gaussian; keep the strongest of any group of
    broad lines (both FWHM > BROAD_REFIT_FWHM_A) within half a FWHM of each other.  Narrow-only lines untouched."""
    broad = BROAD_REFIT_FWHM_A          # refitted (wide-window) lines
    keep = []
    for ln in sorted(lines, key=lambda x: -x[2]):
        if any(ln[1] > broad and k[1] > broad and abs(ln[0] - k[0]) < 0.5 * max(ln[1], k[1]) for k in keep):
            continue
        keep.append(ln)
    return sorted(keep, key=lambda x: x[0])


def _snr_at(wave, flux, error, center, half: int = 2, cov=None):
    i = int(np.argmin(np.abs(wave - center)))
    if i <= half or i >= len(wave) - half - 1 or abs(wave[i] - center) > 30:
        return np.nan
    sl = slice(i - half, i + half + 1)
    sigma = window_sigma(error, cov, sl)
    return float(np.nansum(flux[sl]) / sigma) if sigma > 0 else np.nan


def identify_redshift(wave, flux, error, detected, partner_snr: float = 2.0, cov=None):
    """Best (anchor, z) hypothesis by ``score``.  Returns a dict or ``None``."""

    hyp = redshift_hypotheses(wave, flux, error, detected, partner_snr, cov)
    return hyp[0] if hyp else None


def redshift_hypotheses(wave, flux, error, detected, partner_snr: float = 2.0, cov=None) -> list[dict]:
    """Every allowed (anchor, z) hypothesis of the detected lines, by decreasing ``score`` (stable)."""

    out = []
    for cen, fwhm, snr, line_flux in sorted(detected, key=lambda line: -line[2]):
        for anchor in ANCHORS:
            z = cen / LINES[anchor] - 1.0
            if z < 0:
                continue
            score, partners, n_lowz = snr, [], 0
            for name, rest in LINES.items():
                if name == anchor:
                    continue
                obs = rest * (1 + z)
                if not (wave[0] + 20 < obs < wave[-1] - 20):
                    continue
                # Blended with the anchor at R~460: [NII] next to Halpha, 4960 is resolved from 5008, Pagamma
                # (1% from HeI10833) is not.
                if abs(obs - cen) < 1.5 * RESOLUTION_FWHM_A:
                    continue
                s = _snr_at(wave, flux, error, obs, cov=cov)
                if np.isfinite(s) and s >= partner_snr:
                    score += s
                    partners.append(name)
                    n_lowz += int(name in LOWZ_LINES and s >= LOWZ_PARTNER_SNR)
            if anchor in LOWZ_ANCHORS and n_lowz < LOWZ_MIN_PARTNERS:
                continue  # [SIII] / HeI / Pabeta only as a line pattern, never "the strongest line"
            if anchor == "[OIII]5008" and "[OIII]4960" not in partners:
                continue  # require the doublet partner, as SAPPHIRES does
            if anchor == "[OII]3728" and not partners:
                continue  # a lone line is never called [OII]
            if anchor == "Hbeta" and "[OIII]5008" not in partners:
                continue
            # Prior: a lone line is Halpha (the dominant Roman population); it only breaks ties between one-line
            # hypotheses, so a [SIII] / HeI / Pabeta pattern (>= 2 partners at S/N >= 3) outscores it.
            prior = 0.5 if anchor == "Halpha" else 0.0
            out.append({"z": z, "anchor": anchor, "center_A": cen, "fwhm_A": fwhm, "snr": snr, "line_flux": line_flux,
                        "n_lines": 1 + len(partners), "partners": ",".join(partners), "score": score + prior})
    out.sort(key=lambda c: -c["score"])
    return out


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


def contamination_edge(wave, line_flux, contam, center, edge_ratio: float = 0.5, cover_ratio: float = 3.0) -> bool:
    """Does the line at ``center`` sit on a sharp edge of the contamination model (a neighbour's trace starting or
    ending: a jump between neighbouring bins within +-6 bins larger than ``edge_ratio`` x the line's peak) or under
    contamination more than ``cover_ratio`` x its peak (median within +-3 bins)?  ``line_flux`` is the
    continuum-filtered spectrum, ``contam`` the model, both on ``wave`` (as the quick-look lists in RomanXYZ_cal)."""

    wave, line_flux = np.asarray(wave, float), np.asarray(line_flux, float)
    cm = np.nan_to_num(np.asarray(contam, float))
    if wave.size < 3:
        return False
    j = int(np.argmin(np.abs(wave - center)))
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        peak = np.nanmax(np.abs(line_flux[max(j - 3, 0):j + 4]))
        edge = np.nanmax(np.abs(np.diff(cm[max(j - 6, 0):j + 7]))) if j > 0 else 0.0
        cover = np.nanmedian(np.abs(cm[max(j - 3, 0):j + 4]))
    return bool(np.isfinite(peak) and peak > 0 and (edge > edge_ratio * peak or cover > cover_ratio * peak))


#: Line-search ranking defaults (``grism.line_search_quality``).
RANK_DEFAULTS = {"n_candidates": 3, "contam_penalty": True, "demote_contaminated": True, "max_contam_frac": 0.3,
                 "contam_edge": True}


def rank_candidates(cands: list[dict], cfg: dict | None = None) -> list[dict]:
    """Rank hypotheses (each with ``score``, ``contam_frac``, ``contam_edge``); keep the best ``n_candidates``
    distinct redshifts (|dz| > 0.005 (1 + z)), with ``score_eff`` and ``rank`` (1 = best) added.

    ``score_eff = score x (1 - clip(contam_frac, 0, 1))`` (``contam_penalty``; NaN contam_frac: no penalty);
    with ``demote_contaminated`` a hypothesis with ``contam_frac > max_contam_frac`` or on a contamination edge
    ranks after every other one."""

    c = {**RANK_DEFAULTS, **(cfg or {})}
    for h in cands:
        cf = float(h.get("contam_frac", np.nan))
        pen = 1.0 - float(np.clip(cf, 0.0, 1.0)) if (c["contam_penalty"] and np.isfinite(cf)) else 1.0
        h["score_eff"] = float(h["score"]) * pen
        h["_demoted"] = bool(c["demote_contaminated"] and ((np.isfinite(cf) and cf > float(c["max_contam_frac"]))
                                                           or (c["contam_edge"] and h.get("contam_edge", False))))
    out = []
    for h in sorted(cands, key=lambda h: (h["_demoted"], -h["score_eff"])):
        if all(abs(h["z"] - k["z"]) > 0.005 * (1.0 + k["z"]) for k in out):
            out.append(h)
        if len(out) >= int(c["n_candidates"]):
            break
    for r, h in enumerate(out, 1):
        h["rank"] = r
        h.pop("_demoted", None)
    return out


def aperture_correction(path, lam_um=None):
    """Optimal-to-total flux factor of a 1-D product: ``APCORR_OPT / EE(lam_um, APCORR_R)`` (header comments written
    by extract1d; EE = :func:`romanxyz.grism.extract1d.psf_encircled_energy`), or ``APCORR_OPT`` alone when
    ``lam_um`` is None or the product has no ``APCORR_R`` (older products).  NaN if absent."""

    from .extract1d import psf_encircled_energy

    apc, r = np.nan, np.nan
    try:
        with open(path) as f:
            for line in f:
                if not line.startswith("#"):
                    break
                if "APCORR_OPT =" in line:
                    apc = float(line.split("=", 1)[1].split()[0])
                elif "APCORR_R =" in line:
                    r = float(line.split("=", 1)[1].split()[0])
    except (OSError, ValueError, IndexError):
        return np.nan
    if lam_um is None or not np.isfinite(r):
        return apc
    return apc / psf_encircled_energy(lam_um, r)


def search_candidates(path, min_snr: float = 5.0, estimator: str = "optimal", edge_A: float = 500.0,
                      rank_cfg: dict | None = None):
    """Ranked redshift candidates of one 1-D spectrum (:func:`rank_candidates`) and the detected lines.

    Each candidate has ``contam_frac`` (:func:`contamination_fraction`) and ``contam_edge``
    (:func:`contamination_edge`) at its anchor line.  Peaks within ``edge_A`` of either end of the spectrum's
    usable range are not lines: the continuum filter and the falling sensitivity leave residuals there (as in
    :mod:`romanxyz.post.lineid`, whose edge zone is the same 0.05 um).
    """

    wave_all, flux_all, error, total, contam_all, cov = read_1d_spectrum(path, estimator)
    ok = np.isfinite(flux_all) & np.isfinite(error) & (error > 0)
    med = np.nanmedian(error[ok]) if ok.any() else np.nan
    ok &= error < 10 * med
    wave, flux, error, total, contam, cov = wave_all[ok], flux_all[ok], error[ok], total[ok], contam_all[ok], cov[ok]
    if wave.size < 50:
        return [], []
    # Covariance pairs adjacent bins; keep it only where the kept bins are adjacent.
    adjacent = np.r_[np.diff(wave) < 1.5 * np.nanmedian(np.diff(wave)), False]
    cov = np.where(adjacent, np.nan_to_num(cov), 0.0)
    lines = process_spectrum(wave, flux, error, min_snr=min_snr, cov=cov)
    lo, hi = float(wave.min()) + edge_A, float(wave.max()) - edge_A
    lines = [ln for ln in lines if lo < ln[0] < hi]
    hyp = redshift_hypotheses(wave, flux, error, lines, cov=cov)
    at = {}
    for h in hyp:
        if h["center_A"] not in at:
            at[h["center_A"]] = (contamination_fraction(wave, total, contam, h["center_A"]),
                                 contamination_edge(wave_all, flux_all, contam_all, h["center_A"]))
        h["contam_frac"], h["contam_edge"] = at[h["center_A"]]
    apc = aperture_correction(path) if estimator == "optimal" else np.nan
    if np.isfinite(apc):
        ee_at = {}
        for h in hyp:                # total line flux: the optimal flux is the flux inside the profile's rows
            c = h["center_A"]
            if c not in ee_at:
                ee_at[c] = aperture_correction(path, c / 1e4)
            h["line_flux_tot"] = h["line_flux"] * ee_at[c]
    else:
        for h in hyp:
            h["line_flux_tot"] = np.nan
    return rank_candidates(hyp, rank_cfg), lines


def search_lines_in_file(path, min_snr: float = 5.0, estimator: str = "optimal", edge_A: float = 500.0,
                         rank_cfg: dict | None = None):
    """``(best, lines)``: the rank-1 candidate of :func:`search_candidates` (None without lines); flux in 1e-17 cgs/A."""

    cands, lines = search_candidates(path, min_snr, estimator, edge_A, rank_cfg)
    return (cands[0] if cands else None), lines


def best_per_source(t):
    """One row per ID of a ``line_candidates`` table: the rank-1 candidate (``rank`` column), or for older tables
    (one row per source, or no rank) the highest ``score``; ordered by decreasing ``score`` either way."""

    t = t.copy()
    if not len(t):
        return t
    if "rank" in t.colnames:
        t = t[np.asarray(t["rank"]) == 1]
        t.sort("score", reverse=True)
        return t
    t.sort("score", reverse=True)
    _, first = np.unique(np.asarray(t["ID"]), return_index=True)
    return t[np.sort(first)]


def scattered_light_at(spec2d_path, center_A: float, half_rows: int = 3, half_pix: int = 3) -> tuple[bool, float]:
    """``(line_flag, SCATFRAC)``: does the line at ``center_A`` touch bright-star halo / ghost pixels (DQ bit
    :data:`romanxyz.grism.background.SCATTERED_LIGHT`, central +-``half_rows`` rows, +-``half_pix`` px) in any
    exposure, and the spectrum's overall share of such pixels (header ``SCATFRAC``)."""

    flags, frac = scattered_light_flags(spec2d_path, [center_A], half_rows, half_pix)
    return flags[0], frac


def scattered_light_flags(spec2d_path, centers_A, half_rows: int = 3, half_pix: int = 3) -> tuple[list[bool], float]:
    """:func:`scattered_light_at` for several lines with one pass over the exposures' traces and DQ cores
    (:func:`romanxyz.grism.spec2d.exposure_trace`: v1 WAVE-k / DQ2D-k, v2 the coadd file's EXPTRACE)."""

    from .background import SCATTERED_LIGHT
    from .extract2d import frame_count
    from .spec2d import exposure_trace, open_2d

    centers = [float(c) for c in centers_A]
    flags = [False] * len(centers)
    with open_2d(spec2d_path) as h:
        frac = float(h[0].header.get("SCATFRAC", 0.0))
        for k in range(frame_count(h)):
            t = exposure_trace(h, k, half_rows)
            if t is None:
                break
            wave = np.asarray(t["wavelength"], float) * 1e4
            todo = [i for i, c in enumerate(centers) if not flags[i] and wave.min() <= c <= wave.max()]
            if not todo or t["dq_core"] is None:
                continue
            core = np.asarray(t["dq_core"]).astype(np.int64)
            for i in todo:
                j = int(np.argmin(np.abs(wave - centers[i])))
                flags[i] = bool(np.any(core[max(j - half_pix, 0):j + half_pix + 1] & SCATTERED_LIGHT))
    return flags, frac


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

    return order0_hits(spec2d_path, [center_A], trees, own_id, radius_pix)[0]


def order0_hits(spec2d_path, centers_A, trees: dict, own_id: int, radius_pix: float = 5.0) -> list[bool]:
    """:func:`order0_hit` for several lines with one pass over the exposures' traces and metadata."""

    from .extract2d import frame_count, frame_header
    from .spec2d import exposure_trace, open_2d

    centers = [float(c) for c in centers_A]
    hits = [False] * len(centers)
    with open_2d(spec2d_path) as h:
        for k in range(frame_count(h)):
            t = exposure_trace(h, k)
            if t is None:
                break
            fh = frame_header(h, k)
            frame = fh.get("DATAPATH") if fh is not None else None
            if frame not in trees:
                continue
            w = np.asarray(t["wavelength"], float) * 1e4
            tree, ids = trees[frame]
            for i, c in enumerate(centers):
                if hits[i] or not (w.min() <= c <= w.max()):
                    continue
                j = int(np.argmin(np.abs(w - c)))
                hits[i] = any(ids[m] != own_id for m in tree.query_ball_point([float(t["xs"][j]), float(t["ys"][j])],
                                                                                radius_pix))
            if all(hits):
                break
    return hits


#: Line-trace alignment defaults (``grism.line_search_quality.ontrace``; :func:`line_ontrace`).
#: Chosen by cross-validation against spectroscopic truth (higher purity of the robust emitters for few correct ones lost).
ONTRACE_DEFAULTS = {"enabled": True, "max_dy_pix": 1.2, "dy_size_frac": 0.5, "width_ratio": (0.3, 3.0), "min_snr": 3.0,
                    "band": "F146", "cont_max_dy_pix": 2.0, "cont_nsig": 3.0, "max_edge_frac": 0.3}


def _gauss_profile(y, prof, err, mu0: float, sig0: float, half_rows: float | None = None):
    """``(mu, sigma, mu_err)`` of a Gaussian fit to a cross-dispersion profile (NaNs when it fails); only rows
    within ``half_rows`` of ``mu0`` when given (a neighbour's trace further out does not pull the fit)."""

    from scipy import optimize

    ok = np.isfinite(prof) & np.isfinite(err) & (err > 0)
    if half_rows is not None:
        ok &= np.abs(y - mu0) <= half_rows
    if ok.sum() < 5:
        return np.nan, np.nan, np.nan
    y, prof, err = y[ok], prof[ok], err[ok]
    near = np.abs(y - mu0) <= 3
    a0 = float(np.max(prof[near])) if near.any() and np.max(prof[near]) > 0 else float(max(np.max(prof), 1e-30))
    lo, hi = float(np.min(y)) + 0.5, float(np.max(y)) - 0.5
    try:
        p, cov = optimize.curve_fit(gaussian, y, prof, p0=[a0, float(np.clip(mu0, lo, hi)), float(np.clip(sig0, 0.5, 5.0))],
                                    sigma=err, absolute_sigma=True, bounds=([0.0, lo, 0.3], [np.inf, hi, hi - lo]),
                                    maxfev=2000)
    except Exception:  # noqa: BLE001 - no fit: no measurement
        return np.nan, np.nan, np.nan
    e = float(np.sqrt(cov[1, 1])) if np.isfinite(cov[1, 1]) else np.nan
    return float(p[1]), float(abs(p[2])), e


def _align_image(h, band: str = "F146"):
    """Exposure-mean direct image laid on the 2-D geometry (``ALIGN_<band>``, any ALIGN_* band if missing; rows
    across the dispersion, columns along increasing wavelength); None without one."""

    from .spec2d import front_names

    hdu = None
    present = set(front_names(h))                 # (a missing name would make a lazy open read every header)
    for name in (f"ALIGN_{band}", "ALIGN_F146", "ALIGN_F158", "ALIGN_F106", "ALIGN_F184"):
        if name not in present:
            continue
        cand = h[name]
        d = None if cand.data is None else np.asarray(cand.data, float)
        # skip a band whose mosaic does not cover the source (an all-zero / non-finite cut-out)
        if d is not None and d.ndim == 3 and d.shape[0] and np.nanmax(np.abs(np.nan_to_num(d))) > 0:
            hdu = cand
            break
    if hdu is None:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.asarray(hdu.data, float), axis=0)


def _profile_fit(img, axis: int, half: int = 5):
    """Gaussian ``(centre, sigma)`` of the image summed over ``+-half`` pixels of the other axis about its centre:
    ``axis`` 0 the profile across the rows (cross-dispersion), 1 along the columns (dispersion)."""

    c = img.shape[1 - axis] // 2
    band = img[:, max(c - half, 0):c + half + 1] if axis == 0 else img[max(c - half, 0):c + half + 1, :]
    prof = np.nansum(band, axis=1 - axis)
    y = np.arange(img.shape[axis], dtype=float) - img.shape[axis] // 2
    err = np.full(y.shape, max(float(np.nanmax(np.abs(prof))) * 0.02, 1e-30))       # high S/N: equal weights
    mu, sig, _ = _gauss_profile(y, prof, err, 0.0, 1.0)
    return mu, sig


def source_profile(h, band: str = "F146", half_cols: int = 5):
    """``(centre, sigma)`` in pixels from the strip centre of the source's cross-dispersion profile in the direct
    image laid on the 2-D geometry (``ALIGN_<band>``, exposure mean, ``+-half_cols`` columns along the dispersion);
    any ALIGN_* band if ``band`` is missing; NaNs without one."""

    img = _align_image(h, band)
    return (np.nan, np.nan) if img is None else _profile_fit(img, 0, half_cols)


def source_width(h, band: str = "F146", half_rows: int = 5) -> float:
    """Gaussian sigma (detector pixels) of the source's direct-image profile along the dispersion (``ALIGN_<band>``
    exposure mean summed over ``+-half_rows`` rows about the trace): what its morphology adds to every line's width
    in the 1-D spectrum (:func:`romanxyz.post.lines.morph_fwhm_A`).  NaN without an ALIGN image or a fit."""

    img = _align_image(h, band)
    return np.nan if img is None else float(_profile_fit(img, 1, half_rows)[1])


def line_trace_alignment(h, center_A: float, fwhm_A: float, src=None, band: str = "F146", half_rows: float = 7.0) -> dict:
    """Is a line on its source's trace?  On the continuum-filtered coadd (``LINE2D``, rows across the trace with
    the trace at the centre row), sum the columns within +-1 FWHM of the line (at least +-1 bin), take off the
    local continuum residual (the same rows 8-20 bins either side) and fit a Gaussian across the rows within
    ``half_rows`` of the source centre:

    * ``line_dy_pix``: the line's centre minus the source's centre (direct image, :func:`source_profile`; the
      strip centre without one), with ``line_dy_err``;
    * ``line_width_ratio``: the line's Gaussian sigma over the source's (a neighbour's line or a contamination
      residual is offset or wider; a hot pixel or cosmic ray narrower);
    * ``line_snr2d``: S/N of the profile in the 5 rows about the source centre.

    ``src``: a precomputed ``(centre, sigma)``.  NaNs where nothing can be measured."""

    out = {"line_dy_pix": np.nan, "line_dy_err": np.nan, "line_width_ratio": np.nan, "line_snr2d": np.nan,
           "line_sigma_pix": np.nan, "src_sigma_pix": np.nan, "cont_dy_pix": np.nan, "line_cont_dy_pix": np.nan,
           "line_cont_dy_err": np.nan, "line_edge_frac": np.nan}
    L = np.asarray(h["LINE2D"].data, float)
    W = np.asarray(h["WHT2D"].data, float)
    hdr = h["LINE2D"].header
    dA = float(hdr["d_wave"]) * 1e4
    wave = (float(hdr["wave_1"]) + np.arange(L.shape[1]) * float(hdr["d_wave"])) * 1e4
    j = int(np.argmin(np.abs(wave - center_A)))
    if abs(wave[j] - center_A) > 2 * dA:
        return out
    n = max(1, int(round(float(fwhm_A) / dA))) if np.isfinite(fwhm_A) else 2
    cols = np.arange(max(j - n, 0), min(j + n + 1, L.shape[1]))
    side = np.r_[max(j - 20, 0):max(j - 8, 0), j + 9:min(j + 21, L.shape[1])]
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        var = np.where(W > 0, 1.0 / W, np.nan)
        cont = np.nanmedian(L[:, side], axis=1) if side.size else np.zeros(L.shape[0])
        prof = np.nansum(L[:, cols], axis=1) - np.nan_to_num(cont) * cols.size
        good = np.isfinite(var[:, cols]).sum(axis=1) == cols.size
        err = np.where(good, np.sqrt(np.nansum(var[:, cols], axis=1)), np.nan)
    y = np.arange(L.shape[0], dtype=float) - L.shape[0] // 2
    mu_s, sig_s = src if src is not None else source_profile(h, band)
    ref = mu_s if np.isfinite(mu_s) and abs(mu_s) < 3 else 0.0
    box = np.abs(y - ref) <= 2.5
    e_box = np.sqrt(np.nansum(err[box] ** 2))
    out["line_snr2d"] = float(np.nansum(prof[box]) / e_box) if e_box > 0 else np.nan
    mu, sig, mu_err = _gauss_profile(y, prof, err, ref, sig_s if np.isfinite(sig_s) else 1.2, half_rows)
    out.update(line_dy_pix=mu - ref if np.isfinite(mu) else np.nan, line_dy_err=mu_err, line_sigma_pix=sig,
               src_sigma_pix=sig_s, line_width_ratio=sig / sig_s if np.isfinite(sig) and np.isfinite(sig_s) and sig_s > 0 else np.nan)
    # item 9: the line against the source's own grism continuum (a neighbour's line inside the aperture, or a blend,
    # sits off it even when the catalogue centroid is wrong); and the share of the line light on the outer rows
    pos = np.clip(np.nan_to_num(prof), 0, None)
    edge = np.abs(y) >= L.shape[0] // 2 - 2
    if pos.sum() > 0:
        out["line_edge_frac"] = float(pos[edge].sum() / pos.sum())
    mu_c, mu_c_err = continuum_centroid(h, j, n, ref, sig_s if np.isfinite(sig_s) else 1.2, half_rows)
    if np.isfinite(mu_c):
        out["cont_dy_pix"] = mu_c - ref
        if np.isfinite(mu):
            out["line_cont_dy_pix"] = mu - mu_c
            out["line_cont_dy_err"] = float(np.hypot(np.nan_to_num(mu_err, nan=np.inf), np.nan_to_num(mu_c_err, nan=np.inf)))
    return out


def continuum_centroid(h, j: int, n: int, mu0: float = 0.0, sig0: float = 1.2, half_rows: float = 7.0, side=(4, 40)):
    """``(centre, error)`` across the rows of the source's decontaminated continuum (``DECONTAM2D``, else ``SPEC2D -
    CONTAM2D``) summed over the columns ``n + side[0] .. n + side[1]`` either side of column ``j`` (the line and its
    wings left out); NaNs when the continuum is too faint to fit."""

    from .spec2d import front_names

    names = set(front_names(h))
    if "DECONTAM2D" not in names and "SPEC2D" not in names:
        return np.nan, np.nan
    if "DECONTAM2D" in names:
        D = np.asarray(h["DECONTAM2D"].data, float)
    else:
        D = np.asarray(h["SPEC2D"].data, float) - np.nan_to_num(np.asarray(h["CONTAM2D"].data, float) if "CONTAM2D" in names else 0.0)
    W = np.asarray(h["WHT2D"].data, float)
    cols = np.r_[max(j - n - side[1], 0):max(j - n - side[0], 0), min(j + n + side[0] + 1, D.shape[1]):min(j + n + side[1] + 1, D.shape[1])]
    if cols.size < 10:
        return np.nan, np.nan
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        var = np.where(W[:, cols] > 0, 1.0 / W[:, cols], np.nan)
        ok = np.isfinite(D[:, cols]) & np.isfinite(var)
        frac = ok.mean(axis=1)
        prof = np.where(frac > 0.5, np.nansum(np.where(ok, D[:, cols], 0.0), axis=1) / np.maximum(frac, 1e-9), np.nan)
        err = np.where(frac > 0.5, np.sqrt(np.nansum(np.where(ok, var, 0.0), axis=1)) / np.maximum(frac, 1e-9), np.nan)
    y = np.arange(D.shape[0], dtype=float) - D.shape[0] // 2
    box = np.abs(y - mu0) <= 2.5
    e = np.sqrt(np.nansum(err[box] ** 2))
    if not (e > 0) or np.nansum(prof[box]) / e < 5.0:          # continuum S/N in the central rows
        return np.nan, np.nan
    mu, _, mu_err = _gauss_profile(y, prof, err, mu0, sig0, half_rows)
    return mu, mu_err


def line_cont_offset(dy, err, edge_frac, cfg: dict | None = None):
    """``line_cont_offset``: the line centroid is more than max(cont_max_dy_pix, cont_nsig x err) from the source's
    grism continuum, or more than ``max_edge_frac`` of its light is on the outer rows (a neighbour's line or a blend:
    a caution flag).  NaN dy (no continuum to compare) is not flagged."""

    c = {**ONTRACE_DEFAULTS, **(cfg or {})}
    dy, err, ef = (np.asarray(v, float) for v in (dy, err, edge_frac))
    with np.errstate(invalid="ignore"):
        lim = np.maximum(float(c["cont_max_dy_pix"]), float(c["cont_nsig"]) * np.nan_to_num(err, nan=0.0))
        flag = (np.isfinite(dy) & (np.abs(dy) > lim)) | (np.nan_to_num(ef, nan=0.0) > float(c["max_edge_frac"]))
    return flag if flag.ndim else bool(flag)


def line_ontrace(dy, ratio, snr2d, cfg: dict | None = None, src_sigma=None):
    """``line_ontrace`` from :func:`line_trace_alignment` columns (arrays or scalars):
    ``|dy| <= max(max_dy_pix, dy_size_frac x src_sigma)`` (an extended galaxy's line regions may sit off its centre),
    ``width_ratio[0] <= ratio <= width_ratio[1]`` (not tested where the source width is unknown) and
    ``snr2d >= min_snr`` (the line is in the 2-D spectrum at all).  A failed fit (NaN dy) is off the trace."""

    c = {**ONTRACE_DEFAULTS, **(cfg or {})}
    dy, ratio, snr2d = (np.asarray(v, float) for v in (dy, ratio, snr2d))
    size = np.nan_to_num(np.asarray(src_sigma if src_sigma is not None else np.nan, float), nan=0.0)
    lim = np.maximum(float(c["max_dy_pix"]), float(c["dy_size_frac"]) * size)
    lo, hi = c["width_ratio"]
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(dy) & (np.abs(dy) <= lim) & (np.nan_to_num(snr2d, nan=-1.0) >= float(c["min_snr"]))
        ok &= ~np.isfinite(ratio) | ((ratio >= float(lo)) & (ratio <= float(hi)))
    return ok if ok.ndim else bool(ok)


def line_trace_flags(spec2d_path, cands, band: str = "F146", check_cfg: dict | None = None) -> list[dict]:
    """:func:`line_trace_alignment` for each candidate (dicts / rows with ``center_A``, ``fwhm_A``) with one open
    of the 2-D product (coadd planes and ``ALIGN_<band>`` only: the front of a META_FIRST file), with the extraction's
    per-line checks (``LINECHK``) matched to each candidate; a candidate at S/N >= ``fallback_min_snr`` without a
    LINECHK row is checked on the exposures' planes (sidecar) when the product has a LINECHK at all."""

    from astropy.io import fits

    check_cfg = check_cfg or {}

    from .linevet import LINECHK_COLUMNS, match_linechk, read_linechk
    from .spec2d import open_2d

    with open_2d(spec2d_path) as h:
        src = source_profile(h, band)
        out = [line_trace_alignment(h, float(c["center_A"]), float(c["fwhm_A"]), src=src, band=band) for c in cands]
        chk = read_linechk(h)
        has_chk = "LINECHK" in front_names_of(h)
    todo = []
    for i, (o, c) in enumerate(zip(out, cands)):   # item 8: the extraction's per-line checks (LINECHK), matched by wavelength
        r = match_linechk(chk, float(c["center_A"]), float(c["fwhm_A"]))
        o.update({k: (r[k] if r is not None else CHECK_FILL[k]) for k in LINECHK_COLUMNS})
        if r is None and has_chk and float(c.get("snr", 0.0)) >= float(check_cfg.get("fallback_min_snr", 5.0)):
            todo.append(i)
    if todo:
        # a candidate the stack did not hold (the stack clips features of a few exposures: zeroth orders, residuals --
        # exactly the lines to check): measure it on the exposures' planes now
        from .linevet import line_checks, product_exposures
        from .spec2d import open_2d

        try:
            with open_2d(spec2d_path) as h2:
                exps = product_exposures(h2)
            res = line_checks(exps, [{"center_A": float(cands[i]["center_A"]), "fwhm_A": float(cands[i]["fwhm_A"])} for i in todo],
                              check_cfg)
            for i, r in zip(todo, res):
                out[i].update({k: r[k] for k in LINECHK_COLUMNS})
        except Exception:  # noqa: BLE001 - no exposure planes (pruned): no check
            pass
    return out


def front_names_of(h):
    from .spec2d import front_names

    return front_names(h)


#: Columns :func:`add_trace_alignment` adds to a line-candidates table.
TRACE_COLUMNS = ("line_dy_pix", "line_dy_err", "line_width_ratio", "line_snr2d", "src_sigma_pix", "cont_dy_pix",
                 "line_cont_dy_pix", "line_cont_dy_err", "line_edge_frac")
#: Values of the LINECHK columns for a line without a check (no LINECHK row: older product, or not a stack line).
CHECK_FILL = {"sca_n": -1, "sca_best": -1, "sca_snr_best": np.nan, "sca_snr_rest": np.nan, "sca_ratio_rest": np.nan,
              "sca_chi2nu": np.nan, "sca_check": "", "single_sca": False, "blob_n": -1, "blob_tested": -1, "contam_blob": False}


def _trace_task(task):
    path, rows, band, check_cfg = task
    try:
        return line_trace_flags(path, rows, band, check_cfg)
    except Exception:  # noqa: BLE001 - unreadable product: nothing measured (off the trace)
        return [{**{c: np.nan for c in TRACE_COLUMNS}, **CHECK_FILL} for _ in rows]


def add_trace_alignment(cand_t, extract2d_dir, cfg: dict | None = None, n_workers: int = 1, check_cfg: dict | None = None):
    """Add :data:`TRACE_COLUMNS` and ``line_ontrace`` (:func:`line_ontrace`) to a ``line_candidates`` table in place,
    one open per 2-D product (``extract2d_dir``) for all of a source's candidates."""

    from ..parallel import map_workers

    c = {**ONTRACE_DEFAULTS, **(cfg or {})}
    by = {}
    for i, r in enumerate(cand_t):
        by.setdefault(str(r["file"]), []).append(i)
    tasks = [(str(Path(extract2d_dir) / f.replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")),
              [{"center_A": float(cand_t["center_A"][i]), "fwhm_A": float(cand_t["fwhm_A"][i]), "snr": float(cand_t["snr"][i]) if "snr" in cand_t.colnames else 0.0}
               for i in idx], str(c["band"]), dict(check_cfg or {}))
             for f, idx in by.items()]
    from .linevet import LINECHK_COLUMNS

    vals = {k: np.full(len(cand_t), np.nan) for k in TRACE_COLUMNS}
    vals.update({k: np.full(len(cand_t), CHECK_FILL[k], dtype=object) for k in LINECHK_COLUMNS})
    for idx, res in zip(by.values(), map_workers(_trace_task, tasks, n_workers)):
        for i, d in zip(idx, res):
            for k in vals:
                vals[k][i] = d.get(k, CHECK_FILL.get(k, np.nan))
    for k in TRACE_COLUMNS:
        cand_t[k] = vals[k]
    cand_t["line_ontrace"] = line_ontrace(vals["line_dy_pix"], vals["line_width_ratio"], vals["line_snr2d"], c, vals["src_sigma_pix"])
    # item 9: line vs the source's grism continuum (caution flag)
    cand_t["line_cont_offset"] = line_cont_offset(vals["line_cont_dy_pix"], vals["line_cont_dy_err"], vals["line_edge_frac"], c)
    # item 8: single-detector residual / compact contamination blob (caution flags, from the 2-D product's LINECHK)
    for k in LINECHK_COLUMNS:
        cand_t[k] = np.asarray(vals[k], dtype=type(CHECK_FILL[k]) if not isinstance(CHECK_FILL[k], str) else str)
    return cand_t


def refresh_line_checks(cand_t, extract2d_dir, ids, check_cfg: dict | None = None, n_workers: int = 1) -> int:
    """Re-run the per-exposure fallback of :func:`line_trace_flags` (item 8 line checks) for the candidates of the
    sources ``ids`` without a measured check (``sca_n`` -1: no LINECHK row, or 0: the fallback found no per-exposure
    planes, ``sca_check`` n/a) at S/N >= ``fallback_min_snr``, in place.

    With ``extraction.frame_planes: candidates`` the line search runs before the candidates have their per-exposure
    planes, so the fallback finds none; the frame-planes step re-extracts them and calls this.  Returns the number of
    candidate rows updated."""

    from ..parallel import map_workers
    from .linevet import LINECHK_COLUMNS

    if "sca_n" not in cand_t.colnames or not len(cand_t):
        return 0
    check_cfg = dict(check_cfg or {})
    smin = float(check_cfg.get("fallback_min_snr", 5.0))
    ids = {int(i) for i in ids}
    by = {}
    for i, r in enumerate(cand_t):
        # no LINECHK row (-1), or the line search's fallback found no per-exposure planes (0 SCAs measured: n/a)
        if int(r["ID"]) in ids and int(r["sca_n"]) <= 0 and int(r["blob_n"]) <= 0 and float(r["snr"]) >= smin:
            by.setdefault(str(r["file"]), []).append(i)
    if not by:
        return 0
    tasks = [(str(Path(extract2d_dir) / f.replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")),
              [{"center_A": float(cand_t["center_A"][i]), "fwhm_A": float(cand_t["fwhm_A"][i]), "snr": float(cand_t["snr"][i])}
               for i in idx], "F146", check_cfg) for f, idx in by.items()]
    n = 0
    for idx, res in zip(by.values(), map_workers(_trace_task, tasks, n_workers)):
        for i, d in zip(idx, res):
            if int(d.get("sca_n", -1)) <= 0 and int(d.get("blob_n", -1)) <= 0:
                continue                    # still nothing measured
            for k in LINECHK_COLUMNS:
                cand_t[k][i] = d.get(k, CHECK_FILL[k])
            n += 1
    return n


def ontrace_mask(t, require: bool = True):
    """``line_ontrace`` of a table (all True when ``require`` is off); a table without the column is an error
    (rerun the line search with ``line_search_quality.ontrace``)."""

    if not require:
        return np.ones(len(t), bool)
    if "line_ontrace" not in t.colnames:
        raise KeyError("no line_ontrace column: rerun the line search with line_search_quality.ontrace (or pass --no-ontrace)")
    return np.asarray(t["line_ontrace"], bool)

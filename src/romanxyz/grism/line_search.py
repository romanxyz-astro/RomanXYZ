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
                    "band": "F146"}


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
           "line_sigma_pix": np.nan, "src_sigma_pix": np.nan}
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
    return out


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


def line_trace_flags(spec2d_path, cands, band: str = "F146") -> list[dict]:
    """:func:`line_trace_alignment` for each candidate (dicts / rows with ``center_A``, ``fwhm_A``) with one open
    of the 2-D product (coadd planes and ``ALIGN_<band>`` only: the front of a META_FIRST file)."""

    from astropy.io import fits

    with fits.open(spec2d_path, memmap=True, lazy_load_hdus=True) as h:
        src = source_profile(h, band)
        return [line_trace_alignment(h, float(c["center_A"]), float(c["fwhm_A"]), src=src, band=band) for c in cands]


#: Columns :func:`add_trace_alignment` adds to a line-candidates table.
TRACE_COLUMNS = ("line_dy_pix", "line_dy_err", "line_width_ratio", "line_snr2d", "src_sigma_pix")


def _trace_task(task):
    path, rows, band = task
    try:
        return line_trace_flags(path, rows, band)
    except Exception:  # noqa: BLE001 - unreadable product: nothing measured (off the trace)
        return [{c: np.nan for c in TRACE_COLUMNS} for _ in rows]


def add_trace_alignment(cand_t, extract2d_dir, cfg: dict | None = None, n_workers: int = 1):
    """Add :data:`TRACE_COLUMNS` and ``line_ontrace`` (:func:`line_ontrace`) to a ``line_candidates`` table in place,
    one open per 2-D product (``extract2d_dir``) for all of a source's candidates."""

    from ..parallel import map_workers

    c = {**ONTRACE_DEFAULTS, **(cfg or {})}
    by = {}
    for i, r in enumerate(cand_t):
        by.setdefault(str(r["file"]), []).append(i)
    tasks = [(str(Path(extract2d_dir) / f.replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")),
              [{"center_A": float(cand_t["center_A"][i]), "fwhm_A": float(cand_t["fwhm_A"][i])} for i in idx], str(c["band"]))
             for f, idx in by.items()]
    vals = {k: np.full(len(cand_t), np.nan) for k in TRACE_COLUMNS}
    for idx, res in zip(by.values(), map_workers(_trace_task, tasks, n_workers)):
        for i, d in zip(idx, res):
            for k in TRACE_COLUMNS:
                vals[k][i] = d[k]
    for k in TRACE_COLUMNS:
        cand_t[k] = vals[k]
    cand_t["line_ontrace"] = line_ontrace(vals["line_dy_pix"], vals["line_width_ratio"], vals["line_snr2d"], c, vals["src_sigma_pix"])
    return cand_t


def ontrace_mask(t, require: bool = True):
    """``line_ontrace`` of a table (all True when ``require`` is off); a table without the column is an error
    (rerun the line search with ``line_search_quality.ontrace``)."""

    if not require:
        return np.ones(len(t), bool)
    if "line_ontrace" not in t.colnames:
        raise KeyError("no line_ontrace column: rerun the line search with line_search_quality.ontrace (or pass --no-ontrace)")
    return np.asarray(t["line_ontrace"], bool)

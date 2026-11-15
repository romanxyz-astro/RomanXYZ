"""Confident emission-line sources and their line catalog.

:func:`confident_emitters` keeps line-search candidates whose anchor line is >= ``min_snr`` sigma in the 1-D
spectrum, sits on the trace in the 2-D coadd (cross-dispersion centroid of the continuum-filtered line within
``max_offset_pix`` of the cutout centre, 2-D S/N >= ``min_snr``), and is seen in every exposure that covers it
(S/N >= ``exp_snr`` each, fluxes consistent within 3 sigma: a cosmic ray or hot pixel is in one exposure only),
shaped like a line (:func:`line_shape`), no broader than ``max_fwhm_A`` and with an observed equivalent width >= ``min_ew_A`` (residuals of bright
continua -- filter cut-on, stellar bands -- are broad or weak against their continuum); point-like sources
(``flux_radius`` < ``point_r50_pix``, brighter than ``point_mag``: mostly stars) need a finite EW >= ``point_min_ew_A``,
and every source brighter than ``finite_ew_mag`` a finite EW (a continuum under the line); the line must lie in
``lam_range_A`` (stars' continuum residuals pile up at the sensitivity cut-on and cut-off), be at least
``min_fwhm_A`` wide (narrower than the line-spread function: a hot pixel or cosmic ray), where the 1-D error is
within ``max_error_ratio`` of its median (band edges, masked rows), on a clean neighbourhood (:func:`side_chi2`
<= ``max_side_chi2``), not shaped like the run's zeroth-order images (:func:`order0_dchi2`), photometrically
possible (line flux <= ``max_band_ratio`` of the source's ``band`` flux) and, from S/N ``asym_snr``, not
blue-lopsided (asymmetry >= ``min_asymmetry``; :func:`asymmetry_and_band_ratio`).
Lines on bright-star halos / ghosts are kept and labelled (``scattered_light``).

:func:`line_catalog` measures every common line at each source's redshift (S/N and flux in a 5-bin window of the
continuum-filtered optimal 1-D spectrum), one row per source and line.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from ..grism.extract2d import frame_count, frame_hdu
from ..grism.line_search import _snr_at, best_per_source, read_1d_spectrum
from ..post.lines import REST_LINES

#: lines measured for the line catalog (REST_LINES names; [OII] as the blend)
CATALOG_LINES = ["Lya", "OII3727", "NeIII3869", "Hd", "Hg", "Hb", "OIII4959", "OIII5007", "HeI5876", "OI6300", "Ha",
                 "SII6716", "SII6731", "SIII9069", "SIII9531", "Pad", "HeI10830", "Pag", "Pab", "FeII12570", "FeII16440",
                 "Bre", "Paa", "Brd"]


def spec2d_of(group: Path, file_1d: str) -> Path:
    return Path(group) / "grism/extract2d" / str(file_1d).replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")


def exposure_line_flux(h, center_A: float) -> list[tuple[float, float]]:
    """Line flux and error in a 5 x 5 px box of each exposure's contamination-subtracted, continuum-filtered
    2-D cutout at ``center_A`` (exposures that cover it).  ``h``: the 2-D product, best opened with
    ``memmap=True, lazy_load_hdus=True``."""

    out = []
    for k in range(frame_count(h)):          # exposures by index (no scan of every header); WAVE-k first, small
        wave_hdu = frame_hdu(h, "WAVE", k)
        if wave_hdu is None:
            break
        wave = np.asarray(wave_hdu.data["wavelength"], float) * 1e4
        if not (wave.min() + 30 < center_A < wave.max() - 30):
            continue
        line_hdu, wht_hdu = frame_hdu(h, "LINE2D", k), frame_hdu(h, "WHT2D", k)
        if line_hdu is None or wht_hdu is None:
            continue
        j = int(np.argmin(np.abs(wave - center_A)))
        line = np.asarray(line_hdu.data, float)
        w = np.asarray(wht_hdu.data, float)
        mid = line.shape[0] // 2
        sl = (slice(mid - 2, mid + 3), slice(max(j - 2, 0), j + 3))
        var = np.where(w[sl] > 0, 1.0 / w[sl], np.nan)
        out.append((float(np.nansum(line[sl])), float(np.sqrt(np.nansum(var)))))
    return out


def line_on_trace(h, center_A: float, half_rows: int = 6) -> tuple[float, float]:
    """``(offset_pix, snr)`` of the line in the coadd LINE2D: flux-weighted cross-dispersion centroid of the
    5-bin column sum (rows within +-``half_rows``) relative to the centre, and the 5 x 5 px S/N."""

    line = np.asarray(h["LINE2D"].data, float)
    w = np.asarray(h["WHT2D"].data, float)
    wave = (h["LINE2D"].header["wave_1"] + np.arange(line.shape[1]) * h["LINE2D"].header["d_wave"]) * 1e4
    j = int(np.argmin(np.abs(wave - center_A)))
    mid = line.shape[0] // 2
    cols = slice(max(j - 2, 0), j + 3)
    prof = np.nansum(np.nan_to_num(line[mid - half_rows:mid + half_rows + 1, cols]), axis=1)
    rows = np.arange(-half_rows, half_rows + 1)
    pos = np.clip(prof, 0, None)
    off = float(np.sum(rows * pos) / pos.sum()) if pos.sum() > 0 else np.nan
    box = line[mid - 2:mid + 3, cols]
    var = np.where(w[mid - 2:mid + 3, cols] > 0, 1.0 / w[mid - 2:mid + 3, cols], np.nan)
    return off, float(np.nansum(box) / np.sqrt(np.nansum(var))) if np.isfinite(var).any() else np.nan


def line_shape(h, center_A: float, half_rows: int = 4, max_tilt_A: float = 60.0, max_outer: float = 0.5, r50_pix=None,
               fwhm_A: float = 60.0) -> bool:
    """A line in a 2-D spectrum is a feature at one wavelength across the source's rows: reject ones tilted by
    more than ``max_tilt_A`` between rows -/+``half_rows`` (a ghost arc or a neighbour's trace crossing at an
    angle; no galaxy rotates that fast) and, for compact sources (``r50_pix`` < 4), ones as bright in the outer
    rows (|row| 7-10) as in the central five (``max_outer``)."""

    line = np.asarray(h["LINE2D"].data, float)
    wave = (h["LINE2D"].header["wave_1"] + np.arange(line.shape[1]) * h["LINE2D"].header["d_wave"]) * 1e4
    j = int(np.argmin(np.abs(wave - center_A)))
    mid = line.shape[0] // 2
    half = max(6, int(np.ceil(1.5 * fwhm_A / (h["LINE2D"].header["d_wave"] * 1e4))))   # the whole feature
    cols = slice(max(j - half, 0), j + half + 1)
    ww = wave[cols]
    cen = []
    for r in (-half_rows, -half_rows + 1, half_rows - 1, half_rows):
        y = np.clip(np.nan_to_num(line[mid + r, cols]), 0, None)
        cen.append(np.sum(ww * y) / y.sum() if y.sum() > 0 else np.nan)
    tilt = abs(np.nanmean(cen[2:]) - np.nanmean(cen[:2])) if np.isfinite(cen).sum() >= 3 else 0.0
    if np.isfinite(tilt) and tilt > max(max_tilt_A, 0.5 * fwhm_A):          # a line broadened by the morphology tilts with it
        return False
    if r50_pix is not None and np.isfinite(r50_pix) and r50_pix < 4:
        c5 = slice(max(j - 2, 0), j + 3)
        inner = np.nansum(np.clip(line[mid - 2:mid + 3, c5], 0, None)) / 5
        outer = np.nansum(np.clip(np.r_[line[mid - 10:mid - 6, c5], line[mid + 7:mid + 11, c5]], 0, None)) / 8
        if inner > 0 and outer / inner > max_outer:
            return False
    return True


def side_chi2(h, center_A: float, half_rows: int = 4, gap: int = 8, width: int = 32) -> float:
    """Reduced chi2 (from WHT2D) of the continuum-filtered coadd beside the line (rows +-``half_rows``, ``gap`` to
    ``gap + width`` bins either side): ~1 on clean sky; large where crossing traces, ghost arcs or bands make the
    neighbourhood structured, and a line there cannot be told from the structure."""

    L = np.asarray(h["LINE2D"].data, float)
    Wt = np.asarray(h["WHT2D"].data, float)
    wl = (h["LINE2D"].header["wave_1"] + np.arange(L.shape[1]) * h["LINE2D"].header["d_wave"]) * 1e4
    j = int(np.argmin(np.abs(wl - center_A)))
    m = L.shape[0] // 2
    cols = np.r_[max(j - gap - width, 0):max(j - gap, 0), j + gap + 1:j + gap + width + 1]
    cols = cols[cols < L.shape[1]]
    x, w = L[m - half_rows:m + half_rows + 1][:, cols], Wt[m - half_rows:m + half_rows + 1][:, cols]
    ok = np.isfinite(x) & (w > 0)
    return float(np.sum(x[ok] ** 2 * w[ok]) / ok.sum()) if ok.any() else np.nan


def asymmetry_and_band_ratio(group: Path, r, band=("F146",)) -> tuple[float, float]:
    """``(asymmetry, line/band)`` of the candidate's line in the continuum-filtered optimal 1-D spectrum, within
    1.5 FWHM of its peak.  ``asymmetry`` = (red - blue) / (red + blue) flux beside the peak: a line at G150
    resolution is near 0; a zeroth-order image is blue-heavy (its fainter companion side).  ``line/band`` = line
    flux over the source's flux in the direct-image band (f_lambda at the pivot x the band width, from ``mag_ab``):
    a line cannot carry more than the band's flux, so above ~1 it is not this source's."""

    from ..post.lines import ROMAN_BANDS

    try:
        w, f, *_ = read_1d_spectrum(Path(group) / "grism/extract1d" / str(r["file"]))
    except Exception:  # noqa: BLE001
        return np.nan, np.nan
    i = int(np.argmin(np.abs(w - float(r["center_A"]))))
    j = max(i - 4, 0) + int(np.nanargmax(f[max(i - 4, 0):i + 5]))
    c0, hw = w[j], 1.5 * max(float(r["fwhm_A"]), 25.0)
    blue = np.nansum(np.clip(f[(w >= c0 - hw) & (w < c0 - 5)], 0, None))
    red = np.nansum(np.clip(f[(w > c0 + 5) & (w <= c0 + hw)], 0, None))
    asym = float((red - blue) / (red + blue)) if red + blue > 0 else np.nan
    line = float(np.nansum(f[(w >= c0 - hw) & (w <= c0 + hw)]) * np.median(np.diff(w))) * 1e-17      # erg/s/cm2
    pivot_um, width_um = ROMAN_BANDS[band[0]]
    mag = float(r["mag_ab"]) if "mag_ab" in r.colnames else np.nan
    flam = 10 ** (-0.4 * (mag + 48.6)) * 2.998e18 / (pivot_um * 1e4) ** 2                          # erg/s/cm2/A
    return asym, line / (flam * width_um * 1e4) if np.isfinite(flam) and flam > 0 else np.nan


def error_ratio(group: Path, r) -> float:
    """1-D error at the line over the spectrum's median error: large at the noisy band edges and on masked rows."""

    try:
        w, _, e, *_ = read_1d_spectrum(Path(group) / "grism/extract1d" / str(r["file"]))
    except Exception:  # noqa: BLE001
        return np.nan
    good = np.isfinite(e) & (e > 0)
    return float(e[int(np.argmin(np.abs(w - float(r["center_A"]))))] / np.median(e[good])) if good.any() else np.nan


def _check(task):
    path, center_A, min_snr, max_off, exp_snr, r50, fwhm, max_side = task
    try:
        with fits.open(path, memmap=True, lazy_load_hdus=True) as h:
            if not line_shape(h, center_A, r50_pix=r50, fwhm_A=fwhm) or not side_chi2(h, center_A) <= max_side:
                return False, np.nan, np.nan, 0, np.nan, float(h[0].header.get("SCATFRAC", 0.0))
            off, snr2d = line_on_trace(h, center_A)
            ex = exposure_line_flux(h, center_A)
            scat = float(h[0].header.get("SCATFRAC", 0.0))
    except Exception:  # noqa: BLE001
        return False, np.nan, np.nan, 0, np.nan, np.nan
    if not ex:
        return False, off, snr2d, 0, np.nan, scat
    f = np.array([v[0] for v in ex]); e = np.array([v[1] for v in ex])
    ok = e > 0
    if not ok.all():
        return False, off, snr2d, len(ex), np.nan, scat
    mean = np.sum(f / e**2) / np.sum(1 / e**2)
    chi = float(np.max(np.abs(f - mean) / e)) if len(f) > 1 else 0.0
    min_exp = float(np.min(f / e))
    good = (np.isfinite(off) and abs(off) <= max_off and snr2d >= min_snr and min_exp >= exp_snr and chi < 3.0)
    return bool(good), off, snr2d, len(ex), min_exp, scat


def equivalent_width(group: Path, r) -> float:
    """Observed-frame equivalent width (A) of the candidate's line: its flux in 5 bins of the continuum-filtered
    1-D spectrum over the median continuum 50-150 A away (inf when the continuum is not positive).  Residuals of
    bright continua (filter edges, a star's bands) have small EWs; emission lines large ones."""

    try:
        w, f, _, tot, _, _ = read_1d_spectrum(Path(group) / "grism/extract1d" / str(r["file"]))
    except Exception:  # noqa: BLE001
        return np.nan
    c0 = float(r["center_A"])
    i = int(np.argmin(np.abs(w - c0)))
    flux = float(np.nansum(f[max(i - 2, 0):i + 3]) * np.median(np.diff(w)))
    side = (np.abs(w - c0) > 50) & (np.abs(w - c0) < 150)
    cont = float(np.nanmedian((tot - f)[side])) if side.any() else np.nan
    return flux / cont if cont > 0 else np.inf


ORDER0_GRID_A = np.arange(-600.0, 401.0, 10.0)


def _peak_profile(group: Path, r):
    """Continuum-filtered optimal 1-D around the candidate's peak on :data:`ORDER0_GRID_A` (A from the peak),
    normalised to the peak, and its error; None without a positive peak."""

    try:
        w, f, e, *_ = read_1d_spectrum(Path(group) / "grism/extract1d" / str(r["file"]))
    except Exception:  # noqa: BLE001
        return None
    i = int(np.argmin(np.abs(w - float(r["center_A"]))))
    j = max(i - 4, 0) + int(np.nanargmax(f[max(i - 4, 0):i + 5]))
    if not f[j] > 0:
        return None
    g = ORDER0_GRID_A
    return np.interp(g, w - w[j], f / f[j], left=np.nan, right=np.nan), np.interp(g, w - w[j], e / f[j], left=np.nan, right=np.nan)


def order0_template(group: Path, candidates: Table, min_snr: float = 20.0, min_n: int = 30):
    """The empirical zeroth-order profile of this run: the median peak-normalised profile of the candidates that
    sit on a catalogued star's order-0 image (``order0``), S/N >= ``min_snr``; None with fewer than ``min_n``.
    Built from the data, not assumed: order 0 is a short dispersed image whose shape (width, a fainter
    companion) is the same for every star."""

    if "order0" not in candidates.colnames:
        return None
    o0 = candidates[np.asarray(candidates["order0"], bool) & (candidates["snr"] >= min_snr)]
    prof = [p[0] for p in (_peak_profile(group, r) for r in o0) if p is not None]
    return np.nanmedian(prof, axis=0) if len(prof) >= min_n else None


def order0_dchi2(group: Path, r, template) -> float:
    """chi2(Gaussian of the line's own width) - chi2(order-0 template), both scaled to the data over -500..+300 A
    of the peak: > 0 when the feature looks like a zeroth-order image rather than a line."""

    p = _peak_profile(group, r)
    if p is None or template is None:
        return np.nan
    y, e = p
    g = ORDER0_GRID_A
    k = np.isfinite(y) & np.isfinite(e) & (e > 0) & np.isfinite(template) & (g > -500) & (g < 300)

    def chi2(m):
        a = np.sum(y[k] * m[k] / e[k] ** 2) / np.sum(m[k] ** 2 / e[k] ** 2)
        return float(np.sum(((y[k] - a * m[k]) / e[k]) ** 2))

    sig = max(float(r["fwhm_A"]), 25.0) / 2.355
    return chi2(np.exp(-0.5 * (g / sig) ** 2)) - chi2(template)


def confident_emitters(group: Path, candidates: Table, min_snr: float = 5.0, max_offset_pix: float = 1.5, exp_snr: float = 2.0,
                       max_contam: float = 0.3, max_fwhm_A: float = 120.0, min_ew_A: float = 20.0, point_r50_pix: float = 1.45,
                       point_mag: float = 22.0, point_min_ew_A: float = 100.0, finite_ew_mag: float = 23.0,
                       lam_range_A=(10300.0, 18900.0), order0_max_dchi2: float = 25.0, min_fwhm_A: float = 20.0,
                       max_side_chi2: float = 3.0, max_error_ratio: float = 3.0, max_band_ratio: float = 0.8,
                       asym_snr: float = 15.0, min_asymmetry: float = -0.3, band: str = "F146", n_workers: int = 1) -> Table:
    from ..parallel import map_workers

    template = order0_template(group, candidates)
    t = best_per_source(candidates)                   # the rank-1 candidate of each source
    t = t[(t["snr"] >= min_snr) & (np.nan_to_num(np.asarray(t["contam_frac"], float), nan=1.0) <= max_contam)
          & (t["fwhm_A"] <= max_fwhm_A) & (t["fwhm_A"] >= min_fwhm_A)               # narrower than the LSF: a spike
          & (t["center_A"] >= lam_range_A[0]) & (t["center_A"] <= lam_range_A[1])]
    t["error_ratio"] = [error_ratio(group, r) for r in t]
    t = t[np.nan_to_num(np.asarray(t["error_ratio"], float), nan=99.0) <= max_error_ratio]
    if "order0" in t.colnames:                        # on another source's zeroth-order image: not a line
        t = t[~np.asarray(t["order0"], bool)]
    if "roll_check" in t.colnames:
        t = t[~np.isin(np.asarray(t["roll_check"]), ["shift", "offtrace"])]
    t["ew_obs_A"] = [equivalent_width(group, r) for r in t]
    t = t[np.asarray(t["ew_obs_A"], float) >= min_ew_A]
    # photometrically possible (the line within the source's band flux) and, where S/N allows, not lopsided like a
    # zeroth-order image
    m = [asymmetry_and_band_ratio(group, r, (band,)) for r in t]
    t["asymmetry"], t["line_band_ratio"] = [v[0] for v in m], [v[1] for v in m]
    a, br = np.asarray(t["asymmetry"], float), np.asarray(t["line_band_ratio"], float)
    t = t[~(br > max_band_ratio) & ~((np.asarray(t["snr"], float) >= asym_snr) & (a < min_asymmetry))]
    # point-like (on the stellar sequence, where sizes separate it: brighter than point_mag): mostly stars, whose
    # continuum-filtered spectra show features weak against the continuum.  Kept only with a strong line on a
    # measured continuum (compact star-forming galaxies, QSOs).
    if "flux_radius" in t.colnames and "mag_ab" in t.colnames:
        ew = np.asarray(t["ew_obs_A"], float)
        point = (np.asarray(t["flux_radius"], float) < point_r50_pix) & (np.asarray(t["mag_ab"], float) < point_mag)
        t["point_like"] = point
        t = t[~point | (np.isfinite(ew) & (ew >= point_min_ew_A))]
        # brighter than finite_ew_mag a real line sits on a measurable continuum: a "line" with none under it
        # (non-positive continuum) is a star's or a neighbour's residual (simulation: 16 of 28 such stars, 1 of 44 galaxies)
        bright = np.asarray(t["mag_ab"], float) < finite_ew_mag
        t = t[~bright | np.isfinite(np.asarray(t["ew_obs_A"], float))]
    tasks = [(str(spec2d_of(group, r["file"])), float(r["center_A"]), min_snr, max_offset_pix, exp_snr,
              float(r["flux_radius"]) if "flux_radius" in t.colnames else np.nan, float(r["fwhm_A"]), max_side_chi2) for r in t]
    res = map_workers(_check, tasks, n_workers) if tasks else []
    for k, name in enumerate(("confident", "line_offset_pix", "line_snr_2d", "n_exp", "min_exp_snr", "scat_frac_spec")):
        t[name] = [r[k] for r in res] if res else []
    t = t[np.asarray(t["confident"], bool)] if len(t) else t
    # shaped like this run's zeroth-order images (from stars off the detector or uncatalogued, which the geometric
    # order0 test cannot place): not a line
    t["order0_dchi2"] = [order0_dchi2(group, r, template) for r in t]
    t["order0_shape"] = np.nan_to_num(np.asarray(t["order0_dchi2"], float), nan=-1.0) > order0_max_dchi2
    t = t[~np.asarray(t["order0_shape"], bool)] if len(t) else t
    t.sort("snr", reverse=True)
    return t


def line_catalog(group: Path, emitters: Table) -> Table:
    rows = []
    for r in emitters:
        try:
            w, f, e, _, _, cov = read_1d_spectrum(Path(group) / "grism/extract1d" / str(r["file"]))
        except Exception:  # noqa: BLE001
            continue
        dw = float(np.median(np.diff(w))) if w.size > 1 else np.nan
        z = float(r["z"])
        for name in CATALOG_LINES:
            lam = REST_LINES[name] * (1 + z)
            if not (w.min() + 50 < lam < w.max() - 50):
                continue
            i = int(np.argmin(np.abs(w - lam)))
            snr = _snr_at(w, f, e, lam, cov=cov)
            flux = float(np.nansum(f[max(i - 2, 0):i + 3]) * dw)
            rows.append((int(r["ID"]), z, name, REST_LINES[name], lam, flux, flux / snr if snr and np.isfinite(snr) and snr != 0 else np.nan, snr))
    return Table(rows=rows or None, names=["ID", "z", "line", "rest_A", "obs_A", "flux", "flux_err", "snr"],
                 dtype=[int, float, str, float, float, float, float, float])

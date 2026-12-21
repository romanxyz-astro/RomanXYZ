"""Line measurements on 2-D products, the line catalog, and the line selections of the product folder.

The robust emitters themselves come from :mod:`romanxyz.post.emitters`.  Here:

* exposure-level and 2-D line tests used by the selections and the quick-look lists: :func:`exposure_line_flux`,
  :func:`line_on_trace`, :func:`line_shape`, :func:`asymmetry_and_band_ratio`, :func:`equivalent_width`, and the
  zeroth-order shape test (:func:`order0_template`, :func:`order0_dchi2`);
* :func:`line_catalog`: every common line measured at each source's redshift (S/N and flux in a 5-bin window of the
  continuum-filtered optimal 1-D spectrum), one row per source and line;
* :func:`broad_line_candidates` (broad compact lines), :func:`oiii_halpha_pairs` ([OIII]5008 + Halpha galaxies) and
  :func:`intrinsic_fwhm_kms`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from ..grism.extract2d import frame_count, frame_hdu
from ..grism.spec2d import open_2d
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


def equivalent_width(group: Path, r, n_fwhm: float | None = None, min_fwhm_A: float = 25.0) -> float:
    """Observed-frame equivalent width (A) of the candidate's line: its flux in 5 bins of the continuum-filtered
    1-D spectrum over the median continuum 50-150 A away (inf when the continuum is not positive).  Residuals of
    bright continua (filter edges, a star's bands) have small EWs; emission lines large ones.

    ``n_fwhm`` (broad lines): the flux within +- ``n_fwhm`` x FWHM (``fwhm_A``, at least ``min_fwhm_A``) over the median
    continuum 2.5-4 x FWHM away.  The 5-bin flux over a continuum 50-150 A away measures a broad line's core over its
    own wings (DESI QSOs with broad Halpha: median 48 A vs 199 A over +- 1.5 FWHM; a third fail EW >= 30)."""

    try:
        w, f, _, tot, _, _ = read_1d_spectrum(Path(group) / "grism/extract1d" / str(r["file"]))
    except Exception:  # noqa: BLE001
        return np.nan
    c0 = float(r["center_A"])
    if n_fwhm:
        fw = max(float(r["fwhm_A"]) if np.isfinite(float(r["fwhm_A"])) else 0.0, min_fwhm_A)
        m = np.abs(w - c0) <= n_fwhm * fw
        side = (np.abs(w - c0) > 2.5 * fw) & (np.abs(w - c0) < 4.0 * fw)
        flux = float(np.nansum(f[m]) * np.median(np.diff(w)))
    else:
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


# ------------------------------------------------- selections (from the former products/science.py)
C_KMS = 299792.458


def intrinsic_fwhm_kms(fwhm_A, center_A, r50_pix, d_wave_A: float = 10.0):
    """Line FWHM (km/s) with the G150 line-spread function and the source's extent along the dispersion
    (FWHM ~ 2 r50 beyond the PSF, ``d_wave_A`` per pixel) removed in quadrature; NaN when not resolved."""

    from ..post.lines import instrumental_sigma_A

    fwhm_A, center_A, r50 = (np.asarray(v, float) for v in (fwhm_A, center_A, r50_pix))
    inst = np.array([2.3548 * float(instrumental_sigma_A(c, d_wave_A, 2.0 * r)) for c, r in zip(center_A, r50)])
    with np.errstate(invalid="ignore"):
        return np.where(fwhm_A > inst, np.sqrt(np.clip(fwhm_A**2 - inst**2, 0, None)) / center_A * C_KMS, np.nan)


def broad_line_candidates(group: Path, candidates: Table, min_snr: float = 15.0, fwhm_kms=(1000.0, 5000.0), max_contam: float = 0.2,
                          exp_snr: float = 3.0, ew_A=(30.0, 1500.0), max_radius: float = 3.0, max_offset_pix: float = 1.0,
                          min_snr_2d: float = 10.0, max_outer: float = 0.3) -> Table:
    """Broad lines (intrinsic FWHM in ``fwhm_kms``, :func:`intrinsic_fwhm_kms`) on a compact source's own
    continuum (observed EW in ``ew_A``: features with no continuum under them are contaminants -- order 0,
    ghost arcs), line-shaped, in every exposure, off scattered light."""

    t = best_per_source(candidates)                   # the rank-1 candidate of each source
    r50 = np.asarray(t["flux_radius"], float) if "flux_radius" in t.colnames else np.zeros(len(t))
    t["fwhm_kms"] = intrinsic_fwhm_kms(t["fwhm_A"], t["center_A"], np.nan_to_num(r50))
    sel = (t["snr"] >= min_snr) & (np.nan_to_num(t["fwhm_kms"]) >= fwhm_kms[0]) & (np.nan_to_num(t["fwhm_kms"]) <= fwhm_kms[1]) & \
          (np.nan_to_num(np.asarray(t["contam_frac"], float), nan=1.0) <= max_contam)
    if "scattered_light" in t.colnames:
        sel &= ~np.asarray(t["scattered_light"], bool)
    if "order0" in t.colnames:
        sel &= ~np.asarray(t["order0"], bool)
    if "roll_check" in t.colnames:
        bad = np.isin(np.asarray(t["roll_check"]), ["shift", "offtrace", "missing"])
        if "roll_consistent" in t.colnames:                     # >= 2 roll angles: the per-line roll rule instead
            bad = np.where(np.asarray(t["n_roll"]) >= 2, ~np.asarray(t["roll_consistent"], bool), bad)
        sel &= ~bad
    if "flux_radius" in t.colnames:
        sel &= np.asarray(t["flux_radius"], float) <= max_radius
    t = t[sel]

    t["ew_obs_A"] = [equivalent_width(group, r) for r in t]
    t = t[(np.asarray(t["ew_obs_A"], float) >= ew_A[0]) & (np.asarray(t["ew_obs_A"], float) <= ew_A[1])]

    t["line_band_ratio"] = [asymmetry_and_band_ratio(group, r)[1] for r in t]
    t = t[~(np.asarray(t["line_band_ratio"], float) > 0.8)]                  # more than the source's flux: not its line

    keep = []
    for r in t:
        try:
            with open_2d(spec2d_of(group, r["file"])) as h:
                ex = exposure_line_flux(h, float(r["center_A"]))
                shape = line_shape(h, float(r["center_A"]), r50_pix=float(r["flux_radius"]) if "flux_radius" in t.colnames else None,
                                   fwhm_A=float(r["fwhm_A"]), max_outer=max_outer)
                off, snr2d = line_on_trace(h, float(r["center_A"]))
        except Exception:  # noqa: BLE001
            ex, shape, off, snr2d = [], False, np.nan, np.nan
        keep.append(shape and np.isfinite(off) and abs(off) <= max_offset_pix and snr2d >= min_snr_2d
                    and bool(ex) and all(e > 0 and f / e >= exp_snr for f, e in ex))
    t = t[np.array(keep, bool)] if len(t) else t

    template = order0_template(group, candidates)
    t["order0_dchi2"] = [order0_dchi2(group, r, template) for r in t]
    t = t[~(np.nan_to_num(np.asarray(t["order0_dchi2"], float), nan=-1.0) > 25.0)] if len(t) else t   # order 0, not AGN
    t.sort("snr", reverse=True)
    return t


RATIO_OIII_HA = REST_LINES["OIII5007"] / REST_LINES["Ha"]


def _line_centroid(w, f, lam, half_A: float = 35.0):
    sel = np.abs(w - lam) <= half_A
    y = np.clip(np.nan_to_num(f[sel]), 0, None)
    return float(np.sum(w[sel] * y) / y.sum()) if sel.any() and y.sum() > 0 else np.nan


def oiii_halpha_pairs(group: Path, candidates: Table, catalog: Table, min_snr: float = 7.0, exp_snr: float = 3.0,
                      max_ratio_err: float = 0.0015, max_offset_pix: float = 1.5, max_contam: float = 0.3,
                      z_range=(1.0, 1.88), min_ew_A: float = 20.0, min_mag: float = 17.0, min_radius_pix: float = 1.8) -> Table:
    """Galaxies with both Halpha and [OIII]5008 detected on their own: each line S/N >= ``min_snr`` in the
    continuum-filtered optimal 1-D spectrum and >= ``exp_snr`` in every exposure, on the trace and line-shaped
    in 2-D, off scattered light, contamination <= ``max_contam``, observed EW >= ``min_ew_A`` each (a bright
    star's continuum wiggles fail it; saturated sources, ones brighter than ``min_mag`` and unresolved ones --
    ``flux_radius`` < ``min_radius_pix``, the PSF gives ~1.2 px: stars, QSOs -- are skipped); and the
    two observed centroids at the rest-frame
    ratio 5008.24 / 6564.61 within ``max_ratio_err`` (fractional; a wavelength zero-point error cannot fake it).
    ``z`` is re-derived from the two centroids; [OIII]4960 and Hbeta S/N are reported."""

    from ..grism.extract1d import read_1d_spectrum as read_table
    from ..grism.line_search import _snr_at, scattered_light_at

    cat = {int(r["ID"]): r for r in catalog}

    t = best_per_source(candidates)                   # the rank-1 candidate of each source
    t = t[(np.asarray(t["z"], float) > z_range[0] - 0.05) & (np.asarray(t["z"], float) < z_range[1] + 0.05)]
    if "order0" in t.colnames:
        t = t[~np.asarray(t["order0"], bool)]
    rows = []
    for r in t:
        c = cat.get(int(r["ID"]))
        if c is None or ("saturated" in c.colnames and bool(c["saturated"])) or not float(c["mag_ab"]) >= min_mag \
                or not float(c["flux_radius"]) >= min_radius_pix:
            continue
        try:
            s = read_table(Path(group) / "grism/extract1d" / str(r["file"]))
        except Exception:  # noqa: BLE001
            continue
        w = np.asarray(s["wavelength_um"], float) * 1e4
        f, e = np.asarray(s["line_flux_opt"], float), np.asarray(s["fluxerr_opt"], float)
        tot, con = np.asarray(s["flux_opt"], float), np.asarray(s["contam_opt"], float)
        cov = np.asarray(s["flux_cov_opt"], float) if "flux_cov_opt" in s.colnames else None
        z0 = float(r["z"])
        lo, lh = _line_centroid(w, f, REST_LINES["OIII5007"] * (1 + z0)), _line_centroid(w, f, REST_LINES["Ha"] * (1 + z0))
        if not (np.isfinite(lo) and np.isfinite(lh)):
            continue
        ratio_err = lo / lh / RATIO_OIII_HA - 1.0
        z = 0.5 * (lo / REST_LINES["OIII5007"] + lh / REST_LINES["Ha"]) - 1.0
        if abs(ratio_err) > max_ratio_err or not (z_range[0] <= z <= z_range[1]):
            continue
        snr = {k: _snr_at(w, f, e, REST_LINES[k] * (1 + z), cov=cov) for k in ("OIII5007", "Ha", "OIII4959", "Hb")}
        if not (snr["OIII5007"] >= min_snr and snr["Ha"] >= min_snr):
            continue
        cfrac, ew = [], []
        dw = float(np.median(np.diff(w)))
        for lam in (lo, lh):
            k = np.abs(w - lam) <= 50
            cfrac.append(float(np.nansum(con[k]) / max(np.nansum(np.abs(tot[k])), 1e-30)))
            i = int(np.argmin(np.abs(w - lam)))
            side = (np.abs(w - lam) > 50) & (np.abs(w - lam) < 150)
            cont = float(np.nanmedian((tot - f)[side]))
            line = float(np.nansum(f[max(i - 2, 0):i + 3]) * dw)
            ew.append(line / cont if cont > 0 else np.inf)
        if max(cfrac) > max_contam or min(ew) < min_ew_A:
            continue
        path = spec2d_of(group, r["file"])
        r50 = float(c["flux_radius"])
        ok = True
        try:
            with open_2d(path) as h:
                for lam in (lo, lh):
                    ex = exposure_line_flux(h, lam)
                    off, _ = line_on_trace(h, lam)
                    ok &= bool(ex) and all(ee > 0 and ff / ee >= exp_snr for ff, ee in ex)
                    ok &= np.isfinite(off) and abs(off) <= max_offset_pix and line_shape(h, lam, r50_pix=r50, fwhm_A=float(r["fwhm_A"]))
            ok &= not any(scattered_light_at(path, lam)[0] for lam in (lo, lh))
        except Exception:  # noqa: BLE001
            ok = False
        if ok:
            rows.append((int(r["ID"]), z, lo, lh, ratio_err, snr["OIII5007"], snr["Ha"], snr["OIII4959"], snr["Hb"],
                         max(cfrac), min(ew), r50, float(c["mag_ab"]), str(r["file"])))
    out = Table(rows=rows or None, names=["ID", "z", "oiii_A", "halpha_A", "ratio_err", "snr_oiii5008", "snr_halpha", "snr_oiii4960",
                                          "snr_hbeta", "contam_frac", "min_ew_obs_A", "flux_radius", "mag_ab", "file"],
                dtype=[int, float, float, float, float, float, float, float, float, float, float, float, float, str])
    if len(out):
        out["score"] = np.minimum(out["snr_oiii5008"], out["snr_halpha"])
        out.sort("score", reverse=True)
    return out

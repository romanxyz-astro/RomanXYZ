"""Confident emission-line sources and their line catalog.

:func:`confident_emitters` keeps line-search candidates whose anchor line is >= ``min_snr`` sigma in the 1-D
spectrum, sits on the trace in the 2-D coadd (cross-dispersion centroid of the continuum-filtered line within
``max_offset_pix`` of the cutout centre, 2-D S/N >= ``min_snr``), and is seen in every exposure that covers it
(S/N >= ``exp_snr`` each, fluxes consistent within 3 sigma: a cosmic ray or hot pixel is in one exposure only),
shaped like a line (:func:`line_shape`), no broader than ``max_fwhm_A`` and with an observed equivalent width >= ``min_ew_A`` (residuals of bright
continua -- filter cut-on, stellar bands -- are broad or weak against their continuum).
Lines on bright-star halos / ghosts are kept and labelled (``scattered_light``).

:func:`line_catalog` measures every common line at each source's redshift (S/N and flux in a 5-bin window of the
continuum-filtered optimal 1-D spectrum), one row per source and line.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from ..grism.line_search import _snr_at, read_1d_spectrum
from ..post.lines import REST_LINES

#: lines measured for the line catalog (REST_LINES names; [OII] as the blend)
CATALOG_LINES = ["Lya", "OII3727", "NeIII3869", "Hd", "Hg", "Hb", "OIII4959", "OIII5007", "HeI5876", "OI6300", "Ha",
                 "SII6716", "SII6731", "SIII9069", "SIII9531", "Pad", "HeI10830", "Pag", "Pab", "FeII12570", "FeII16440",
                 "Bre", "Paa", "Brd"]


def spec2d_of(group: Path, file_1d: str) -> Path:
    return Path(group) / "grism/extract2d" / str(file_1d).replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")


def exposure_line_flux(h, center_A: float) -> list[tuple[float, float]]:
    """Line flux and error in a 5 x 5 px box of each exposure's contamination-subtracted, continuum-filtered
    2-D cutout at ``center_A`` (exposures that cover it)."""

    out = []
    for i in range(len(h)):
        name = h[i].name
        if not (name.startswith("LINE2D-") and name[7:].isdigit()):
            continue
        k = name[7:]
        wave = np.asarray(h[f"WAVE-{k}"].data["wavelength"], float) * 1e4
        if not (wave.min() + 30 < center_A < wave.max() - 30):
            continue
        j = int(np.argmin(np.abs(wave - center_A)))
        line = np.asarray(h[name].data, float)
        w = np.asarray(h[f"WHT2D-{k}"].data, float)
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
    if np.isfinite(tilt) and tilt > max_tilt_A:
        return False
    if r50_pix is not None and np.isfinite(r50_pix) and r50_pix < 4:
        c5 = slice(max(j - 2, 0), j + 3)
        inner = np.nansum(np.clip(line[mid - 2:mid + 3, c5], 0, None)) / 5
        outer = np.nansum(np.clip(np.r_[line[mid - 10:mid - 6, c5], line[mid + 7:mid + 11, c5]], 0, None)) / 8
        if inner > 0 and outer / inner > max_outer:
            return False
    return True


def _check(task):
    path, center_A, min_snr, max_off, exp_snr, r50, fwhm = task
    try:
        with fits.open(path, memmap=False) as h:
            if not line_shape(h, center_A, r50_pix=r50, fwhm_A=fwhm):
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


def zeroth_order_like(group: Path, r, sep_A=(250.0, 350.0), ratio=(0.04, 0.5), min_fwhm_A: float = 100.0) -> bool:
    """A bright star's zeroth-order image on the trace, not a line: broad (FWHM >= ``min_fwhm_A``) with a
    fainter companion ``sep_A`` bluer at ``ratio`` of its peak (S/N >= 5) -- the shape seen on the commissioning
    test data, where order 0 is not calibrated.  A heuristic label for VI, not a cut."""

    if not float(r["fwhm_A"]) >= min_fwhm_A:
        return False
    try:
        w, f, e, _, _, _ = read_1d_spectrum(Path(group) / "grism/extract1d" / str(r["file"]))
    except Exception:  # noqa: BLE001
        return False
    c0 = float(r["center_A"])
    i = int(np.argmin(np.abs(w - c0)))
    peak = np.nanmax(f[max(i - 3, 0):i + 4])
    sel = (c0 - w > sep_A[0]) & (c0 - w < sep_A[1]) & np.isfinite(f) & (e > 0)
    if not sel.any() or not peak > 0:
        return False
    j = np.where(sel)[0][np.argmax(f[sel])]
    return bool(ratio[0] <= f[j] / peak <= ratio[1] and f[j] / e[j] >= 5)


def confident_emitters(group: Path, candidates: Table, min_snr: float = 5.0, max_offset_pix: float = 1.5, exp_snr: float = 2.0,
                       max_contam: float = 0.3, max_fwhm_A: float = 120.0, min_ew_A: float = 20.0, n_workers: int = 1) -> Table:
    from ..parallel import map_workers

    t = candidates.copy()
    t.sort("score", reverse=True)
    _, first = np.unique(np.asarray(t["ID"]), return_index=True)
    t = t[np.sort(first)]
    t = t[(t["snr"] >= min_snr) & (np.nan_to_num(np.asarray(t["contam_frac"], float), nan=1.0) <= max_contam)
          & (t["fwhm_A"] <= max_fwhm_A)]
    if "roll_check" in t.colnames:
        t = t[~np.isin(np.asarray(t["roll_check"]), ["shift", "offtrace"])]
    t["ew_obs_A"] = [equivalent_width(group, r) for r in t]
    t = t[np.asarray(t["ew_obs_A"], float) >= min_ew_A]
    tasks = [(str(spec2d_of(group, r["file"])), float(r["center_A"]), min_snr, max_offset_pix, exp_snr,
              float(r["flux_radius"]) if "flux_radius" in t.colnames else np.nan, float(r["fwhm_A"])) for r in t]
    res = map_workers(_check, tasks, n_workers) if tasks else []
    for k, name in enumerate(("confident", "line_offset_pix", "line_snr_2d", "n_exp", "min_exp_snr", "scat_frac_spec")):
        t[name] = [r[k] for r in res] if res else []
    t = t[np.asarray(t["confident"], bool)] if len(t) else t
    t["zeroth_order_like"] = [zeroth_order_like(group, r) for r in t]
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

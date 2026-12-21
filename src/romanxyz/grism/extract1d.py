"""1-D extraction from combined 2-D spectra.

Two estimators are written side by side for every source:

``boxcar`` (SAPPHIRES ``wfss/extract1d.py``)
    Sum of ``2 * aperture + 1`` cross-dispersion rows, the box re-centred on
    the source's measured profile.  Simple and model-free, but it misses the
    wings of extended sources.

``optimal`` (Horne 1986)
    ``F = sum_k c_k S_k`` with ``c_k = (P_k / V_k) / sum_k (P_k^2 / V_k)``, where
    ``P`` is the source's spatial profile normalised over the full 2-D aperture
    (by default the direct image's, ``ALIGN_<band>``; optionally measured per
    wavelength chunk from the contamination-subtracted spectrum).  It recovers
    the flux inside the profile's rows at higher S/N.

Total flux: ``F_tot = F * APCORR_OPT / EE(lambda, APCORR_R)``.  ``APCORR_OPT`` is
1 / the direct image's light fraction in the profile's rows, counting light
within ``APCORR_R`` px of the source; ``EE`` (:func:`psf_encircled_energy`) is
the grism PSF's encircled energy at that radius, i.e. the PSF wings beyond it.

Errors include the nearest-neighbour covariances carried in the 2-D products
(``COVX2D`` across the trace, ``COVL2D`` along wavelength):
``var(F) = sum_k c_k^2 V_k + 2 sum_k c_k c_{k+1} COVX_k``, and ``*_cov`` columns
give ``cov(F_j, F_{j+1})`` between neighbouring wavelength bins.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .. import __version__, run_user

# Encircled energy of the order-1 grism PSF (STPSF, unit-normalised at infinity) within radius PSF_EE_R (px), mean of
# the roman_disperser PSF cache over the 18 SCAs x 4x4 positions (spread <= 1.2% at 10 px).
PSF_EE_WAVE = np.round(np.arange(0.9, 2.001, 0.1), 2)       # um
PSF_EE_R = np.array([4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0])
PSF_EE = np.array([
    (0.857, 0.897, 0.922, 0.940, 0.952, 0.965, 0.971),  # 0.9
    (0.848, 0.886, 0.915, 0.934, 0.947, 0.962, 0.970),  # 1.0
    (0.837, 0.879, 0.909, 0.928, 0.942, 0.959, 0.968),  # 1.1
    (0.832, 0.872, 0.902, 0.921, 0.937, 0.956, 0.966),  # 1.2
    (0.824, 0.867, 0.893, 0.915, 0.931, 0.952, 0.963),  # 1.3
    (0.815, 0.863, 0.888, 0.910, 0.925, 0.948, 0.961),  # 1.4
    (0.809, 0.854, 0.882, 0.905, 0.920, 0.943, 0.957),  # 1.5
    (0.805, 0.844, 0.876, 0.897, 0.915, 0.939, 0.954),  # 1.6
    (0.800, 0.839, 0.871, 0.892, 0.911, 0.935, 0.951),  # 1.7
    (0.794, 0.836, 0.867, 0.888, 0.906, 0.930, 0.947),  # 1.8
    (0.789, 0.831, 0.864, 0.882, 0.899, 0.925, 0.944),  # 1.9
    (0.785, 0.825, 0.857, 0.878, 0.895, 0.922, 0.940),  # 2.0
])


def psf_encircled_energy(lam_um, r_pix):
    """Grism PSF encircled energy (fraction of the total) within ``r_pix`` px at ``lam_um`` (bilinear in the table,
    clamped to 0.9-2.0 um and 4-20 px)."""

    lam = np.clip(np.asarray(lam_um, float), PSF_EE_WAVE[0], PSF_EE_WAVE[-1])
    r = float(np.clip(r_pix, PSF_EE_R[0], PSF_EE_R[-1]))
    at_r = np.array([np.interp(r, PSF_EE_R, row) for row in PSF_EE])
    return np.interp(lam, PSF_EE_WAVE, at_r)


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


def direct_profile(align_cube, n_rows: int, center: float | None = None, max_shift: float = 3.0):
    """Cross-dispersion profile from the direct image aligned to the 2-D rows (``ALIGN_<band>``: exposures x rows x
    columns): each exposure's cut-out collapsed along the dispersion, averaged over the exposures that have one, kept
    from the peak outwards while it keeps falling (a neighbour's rise ends it), normalised to unit sum; None if empty.

    The direct image is far deeper per pixel than one wavelength bin of a faint source's 2-D spectrum, so for such
    sources it gives the galaxy's whole profile, wings included, where the 2-D data give only a truncated core."""

    a = np.asarray(align_cube, dtype=float)
    if a.ndim == 2:
        a = a[None]
    good = [np.nansum(np.clip(x, 0, None), axis=1) for x in a if np.isfinite(x).any()]
    if not good:
        return None
    prof = np.mean(good, axis=0)
    if prof.size != n_rows:                       # centred cut-outs: take the central n_rows
        off = (prof.size - n_rows) // 2
        prof = prof[off:off + n_rows] if off >= 0 else np.pad(prof, (-off, n_rows - prof.size + off))
    near = np.ones(n_rows, bool) if center is None else np.abs(np.arange(n_rows) - center) <= max_shift
    if not np.any((prof > 0) & near):
        return None
    peak = int(np.argmax(np.where(near, prof, -np.inf)))
    lo, hi = peak, peak
    while lo > 0 and 0 < prof[lo - 1] <= prof[lo]:
        lo -= 1
    while hi < n_rows - 1 and 0 < prof[hi + 1] <= prof[hi]:
        hi += 1
    out = np.zeros(n_rows)
    out[lo:hi + 1] = prof[lo:hi + 1]
    return out / out.sum()


def total_radius(r50: float = 2.0, r_factor: float = 4.0, r_min: float = 10.0, r_max: float = 20.0) -> float:
    """Radius (px) within which :func:`aperture_fraction` counts a source's direct-image light: ``r_factor * r50``,
    at least ``r_min`` (the PSF wings beyond it are :func:`psf_encircled_energy`'s), at most ``r_max``."""

    return float(np.clip(float(r_factor) * float(np.nan_to_num(r50, nan=2.0)), r_min, r_max))


def aperture_fraction(direct, rowpas, lo: float, hi: float, r50: float = 2.0, r_factor: float = 4.0, r_min: float = 10.0,
                      r_max: float = 20.0) -> float:
    """Fraction of a source's direct-image light (north-up, east-left cut-out ``direct``) between ``lo`` and ``hi`` px
    across the dispersion, averaged over the exposures' cross-dispersion position angles ``rowpas`` (deg E of N of +row);
    light within :func:`total_radius` px of the centre counts (neighbours further out stay out).  The optimal 1-D flux is
    the flux inside its profile's rows, so 1 / this is the correction to the light within that radius."""

    img = np.nan_to_num(np.asarray(direct, float))     # unclipped: clipping noise at zero inflates the total
    n = img.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    east, north = -(xx - (img.shape[1] - 1) / 2.0), yy - c
    inside = np.hypot(east, north) <= total_radius(r50, r_factor, r_min, r_max)
    tot = img[inside].sum()
    if tot <= 0 or not len(rowpas):
        return np.nan
    fr = []
    for pa in rowpas:
        t = np.deg2rad(float(pa))
        d = east * np.sin(t) + north * np.cos(t)
        fr.append(img[inside & (d >= lo) & (d <= hi)].sum() / tot)
    return float(np.mean(fr))


def direct_profiles_by_wavelength(cubes, wave_um, n_rows: int, center: float | None = None, max_shift: float = 3.0,
                                  min_snr: float = 20.0):
    """Optimal-extraction profile ``P[k, j]`` from the direct images of several bands: each band's
    :func:`direct_profile` sits at its pivot wavelength (``contamination.SED_BAND_PIVOT_UM``; F146 has none) and the
    profile at each wavelength bin is interpolated linearly between them (the nearest band beyond the ends), so it
    follows the PSF's growth with wavelength.  A band counts when its profile reaches ``min_snr`` (noise from the
    cut-out's outer rows); None with fewer than two such bands.  ``cubes``: ``[(band, align_cube), ...]``."""

    from .contamination import SED_BAND_PIVOT_UM

    got = []
    for band, cube in cubes:
        lam = SED_BAND_PIVOT_UM.get(band.upper())
        if lam is None:
            continue
        p = direct_profile(cube, n_rows, center, max_shift)
        if p is None:
            continue
        a = np.asarray(cube, float)
        a = a[None] if a.ndim == 2 else a
        prof = np.nanmean([np.nansum(x, axis=1) for x in a if np.isfinite(x).any()], axis=0)
        off = (prof.size - n_rows) // 2
        prof = prof[off:off + n_rows] if off >= 0 else np.pad(prof, (-off, n_rows - prof.size + off))
        outer = np.r_[a[:, :3].ravel(), a[:, -3:].ravel()]
        outer = outer[np.isfinite(outer)]
        if outer.size < 10:
            continue
        sig_row = 1.4826 * np.median(np.abs(outer - np.median(outer))) * np.sqrt(a.shape[-1] / max(len(a), 1))
        run = p > 0
        snr = prof[run].sum() / (sig_row * np.sqrt(run.sum())) if sig_row > 0 else np.inf
        if snr >= min_snr:
            got.append((lam, p))
    if len(got) < 2:
        return None
    got.sort()
    lams = np.array([g[0] for g in got])
    profs = np.array([g[1] for g in got])                       # bands x rows
    w = np.asarray(wave_um, float)
    out = np.array([np.interp(w, lams, profs[:, k]) for k in range(n_rows)])
    norm = out.sum(axis=0)
    return np.where(norm > 0, out / np.where(norm > 0, norm, 1.0), 0.0)


def spatial_profile(spec2d, wht2d, n_chunks: int = 8, min_snr: float = 10.0, fallback_sigma: float = 1.0,
                    fallback_center: float | None = None, direct=None) -> np.ndarray:
    """Normalised spatial profile ``P[k, j]`` (rows x wavelength bins) for optimal extraction.

    The profile is measured in ``n_chunks`` wavelength chunks; chunks reaching
    ``min_snr`` are interpolated linearly in wavelength (the PSF widens with
    wavelength).  With fewer than two such chunks: the ``direct`` profile when given (:func:`direct_profile`;
    the whole galaxy, not the truncated core a faint 2-D spectrum shows), else one wavelength-averaged profile, or,
    if that is still too faint, a Gaussian of width ``fallback_sigma``.  Each column sums to one over the aperture.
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
    elif direct is not None:                      # too faint for wavelength-resolved profiles: the direct image's
        out[:] = np.asarray(direct, float)[:, None]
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
                        min_valid_pixels: int = 150, optimal: bool = True, profile: str = "direct", return_table: bool = False):
    """Write the boxcar (and optimal) 1-D spectrum of a ``spec_2d_*_comb.fits`` product.

    ``profile`` (optimal weights): ``direct`` -- the direct-image profile (``ALIGN_<band>``; with two or more bands
    interpolated between their pivot wavelengths, :func:`direct_profiles_by_wavelength`), or the 2-D data when there is
    none; ``auto`` -- wavelength-resolved profiles from the 2-D data where the source is bright enough, else
    the direct image; ``data`` -- the 2-D data only.  Profiles measured from the 2-D data are noisy and end at the
    first negative row, so they are narrower than the source and bias the flux low (test bed: line fluxes 0.75 of the
    truth with ``auto`` vs 0.82 with ``direct``, at lower scatter).

    Returns the output path (``return_table``: the Table instead, nothing written -- the run store), or ``None``
    when fewer than ``min_valid_pixels`` wavelength bins carry data.
    """

    from astropy.io import ascii, fits
    from astropy.table import Table

    from .spec2d import open_2d

    spec2d_path = Path(spec2d_path)
    with open_2d(spec2d_path) as hdul:
        spec2d = np.asarray(hdul["SPEC2D"].data, dtype=float)
        line2d = np.asarray(hdul["LINE2D"].data, dtype=float)
        contam2d = np.asarray(hdul["CONTAM2D"].data, dtype=float) if "CONTAM2D" in hdul else np.zeros_like(line2d)
        contamerr2d = np.asarray(hdul["CONTAMERR2D"].data, dtype=float) if "CONTAMERR2D" in hdul else np.zeros_like(line2d)
        wht2d = np.nan_to_num(np.asarray(hdul["WHT2D"].data, dtype=float))
        covx = np.nan_to_num(np.asarray(hdul["COVX2D"].data, dtype=float)) if "COVX2D" in hdul else np.zeros_like(spec2d)
        covl = np.nan_to_num(np.asarray(hdul["COVL2D"].data, dtype=float)) if "COVL2D" in hdul else np.zeros_like(spec2d)
        header = hdul["SPEC2D"].header
        primary = hdul[0].header.copy()
        align, direct, rowpas, cubes = None, None, [], []
        if profile != "data":                   # the detection band's aligned cut-outs, else any band's
            cubes = [(x.name[6:], np.asarray(x.data, dtype=float), x.header) for x in hdul
                     if x.name.startswith("ALIGN_") and x.data is not None]
            cubes = [c for c in cubes if np.isfinite(c[1]).any()]
            if cubes:                                                            # the deepest band
                band, align, ahdr = max(cubes, key=lambda c: np.nansum(np.clip(c[1], 0, None)))
                rowpas = [ahdr[k] for k in ahdr if k.startswith("ROWPA")]
                direct = np.asarray(hdul[f"DIRECT_{band}"].data, float) if f"DIRECT_{band}" in hdul else None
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

    apcorr, r_tot, used = np.nan, np.nan, "none (optimal off)"
    if optimal:
        sigma = _catalog_sigma(primary)
        dprof = direct_profile(align, spec2d.shape[0], center, recenter_max) if align is not None else None
        if profile == "direct" and dprof is not None:          # per-band profiles across wavelength, else one band's
            P = direct_profiles_by_wavelength([(b, c) for b, c, _ in cubes], wave, spec2d.shape[0], center, recenter_max)
            used = "the direct images (ALIGN; bands interpolated in wavelength)"
            if P is None:
                P = np.repeat(dprof[:, None], spec2d.shape[1], axis=1)
                used = f"the direct image (ALIGN_{band}; one band)"
        else:
            P = spatial_profile(spec2d - contam2d, wht2d, fallback_sigma=sigma, fallback_center=center, direct=dprof)
            used = ("the contamination-subtracted 2-D data" if profile == "data" else
                    "contamination-subtracted 2-D data where bright enough, else the direct image (ALIGN)" if dprof is not None
                    else "the contamination-subtracted 2-D data (no ALIGN cut-out)")
        with np.errstate(invalid="ignore", divide="ignore"):
            num = np.where(np.isfinite(var), P / var, 0.0)
            den = np.sum(P * num, axis=0)
            c = np.where(den > 0, num / den, 0.0)
        ores, ovar, ocov = weighted_sum(planes, c, var, covx, covl)
        rows_used = np.flatnonzero(np.nanmax(P, axis=1) > 0)
        if direct is not None and rowpas and rows_used.size:
            r50 = float(primary.get("FLUX_RADIUS", 2.0) or 2.0)
            f_in = aperture_fraction(direct, rowpas, rows_used.min() - center - 0.5, rows_used.max() - center + 0.5, r50=r50)
            if np.isfinite(f_in) and f_in > 0.3:
                apcorr, r_tot = 1.0 / f_in, total_radius(r50)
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
        f"Optimal: Horne (1986) weights over the full aperture; profile ({profile}) from {used}",
        "flux: total (contamination NOT removed); line_flux: continuum-filtered; contam: neighbour model in the same weights",
        "contam_err: 1-sigma systematic uncertainty of contam (decontaminated flux - contam has error fluxerr (+) contam_err)",
        "flux_cov: covariance with the next wavelength bin",
        f"APCORR_OPT = {apcorr:.4f}" if np.isfinite(apcorr) else "APCORR_OPT = nan",
        f"APCORR_R = {r_tot:.1f}" if np.isfinite(r_tot) else "APCORR_R = nan",
        "APCORR_OPT: 1 / the direct image's light fraction (within APCORR_R px) in the optimal profile's rows; total flux = "
        "optimal x APCORR_OPT / EE(lambda, APCORR_R), EE = grism PSF encircled energy (extract1d.psf_encircled_energy)",
        f"Produced with RomanXYZ {__version__}: Roman eXtraction by {run_user()}, {time.strftime('%Y-%m-%d')}",
        "-" * 70,
    ])
    if return_table:
        return table
    if output_path is None:
        output_path = spec2d_path.with_name(spec2d_path.name.replace("spec_2d", "spec_1d").replace(".fits", ".dat"))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ascii.write(table, output_path, format="commented_header", overwrite=True)
    return output_path


def read_1d_spectrum(path):
    """Read a RomanXYZ 1-D product into an astropy Table."""

    from astropy.io import ascii

    path = Path(path)
    if not path.exists():                    # 1-D run store (grism.extraction.storage: zarr) of the file's directory
        from .store import store_1d

        st = store_1d(path.parent)
        if st is not None and path.name in st:
            return st.read(path.name)
    return ascii.read(path, format="commented_header")


def _catalog_sigma(primary) -> float:
    """Gaussian cross-dispersion sigma from the catalog shape copied into the header (fallback 1 px)."""

    from .contamination import cross_sigma

    try:
        return float(cross_sigma(primary["A"], primary["B"], primary["THETA"]))
    except KeyError:
        return 1.0

"""Compact broad-line emitters (CBEs) at z < 4 -- type-1 AGN, quasars, little red and little blue dots (quick look).

    pixi run python scripts/quicklook_lrd.py <output_root>/<group> --veto [--out <group>/quicklook/cbe_raw.ecsv]
        [--tier1-out <group>/quicklook/lrd_raw.ecsv] [--broad <group>/quicklook/broad_line.ecsv] [--balmer decomp|floor]

Starts from the broad-line emitters (quicklook_candidates.py ``broad_line``: single-Gaussian intrinsic FWHM
1000-5000 km/s, S/N >= 15, contamination <= 0.2, observed EW 30-1500 A, line-shaped, on the trace, in both halves of
the exposures, not a zeroth order) and keeps, in order:

1. a broad Balmer line.  ``--balmer decomp`` (default): a broad + narrow decomposition of Halpha on the
   decontaminated 1-D spectrum (:func:`broad_narrow_fit`: narrow Halpha + [NII]6550,6585 (1:3.05, [NII]/Halpha free in
   0-1) + [SII]6718,6733, all unresolved at the source's line-spread function, a linear continuum, with and without a
   broad Halpha Gaussian of intrinsic FWHM 1000-10000 km/s) must need the broad component: chi2 drop >=
   ``--min-dchi2`` (25, errors rescaled by the reduced chi2 when > 1), broad intrinsic FWHM >= ``--min-fwhm-broad``
   (1200 km/s) and broad flux S/N >= ``--min-snr-broad`` (4).  On 148 compact narrow Halpha emitters (S/N >= 15,
   single-Gaussian FWHM < 600 km/s) none passes.  This replaces the old 2000 km/s floor (``--balmer floor``
   ``--min-fwhm-ha``): a narrow Halpha + [NII] blend fitted by one Gaussian reaches ~500-1700 km/s at z < 1 for
   [NII]/Halpha = 0.3-1, but < 200 km/s at z > 1.4, where G150 separates [NII]6585 from Halpha.  Hbeta anchors keep
   the broad-line list's >= 1000 km/s.  Below the redshift where Halpha enters the band (z < 0.59), HeI 10833 or
   Pabeta anchors need intrinsic FWHM >= ``--min-fwhm-broad`` (no decomposition: neither has a narrow blend at R~460;
   ``--no-nir-broad`` to skip);
2. compact: flux_radius <= ``--psf-factor`` (1.5) x the PSF r50 (median r50 of bright, star-like sources), or a
   point-like core (peak_frac >= ``--point-peak`` (0.75) x the median peak_frac of the star-like sources: an AGN on
   a resolved host);
3. round and unblended: b/a >= ``--min-axis-ratio`` (0.6) and no catalog neighbour within ``--blend-radius`` (1.5")
   brighter than the source's F146 + ``--blend-dmag`` (1.5): a neighbour's light along the dispersion broadens the line
   and its trace contaminates it (the clumpy or interacting systems the first contact sheet showed);
4. the line on the source's trace (``line_ontrace`` of the line search; ``--no-ontrace`` to skip) and as compact
   across the trace as the source (``line_width_ratio`` <= ``--max-width-ratio``, 1.5);
5. a real emission line: observed EW >= ``--min-ew`` (30 A; the broad-line list's own floor, so it removes nothing
   there) and a peak, not a continuum break (:func:`line_not_break`);
6. not a star: not saturated, not as concentrated as a saturated star (``peak_frac`` <= the 99th percentile of the
   star-like sources), and not on the stellar locus in F106-F158 vs F158-F184 (within 2 x its scatter, minimum 0.08
   mag) where those colours exist, unless the line search found a second line of the redshift (a partner other than
   the blended [NII]6585), which a star cannot have.

Tiers (column ``tier``; all rows are CBEs): "LRD-like" when the rest-optical slope is red (``beta_opt`` > 0: f_lambda
~ lambda^beta fitted to F106/F158/F184 with S/N >= 5, the band holding Halpha corrected for its EW) or the Balmer
decrement (broad Halpha/Hbeta, Hbeta in band at z >= 1.06; an undetected Hbeta is a lower limit only for Halpha S/N
>= 30) is >= 8, and neither contradicts; "LBD-like" when beta_opt <= 0 is measured and the decrement is not >= 8;
"CBE" (unclassified) otherwise.  ``beta_opt`` > 0 is F158 - F184 > 0.33.

Bright / known-quasar labels (rows kept): ``bright`` F146 < ``--bright-mag`` (17), ``desi_qso`` (<= 1" from a DESI DR1
quasar, external/qso/qso_field_crossmatch.ecsv), ``qso_like`` = either; with ``--veto`` ``class`` = "type-1 QSO-like"
for those, else "LRD candidate" / "LBD candidate" / "CBE candidate" after the tier.  ``desi_zmismatch``: matched to a
DESI quasar at another redshift (|dz|/(1+z) > 0.02), so the line identification is wrong (e.g. MgII taken for HeI).  Writes every CBE to ``--out``
and the LRD-like rows to ``--tier1-out``; prints the count after each step and, for each cut, the number that would
pass without it (the cut's leverage).
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.optimize import least_squares
from scipy.special import erf

from romanxyz.grism.line_search import best_per_source, ontrace_mask, read_1d_spectrum
from romanxyz.post.lines import instrumental_sigma_A
from romanxyz.products.emitters import equivalent_width
from romanxyz.products.science import intrinsic_fwhm_kms

HA, HB = 6564.61, 4862.69
NIR_BROAD = ("HeI10833", "Pabeta")   # broad-line anchors used where Halpha is out of the band
LAM_MIN_A = 10440.0                     # bluest line centre of the line search (A): Halpha enters at z = 0.59
N2R, N2B, S2A, S2B = 6585.27, 6549.86, 6718.29, 6732.67
C_KMS = 299792.458
#: Roman WFI filter edges (um) and pivots, for the Halpha correction of the band magnitudes
BANDS_ALL = {"f106": (0.927, 1.192, 1.060), "f158": (1.380, 1.774, 1.577), "f184": (1.683, 2.000, 1.842), "f213": (1.950, 2.300, 2.125)}
BANDS = {k: BANDS_ALL[k] for k in ("f106", "f158", "f184")}
RED = "f184"     # the red band of the colours / slope: F184, or F213 where the group has no F184 (set in main())


def line_flux(w, f, e, lam, half):
    m = (w > lam - half) & (w < lam + half) & np.isfinite(f) & np.isfinite(e)
    if m.sum() < 3:
        return np.nan, np.nan
    dw = np.median(np.diff(w))
    return float(np.sum(f[m]) * dw), float(np.sqrt(np.sum(e[m] ** 2)) * dw)


def line_not_break(w, tot, contam, err, center, fwhm):
    """``(passes, excess_sigma, excess_over_step)``: the decontaminated spectrum's peak (within +-0.5 FWHM) over the
    brighter side of the continuum (median 2-5 FWHM away on each side), against the jump between the sides."""

    f = tot - np.nan_to_num(contam)
    fw = max(float(fwhm), 30.0)
    core = np.abs(w - center) <= 0.5 * fw
    blue = (w < center - 2 * fw) & (w > center - 5 * fw) & np.isfinite(f)
    red = (w > center + 2 * fw) & (w < center + 5 * fw) & np.isfinite(f)
    if core.sum() < 2 or blue.sum() < 3 or red.sum() < 3:
        return False, np.nan, np.nan
    b, r = float(np.nanmedian(f[blue])), float(np.nanmedian(f[red]))
    peak = float(np.nanmean(f[core]))
    sig = float(np.sqrt(np.nanmean(err[core] ** 2) / core.sum() + (np.nanmedian(err[blue]) ** 2 / blue.sum())
                        + (np.nanmedian(err[red]) ** 2 / red.sum())))
    excess, step = peak - max(b, r), abs(r - b)
    es = excess / sig if sig > 0 else np.nan
    ratio = excess / step if step > 0 else np.inf
    return bool(np.isfinite(es) and es >= 3 and excess > step), es, ratio


def _gbin(w, dw, mu, sig, flux):
    """A Gaussian of total ``flux`` integrated over bins of width ``dw`` centred on ``w`` (per A)."""
    a, b = (w - dw / 2 - mu) / (np.sqrt(2) * sig), (w + dw / 2 - mu) / (np.sqrt(2) * sig)
    return flux * 0.5 * (erf(b) - erf(a)) / dw


def broad_narrow_fit(w, f, e, z, r50_pix, half_rest=150.0):
    """Broad + narrow decomposition of Halpha + [NII] (+ [SII]) within +-``half_rest`` A (rest) of Halpha.

    Narrow lines are unresolved (the G150 line-spread function with the source's extent, as in
    :func:`romanxyz.products.science.intrinsic_fwhm_kms`), [NII]6550 = [NII]6585 / 3.05, [NII]/Halpha in 0-1, one
    redshift shift (+-0.004(1+z)); the broad Halpha has intrinsic FWHM 1000-10000 km/s and may shift +-500 km/s.
    Returns a dict (chi2 drop with the broad component in units of the rescaled errors, broad FWHM / flux / S/N /
    flux fraction, [NII]/Halpha, and the data and both models for plots) or None with too few bins."""

    lam = HA * (1 + z)
    m = (np.abs(w - lam) < half_rest * (1 + z)) & np.isfinite(f) & np.isfinite(e) & (e > 0)
    if m.sum() < 12:
        return None
    w, f, e = w[m], f[m], e[m]
    dw = float(np.median(np.diff(w)))
    sn = float(instrumental_sigma_A(lam, 10.0, 2.0 * float(np.nan_to_num(r50_pix))))

    def model(p, broad):
        dz, an, rn2, as2, c0, c1 = p[:6]
        zz = z + dz
        y = c0 + c1 * (w - lam) / 100 + _gbin(w, dw, HA * (1 + zz), sn, an) + _gbin(w, dw, N2R * (1 + zz), sn, an * rn2) \
            + _gbin(w, dw, N2B * (1 + zz), sn, an * rn2 / 3.05) + _gbin(w, dw, S2A * (1 + zz), sn, as2) \
            + _gbin(w, dw, S2B * (1 + zz), sn, as2)
        if broad:
            ab, fwb, dzb = p[6:9]
            y = y + _gbin(w, dw, HA * (1 + zz + dzb), np.hypot(sn, HA * (1 + zz) * fwb / C_KMS / 2.3548), ab)
        return y

    side = np.abs(w - lam) > 80 * (1 + z)
    cont = float(np.nanmedian(f[side])) if side.any() else 0.0
    tot = max(float(np.nansum(f - cont) * dw), 1e-3)
    lo_n, hi_n = [-0.004 * (1 + z), 0, 0, 0, -np.inf, -np.inf], [0.004 * (1 + z), np.inf, 1.0, np.inf, np.inf, np.inf]
    rn = least_squares(lambda p: (f - model(p, False)) / e, [0.0, tot, 0.2, 0.05 * tot, cont, 0.0], bounds=(lo_n, hi_n))
    rb = None
    for fw0 in (1500.0, 2500.0, 4000.0):
        r = least_squares(lambda p: (f - model(p, True)) / e, [0.0, 0.4 * tot, 0.2, 0.05 * tot, cont, 0.0, 0.6 * tot, fw0, 0.0],
                          bounds=(lo_n + [0, 1000.0, -500 / C_KMS * (1 + z)], hi_n + [np.inf, 10000.0, 500 / C_KMS * (1 + z)]))
        rb = r if rb is None or r.cost < rb.cost else rb
    scale = max(2 * rb.cost / max(m.sum() - 9, 1), 1.0)
    try:
        sab = float(np.sqrt(np.linalg.pinv(rb.jac.T @ rb.jac)[6, 6] * scale))
    except np.linalg.LinAlgError:
        sab = np.nan
    p = rb.x
    return dict(dchi2=2 * (rn.cost - rb.cost) / scale, chi2_red=2 * rb.cost / max(m.sum() - 9, 1), fwhm_broad=float(p[7]),
                flux_broad=float(p[6]), snr_broad=float(p[6] / sab) if sab > 0 else np.nan,
                broad_frac=float(p[6] / (p[6] + p[1])) if p[6] + p[1] > 0 else np.nan, n2_ha=float(p[2]),
                w=w, f=f, e=e, model_broad=model(p, True), model_narrow=model(rn.x, False),
                broad_only=_gbin(w, dw, HA * (1 + z + p[0] + p[8]), np.hypot(sn, HA * (1 + z + p[0]) * p[7] / C_KMS / 2.3548), p[6]))


def beta_opt(c, z, ew_obs):
    """``(beta, n_bands)``: slope of f_lambda ~ lambda^beta through the F106/F158/F184 magnitudes with S/N >= 5, the band
    holding Halpha brightened by its observed EW removed (-2.5 log(1 + EW / band width)); NaN with < 2 bands."""

    lam_ha = HA * (1 + z) / 1e4
    x, y = [], []
    for b, (lo, hi, piv) in BANDS.items():
        mag, snr = float(c[f"mag_{b}"]), float(c[f"snr_{b}"])
        if not (np.isfinite(mag) and snr >= 5):
            continue
        if lo < lam_ha < hi and np.isfinite(ew_obs):
            mag += 2.5 * np.log10(1 + ew_obs / ((hi - lo) * 1e4))
        x.append(np.log10(piv))
        y.append(mag)
    if len(x) < 2:
        return np.nan, len(x)
    slope = np.polyfit(x, y, 1)[0]          # m = -2.5 (beta + 2) log(lambda) + const
    return float(-slope / 2.5 - 2.0), len(x)


def stellar_locus(cat, stars):
    """Running median (and robust scatter) of F158-F184 against F106-F158 for the star-like sources."""

    x = np.asarray(cat["mag_f106"], float) - np.asarray(cat["mag_f158"], float)
    y = np.asarray(cat["mag_f158"], float) - np.asarray(cat[f"mag_{RED}"], float)
    ok = stars & np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    edges = np.arange(np.percentile(x, 1), np.percentile(x, 99) + 0.1, 0.1)
    cen, med, scat = [], [], []
    for lo in edges[:-1]:
        m = (x >= lo) & (x < lo + 0.1)
        if m.sum() >= 5:
            cen.append(lo + 0.05)
            med.append(np.median(y[m]))
            scat.append(1.4826 * np.median(np.abs(y[m] - np.median(y[m]))))
    return np.array(cen), np.array(med), np.array(scat), int(ok.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="every CBE (default <group>/quicklook/cbe_raw.ecsv)")
    ap.add_argument("--tier1-out", type=Path, default=None, help="the LRD-like rows (e.g. <group>/quicklook/lrd_raw.ecsv)")
    ap.add_argument("--broad", type=Path, default=None, help="broad-line list (default <group>/quicklook/broad_line.ecsv)")
    ap.add_argument("--qso", type=Path, default=None,
                    help="DESI quasar crossmatch (default <group>/external/qso/qso_field_crossmatch.ecsv)")
    ap.add_argument("--bright-mag", type=float, default=17.0, help="F146 brighter than this: type-1 QSO-like")
    ap.add_argument("--balmer", choices=["decomp", "floor"], default="decomp")
    ap.add_argument("--min-dchi2", type=float, default=25.0)
    ap.add_argument("--min-fwhm-broad", type=float, default=1200.0)
    ap.add_argument("--min-snr-broad", type=float, default=4.0)
    ap.add_argument("--min-fwhm-ha", type=float, default=2000.0, help="--balmer floor only")
    ap.add_argument("--no-nir-broad", action="store_true", help="drop the HeI 10833 / Pabeta route at z < 0.59")
    ap.add_argument("--psf-factor", type=float, default=1.5)
    ap.add_argument("--point-peak", type=float, default=0.75, help="x the stars' median peak_frac (0 to disable)")
    ap.add_argument("--min-axis-ratio", type=float, default=0.6)
    ap.add_argument("--blend-radius", type=float, default=1.5, help="arcsec")
    ap.add_argument("--blend-dmag", type=float, default=1.5)
    ap.add_argument("--min-ew", type=float, default=30.0)
    ap.add_argument("--no-ontrace", action="store_true")
    ap.add_argument("--max-width-ratio", type=float, default=1.5)
    ap.add_argument("--veto", action="store_true", help="set class = 'type-1 QSO-like' for bright / DESI-quasar rows")
    a = ap.parse_args()
    G = a.group
    out = a.out or G / "quicklook/cbe_raw.ecsv"
    cat = Table.read(G / "imaging/catalogs/direct_catalog.ecsv", format="ascii.ecsv")
    global BANDS, RED
    RED = "f184" if "mag_f184" in cat.colnames else "f213"
    BANDS = {k: BANDS_ALL[k] for k in ("f106", "f158", RED) if f"mag_{k}" in cat.colnames}
    crow = {int(r["ID"]): r for r in cat}
    m = np.asarray(cat["mag_ab"], float); r50 = np.asarray(cat["flux_radius"], float); pk = np.asarray(cat["peak_frac"], float)
    stars = (m > 18) & (m < 21) & (pk > np.nanpercentile(pk[(m > 18) & (m < 21)], 90))
    psf_r50 = float(np.nanmedian(r50[stars]))
    pk_max = float(np.nanpercentile(pk[stars], 99))
    pk_point = a.point_peak * float(np.nanmedian(pk[stars])) if a.point_peak > 0 else np.inf
    lx, ly, ls, n_star = stellar_locus(cat, stars & (r50 <= 1.2 * psf_r50))
    from scipy.spatial import cKDTree
    ra, de = np.asarray(cat["RA"], float), np.asarray(cat["DEC"], float)
    xy = np.c_[(ra - ra.mean()) * np.cos(np.deg2rad(de.mean())) * 3600, (de - de.mean()) * 3600]
    tree, row_of = cKDTree(xy), {int(i): k for k, i in enumerate(cat["ID"])}

    bl = Table.read(a.broad or G / "quicklook/broad_line.ecsv", format="ascii.ecsv")
    if "fwhm_kms" not in bl.colnames:
        bl["fwhm_kms"] = intrinsic_fwhm_kms(bl["fwhm_A"], bl["center_A"], np.nan_to_num(np.asarray(bl["flux_radius"], float)))
    lc = best_per_source(Table.read(G / "grism/line_search/line_candidates.ecsv", format="ascii.ecsv"))
    best = {int(r["ID"]): r for r in lc}
    on = dict(zip((int(i) for i in lc["ID"]), ontrace_mask(lc, not a.no_ontrace)))
    wr = dict(zip((int(i) for i in lc["ID"]), np.asarray(lc["line_width_ratio"], float))) if "line_width_ratio" in lc.colnames else {}

    # every quantity for every broad-line source, then the cuts as masks (funnel in order + leverage of each cut)
    rows, cuts = [], []
    for r in bl:
        sid = int(r["ID"]); c = crow[sid]; b = best[sid]
        w, lf, le, tot, con, _ = read_1d_spectrum(G / "grism/extract1d" / str(b["file"]))
        z, cen, fwA, anc = float(r["z"]), float(r["center_A"]), float(r["fwhm_A"]), str(r["anchor"])
        fwk = float(np.nan_to_num(r["fwhm_kms"]))
        bn = broad_narrow_fit(w, tot - np.nan_to_num(con), le, z, float(c["flux_radius"])) if anc == "Halpha" else None
        if anc == "Hbeta":
            balmer = True
        elif anc in NIR_BROAD and not a.no_nir_broad and HA * (1 + z) < LAM_MIN_A:
            balmer = fwk >= a.min_fwhm_broad       # HeI 10833 / Pabeta at z < 0.59 (Halpha out of the band)
        elif anc != "Halpha":
            balmer = False
        elif a.balmer == "floor":
            balmer = fwk >= a.min_fwhm_ha
        else:
            balmer = bn is not None and bn["dchi2"] >= a.min_dchi2 and bn["fwhm_broad"] >= a.min_fwhm_broad \
                and np.nan_to_num(bn["snr_broad"]) >= a.min_snr_broad
        r50s, pks = float(c["flux_radius"]), float(c["peak_frac"])
        compact = r50s <= a.psf_factor * psf_r50 or pks >= pk_point
        k0 = row_of[sid]
        nbr = [j for j in tree.query_ball_point(xy[k0], a.blend_radius) if j != k0 and m[j] < float(c["mag_ab"]) + a.blend_dmag]
        q = float(c["b"]) / float(c["a"]) if float(c["a"]) > 0 else np.nan
        unblended = bool(np.nan_to_num(q) >= a.min_axis_ratio and not nbr)
        ontr = bool(on.get(sid, False)) and not wr.get(sid, 0.0) > a.max_width_ratio
        ew = float(r["ew_obs_A"]) if "ew_obs_A" in bl.colnames else float(equivalent_width(G, b))
        ew_ok = bool(np.isfinite(ew) and ew >= a.min_ew)
        real, es, _ = line_not_break(w, tot, con, le, cen, fwA)
        x = float(c["mag_f106"]) - float(c["mag_f158"]); y = float(c["mag_f158"]) - float(c[f"mag_{RED}"])
        dstar = np.nan
        if np.isfinite(x) and np.isfinite(y) and lx.size and lx.min() - 0.05 <= x <= lx.max() + 0.05:
            k = int(np.argmin(np.abs(lx - x)))
            dstar = abs(y - ly[k]) / max(ls[k], 0.04)
        partners = [p for p in str(b["partners"]).split(",") if p and p != "[NII]6585"]
        stellar = bool(c["saturated"]) or pks > pk_max or (np.isfinite(dstar) and dstar < 2.0 and not partners)
        cuts.append((balmer, compact, unblended, ontr, ew_ok, real, not stellar))
        # Balmer decrement (broad Halpha / Hbeta) and the rest-optical slope
        half = max(1.2 * fwA, 40.0)
        fa, _ = line_flux(w, lf, le, HA * (1 + z), half)
        dec, dec_note = np.nan, "Hbeta out of band"
        if HB * (1 + z) > 10000 and anc == "Halpha":
            fb, eb = line_flux(w, lf, le, HB * (1 + z), half * HB / HA)
            if np.isfinite(fb) and fb > 2 * eb:
                dec, dec_note = fa / fb, f"Ha/Hb {fa / fb:.1f}"
            elif np.isfinite(eb) and eb > 0 and float(r["snr"]) >= 30:
                dec, dec_note = fa / (2 * eb), f"Ha/Hb > {fa / (2 * eb):.1f} (Hb undetected)"
            else:
                dec_note = "Hb undetected, Halpha too faint for a useful limit"
        elif anc == "Hbeta":
            dec_note = "Hbeta anchor (Halpha out of band)"
        beta, nb = beta_opt(c, z if anc == "Halpha" else np.nan, ew)
        red = np.isfinite(beta) and beta > 0
        hi_dec = np.isfinite(dec) and dec >= 8
        low_dec = np.isfinite(dec) and dec < 8 and not dec_note.startswith("Ha/Hb >")     # measured, not a lower limit
        if (red and not low_dec) or (hi_dec and not (np.isfinite(beta) and beta <= 0)):
            tier = "LRD-like"
        elif np.isfinite(beta) and beta <= 0 and not hi_dec:
            tier = "LBD-like"
        else:
            tier = "CBE"
        fwb = bn["fwhm_broad"] if bn else np.nan
        why = (f"{tier}: broad {anc} " + (f"(broad comp. FWHM {fwb:.0f} km/s, dchi2 {bn['dchi2']:.0f}, [NII]/Ha {bn['n2_ha']:.2f}; "
                                          if bn else "(") + f"1-Gauss FWHM {fwk:.0f} km/s), EW_obs {ew:.0f} A, "
               f"r50 {r50s:.2f} px (PSF {psf_r50:.2f}), peak_frac {pks:.2f}, b/a {q:.2f}; {dec_note}; beta_opt "
               + (f"{beta:+.2f} ({nb} bands)" if np.isfinite(beta) else "n/a"))
        rows.append((sid, z, anc, float(r["snr"]), why, float(r["contam_frac"]), float(c["mag_ab"]), r50s, fwk, fwb,
                     bn["dchi2"] if bn else np.nan, bn["snr_broad"] if bn else np.nan, bn["broad_frac"] if bn else np.nan,
                     bn["n2_ha"] if bn else np.nan, dec, y, x, beta, ew, es, dstar, pks, tier))
    cols = ["ID", "z", "anchor", "snr", "why", "contam_frac", "mag_ab", "flux_radius", "fwhm_kms", "fwhm_broad_kms",
            "broad_dchi2", "broad_snr", "broad_frac", "n2_ha", "balmer_decrement", "f158_f184", "f106_f158", "beta_opt",
            "ew_obs_A", "line_excess_sigma", "star_locus_dist", "peak_frac", "tier"]
    allt = Table(rows=rows, names=cols, dtype=[int, float, str, float, str] + [float] * 17 + [str])
    K = np.array(cuts, bool).reshape(-1, 7)
    names = [("broad Balmer line (" + (f"Halpha broad component: dchi2 >= {a.min_dchi2:g}, FWHM >= {a.min_fwhm_broad:g} km/s, "
                                       f"S/N >= {a.min_snr_broad:g}" if a.balmer == "decomp" else f"Halpha >= {a.min_fwhm_ha:g} km/s")
              + "; or Hbeta)"),
             f"compact (r50 <= {a.psf_factor:g} x PSF r50 {psf_r50:.2f} px, or peak_frac >= {pk_point:.2f})",
             f"round and unblended (b/a >= {a.min_axis_ratio:g}; no neighbour within {a.blend_radius:g}\" brighter than F146 + {a.blend_dmag:g})",
             f"line on the trace and compact across it (width ratio <= {a.max_width_ratio:g})",
             f"EW_obs >= {a.min_ew:g} A", "a line, not a continuum break", "not a star (saturation, peak_frac, stellar locus)"]
    steps, keep = [("broad-line emitters", len(bl))], np.ones(len(bl), bool)
    for j, nm in enumerate(names):
        keep &= K[:, j]
        steps.append((nm, int(keep.sum())))
    lever = [(nm, int(np.all(np.delete(K, j, axis=1), axis=1).sum())) for j, nm in enumerate(names)]
    t = allt[keep]
    allt["passes"] = keep
    for j, key in enumerate(["cut_balmer", "cut_compact", "cut_unblended", "cut_ontrace", "cut_ew", "cut_line", "cut_notstar"]):
        allt[key] = K[:, j]
    qpath = a.qso or G / "external/qso/qso_field_crossmatch.ecsv"
    qz = {}
    if qpath.exists():
        q = Table.read(qpath, format="ascii.ecsv")
        for i, s_, zq in zip(q["roman_ID"], q["roman_sep_arcsec"], q["Z"]):
            if int(i) >= 0 and float(s_) <= 1.0:
                qz[int(i)] = float(zq)
    else:
        print(f"no quasar crossmatch at {qpath}: DESI veto skipped")
    t["bright"] = np.asarray(t["mag_ab"], float) < a.bright_mag
    t["desi_qso"] = np.array([int(i) in qz for i in t["ID"]], bool)
    t["desi_z"] = np.array([qz.get(int(i), np.nan) for i in t["ID"]], float)
    t["desi_zmismatch"] = t["desi_qso"] & (np.abs(t["desi_z"] - np.asarray(t["z"], float)) / (1 + np.asarray(t["z"], float)) > 0.02)
    t["qso_like"] = t["bright"] | t["desi_qso"]
    lab = {"LRD-like": "LRD candidate", "LBD-like": "LBD candidate", "CBE": "CBE candidate"}
    t["class"] = np.where(t["qso_like"] & a.veto, "type-1 QSO-like", [lab[s] for s in t["tier"]])
    t.sort(["tier", "snr"])
    t.meta.update({"psf_r50_pix": psf_r50, "star_peak_frac_max": pk_max, "point_peak_frac": pk_point,
                   "stellar_locus_stars": n_star, "steps": [f"{k}: {n}" for k, n in steps],
                   "without_cut": [f"{k}: {n}" for k, n in lever],
                   "veto": {"applied": bool(a.veto), "bright_mag": a.bright_mag, "qso_crossmatch": str(qpath)}})
    t.write(out, format="ascii.ecsv", overwrite=True)
    allt.meta.update(t.meta)
    allt.write(out.with_name(out.stem + "_funnel.ecsv"), format="ascii.ecsv", overwrite=True)
    if a.tier1_out:
        t[np.asarray(t["tier"]) == "LRD-like"].write(a.tier1_out, format="ascii.ecsv", overwrite=True)
    print("funnel: " + "; ".join(f"{k}: {n}" for k, n in steps))
    print("passing without each cut: " + "; ".join(f"{k}: {n}" for k, n in lever))
    for tier in ("LRD-like", "LBD-like", "CBE"):
        mm = np.asarray(t["tier"]) == tier
        print(f"{tier}: {int(mm.sum())}; QSO-like {int(np.sum(t['qso_like'][mm]))} (bright < {a.bright_mag:g}: "
              f"{int(np.sum(t['bright'][mm]))}, DESI quasar: {int(np.sum(t['desi_qso'][mm]))}); after veto: "
              f"{int(np.sum(mm & ~t['qso_like']))}")


if __name__ == "__main__":
    main()

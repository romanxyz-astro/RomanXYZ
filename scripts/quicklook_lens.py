"""Galaxy-scale strong-lens candidates (quick look): bright galaxies with close companions or residual arcs, and a
background emission line in the grism.

    pixi run python scripts/quicklook_lens.py <output_root>/<group> [--out <group>/quicklook/lens_raw.ecsv]
        [--max-mag 23] [--rmin 0.5] [--rmax 1.5] [--max-residual 2500] [--reuse]

Deflectors: direct-catalog sources with F146 < ``--max-mag`` (23) and >= ``--min-mag`` (16), resolved (1.5 x the PSF
r50 <= flux_radius <= ``--max-r50``, 8 px: larger ones are mostly nearby spirals), repeat-confirmed, with a sane Kron
magnitude (kron_flux / segment_flux <= ``--max-kron-seg``, 3: about a quarter of the F146 < 23 catalog entries have an
inflated Kron aperture that includes neighbours, so mag_ab is ~1.4 mag too bright), not saturated, not
star-like (peak_frac above the stars' 99th percentile), not within ``--sat-radius`` (8") of a saturated source or
``--halo-radius`` (20") of one brighter than F146 = ``--halo-mag`` (15) (spikes, ghosts and halos make false companions
and residuals).  Einstein radii of galaxy-scale lenses are mostly 0.5-1.5" (Euclid DR1: theta_E = 0.85 +0.44 -0.24"),
so companions are repeat-confirmed catalog sources fainter than the deflector at ``--rmin``-``--rmax`` (0.5-1.5").

Evidence, each a column:

* imaging (companions >= ``--comp-dmag``, 1 mag, fainter) -- ``n_comp`` (all fainter companions); ``counter_image``:
  two on opposite sides (position angles > 120 deg apart, radii within a factor 1.6, F106-F158 within 0.3 mag where
  measured) -- the multiple-image configuration; ``comp_bluer``: one bluer than the deflector in F106-F158 or F158-F184
  by > 0.3 mag (lensed sources are star-forming, deflectors red); ``comp_same_colour``: two with F106-F158 within 0.2;
  ``red_deflector``: F106-F158 in the reddest quartile of the deflectors;
* residual arcs (the ``--max-residual`` best candidates with a companion, and every grism-flagged one): F146 mosaic
  within 3", minus a sky plane and a smooth model of the deflector (the median in elliptical annuli of its second
  moments), brighter neighbours masked; the largest significant piece (3x3-smoothed residual > 3 sigma of the weight
  map) at 0.5-1.6": ``arc_snr``, ``arc_tan`` (tangential / radial extent), ``arc_asym`` (share of its flux absent at the
  point-symmetric position: spiral arms and bars are point-symmetric) and ``arc_frac`` (its flux over the deflector's
  within 1"); an arc is arc_snr >= 5, arc_tan >= 2.5, arc_asym >= 0.6, arc_frac <= 0.5;
* grism (as SLACS / BELLS, where a background galaxy's lines appear in the deflector's fibre) -- with a secure
  deflector redshift (post line-ID p_best >= ``--min-pbest``, 0.8), ``bg_line``: a clean candidate line (S/N >= 8, on
  the trace, contamination <= 0.3, no contamination edge, zeroth order or scattered light) that neither the deflector
  redshift, its second solution, nor any candidate redshift that also explains a deflector line accounts for, readable
  at z > z_defl + 0.05(1+z); ``spec_bg`` when that reading has a strong partner line (not [NII], [SII], [OIII]4960,
  Hgamma, [NeIII]), or a companion has a secure redshift above the deflector's by > 0.1(1+z) (``comp_z_higher``);
  ``line_in_red``: a red deflector with a clean line; ``same_z``: a companion at the deflector's redshift (a physical
  pair, or one line seen in both overlapping spectra).

Score: 2 spec_bg (0.5 for bg_line alone), 1 counter_image, 1 comp_bluer, 1.5 arc, 0.5 each comp_same_colour,
red_deflector, line_in_red, 0.25 per companion (up to 2), -1 same_z.  Listed: score >= ``--min-score`` (1.5) with an
imaging sign (a companion or an arc) on clean sky (full coverage, and the clipped scatter of the cut-out beyond 2.2" at
most ``--max-sky-ratio`` (1.1) x the weight-map noise: streaks, ghosts, halos), best first; grade A spec_bg and an imaging sign beyond a companion, B two such
signs (or spec_bg with a companion), C otherwise.  Grades rank candidates for visual inspection; they are not
confirmations.  ``--reuse`` takes the residual metrics of a previous ``<out>_all.ecsv`` (all deflectors).
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.ndimage import label, uniform_filter
from scipy.spatial import cKDTree

from romanxyz.grism.line_search import LINES

EXTRA = {"HeI10830": 10833.2, "Pagamma": 10941.1, "Pabeta": 12821.6, "[SIII]9071": 9071.1, "[SIII]9533": 9533.2,
         "HeI5877": 5877.2, "[OI]6302": 6302.0, "MgII": 2799.1, "Hdelta": 4102.9}
ALL_LINES = np.array(sorted(list(LINES.values()) + list(EXTRA.values())))


def clean_lines(lc):
    ok = (np.asarray(lc["snr"], float) >= 5) & (np.nan_to_num(np.asarray(lc["contam_frac"], float), nan=1.0) <= 0.3)
    for col, bad in (("line_ontrace", False), ("contam_edge", True), ("order0", True), ("scattered_light", True)):
        if col in lc.colnames:
            ok &= np.asarray(lc[col], bool) != bad
    return lc[ok]


def strong_partners(r):
    """Partner lines of a candidate that are not blended with or weak relative to its anchor."""
    weak = {"[NII]6585", "[SII]6718", "[SII]6733", "[OIII]4960", "Hgamma", "[NeIII]3870", ""}
    return [p for p in str(r["partners"]).split(",") if p not in weak]


def explained(center, fwhm, z, tol=40.0):
    return bool(np.any(np.abs(ALL_LINES * (1 + z) - center) < max(tol, 0.6 * fwhm)))


def residual_arc(mos, ra, dec, pix, size=6.0, rin=0.5, rout=1.6, mask_xyr=()):
    """``(arc_snr, arc_tan, arc_asym, arc_frac)`` of the largest significant piece of the F146 residual at
    ``rin``-``rout`` after an elliptical-annulus median model of the deflector: its S/N (noise from the mosaic weight),
    tangential / radial extent, the fraction of its flux not matched at the point-symmetric position (spiral arms and
    bars are point-symmetric, single arcs are not) and its flux over the deflector's within 1".  ``mask_xyr``: (dx, dy,
    radius) in pixels (x to the west, y north) of brighter neighbours whose light is excluded.  NaNs off the mosaic or
    with uncovered pixels.
    Also returns (image, model, mask of the piece) for plots."""

    nan4 = (np.nan,) * 5
    half = int(round(size / 2 / pix))
    img, _ = mos.northup("F146", ra, dec, half=half)
    af, w_, _ = mos._get("F146")
    x0, y0 = (int(round(float(v))) for v in w_.world_to_pixel_values(ra, dec))
    try:
        wt = np.asarray(af["weight"][y0 - half:y0 + half + 1, x0 - half:x0 + half + 1], float)
    except Exception:  # noqa: BLE001
        wt = None
    if not np.isfinite(img).all() or wt is None or wt.shape != img.shape or not (wt > 0).all():
        return (*nan4, img, None, None)
    img = np.nan_to_num(img)
    n = img.shape[0]
    yy, xx = np.mgrid[:n, :n] - half
    r = np.hypot(xx, yy) * pix
    out_ = r > 2.2                                       # remove a sky plane (gradients near bright sources / edges)
    for _ in range(3):
        A = np.c_[np.ones(out_.sum()), xx[out_], yy[out_]]
        cf, *_ = np.linalg.lstsq(A, img[out_], rcond=None)
        rsd = img[out_] - A @ cf
        keep = np.abs(rsd) < 3 * 1.4826 * np.median(np.abs(rsd))
        sel = np.zeros_like(out_); idx = np.flatnonzero(out_)[keep]; sel.flat[idx] = True; out_ = sel
    img = img - (cf[0] + cf[1] * xx + cf[2] * yy)
    # sky structure: robust scatter of the clipped outer pixels over the weight-map noise (streaks, ghosts, halos, edges)
    sky = float(1.4826 * np.median(np.abs(rsd[keep] - np.median(rsd[keep]))) / np.median(1 / np.sqrt(wt[wt > 0])))
    w = np.clip(img, 0, None) * (r < 1.0)
    s = w.sum()
    if s <= 0:
        return (*nan4, img, None, None)
    cx, cy = (w * xx).sum() / s, (w * yy).sum() / s
    dx, dy = xx - cx, yy - cy
    mxx, myy, mxy = (w * dx * dx).sum() / s, (w * dy * dy).sum() / s, (w * dx * dy).sum() / s
    tr, det = mxx + myy, mxx * myy - mxy**2
    disc = np.sqrt(max(tr**2 / 4 - det, 0))
    q, pa = np.sqrt(max(tr / 2 - disc, 1e-6) / (tr / 2 + disc)), 0.5 * np.arctan2(2 * mxy, mxx - myy)
    u = dx * np.cos(pa) + dy * np.sin(pa); v = -dx * np.sin(pa) + dy * np.cos(pa)
    rb = np.floor(np.sqrt(u**2 + (v / max(q, 0.3)) ** 2)).astype(int)
    med = np.array([np.median(img[rb == k]) if np.any(rb == k) else 0.0 for k in range(rb.max() + 1)])
    model = med[rb]
    res = img - model
    sig = np.where(wt > 0, 1 / np.sqrt(np.clip(wt, 1e-30, None)), np.inf)
    sm, sig_sm = uniform_filter(res, 3), np.sqrt(uniform_filter(sig**2, 3) / 9)
    rr_ = np.hypot(dx, dy) * pix
    nmask = np.zeros(img.shape, bool)
    for mx, my, mr in mask_xyr:
        nmask |= np.hypot(xx - mx, yy - my) <= mr
    sigm = (rr_ >= rin) & (rr_ <= rout) & (sm > 3 * sig_sm) & ~nmask
    lab, nl = label(sigm)
    if nl == 0:
        return (0.0, 0.0, 0.0, 0.0, sky, img, model, None)
    sizes = np.bincount(lab.ravel())[1:]
    big = lab == (np.argmax(sizes) + 1)
    if big.sum() < 6 or np.median(np.hypot(dx, dy)[big]) * pix < rin + 0.1:      # PSF-mismatch residual at the core
        return (0.0, 0.0, 0.0, 0.0, sky, img, model, big)
    snr = float(res[big].sum() / np.sqrt((sig[big] ** 2).sum()))
    phi = np.arctan2(dy, dx)[big]
    pp = np.sort(np.mod(phi - np.median(phi) + np.pi, 2 * np.pi))
    tan = float((np.ptp(pp) * np.median(rr_[big]) + pix) / (np.ptp(rr_[big]) + pix))
    ys, xs = np.nonzero(big)
    ry, rx = np.clip(np.round(2 * (cy + half) - ys).astype(int), 0, n - 1), np.clip(np.round(2 * (cx + half) - xs).astype(int), 0, n - 1)
    asym = float(np.clip(1 - np.clip(sm[ry, rx], 0, None).sum() / max(np.clip(sm[ys, xs], 0, None).sum(), 1e-12), 0, 1))
    return (snr, tan, asym, float(res[big].sum() / s), sky, img, model, big)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-mag", type=float, default=23.0)
    ap.add_argument("--min-mag", type=float, default=16.0)
    ap.add_argument("--rmin", type=float, default=0.5)
    ap.add_argument("--rmax", type=float, default=1.5)
    ap.add_argument("--sat-radius", type=float, default=8.0)
    ap.add_argument("--halo-mag", type=float, default=15.0)
    ap.add_argument("--max-r50", type=float, default=8.0, help="px; larger deflectors are mostly nearby spirals")
    ap.add_argument("--max-kron-seg", type=float, default=3.0, help="Kron / segment flux: larger means an inflated Kron magnitude")
    ap.add_argument("--halo-radius", type=float, default=20.0)
    ap.add_argument("--comp-dmag", type=float, default=1.0, help="imaging signs use companions this much fainter")
    ap.add_argument("--max-residual", type=int, default=2500)
    ap.add_argument("--min-score", type=float, default=1.5)
    ap.add_argument("--max-sky-ratio", type=float, default=1.1, help="the weight map overestimates the noise: median ratio ~0.77")
    ap.add_argument("--min-pbest", type=float, default=0.8, help="line-ID posterior of a secure deflector redshift")
    ap.add_argument("--reuse", action="store_true", help="reuse the residual metrics of a previous <out>_all.ecsv")
    a = ap.parse_args()
    G = a.group
    out = a.out or G / "quicklook/lens_raw.ecsv"
    cat = Table.read(G / "imaging/catalogs/direct_catalog.ecsv", format="ascii.ecsv")
    m = np.asarray(cat["mag_ab"], float); r50 = np.asarray(cat["flux_radius"], float); pk = np.asarray(cat["peak_frac"], float)
    sat = np.asarray(cat["saturated"], bool)
    c1 = np.asarray(cat["mag_f106"], float) - np.asarray(cat["mag_f158"], float)
    red = "f184" if "mag_f184" in cat.colnames else "f213"          # F213 where the group has no F184
    c2 = np.asarray(cat["mag_f158"], float) - np.asarray(cat[f"mag_{red}"], float)
    stars = (m > 18) & (m < 21) & (pk > np.nanpercentile(pk[(m > 18) & (m < 21)], 90))
    psf_r50, pk_max = float(np.nanmedian(r50[stars])), float(np.nanpercentile(pk[stars], 99))
    ra, de = np.asarray(cat["RA"], float), np.asarray(cat["DEC"], float)
    xy = np.c_[(ra - ra.mean()) * np.cos(np.deg2rad(de.mean())) * 3600, (de - de.mean()) * 3600]
    tree = cKDTree(xy)
    near_sat = np.zeros(len(cat), bool)
    for lst in tree.query_ball_point(xy[sat], a.sat_radius):
        near_sat[lst] = True
    for lst in tree.query_ball_point(xy[m < a.halo_mag], a.halo_radius):     # halos and ghosts of the brightest stars
        near_sat[lst] = True
    rc = np.asarray(cat["repeat_confirmed"], bool)       # detected in several exposures: not a noise peak or an artefact
    # mag_ab is a Kron magnitude; for ~27% of F146 < 23 sources the Kron aperture is inflated (kron_flux >> segment_flux,
    # mag_f158 ~1.4 mag fainter): such a "bright galaxy" is a faint source with its neighbours' light
    ks = np.asarray(cat["kron_flux"], float) / np.asarray(cat["segment_flux"], float)
    kron_ok = np.nan_to_num(ks, nan=99.0) <= a.max_kron_seg
    defl = (m < a.max_mag) & (m >= a.min_mag) & (r50 >= 1.5 * psf_r50) & (r50 <= a.max_r50) & ~sat & ~near_sat & (pk <= pk_max) & rc \
        & kron_ok
    steps = [(f"F146 < {a.max_mag:g}", int((m < a.max_mag).sum())),
             (f"resolved (1.5 x PSF <= r50 <= {a.max_r50:g} px), F146 >= {a.min_mag:g}, repeat-confirmed, Kron/segment flux <= {a.max_kron_seg:g}, not saturated, star-like, within {a.sat_radius:g}\" of a "
              f"saturated source or {a.halo_radius:g}\" of one with F146 < {a.halo_mag:g}",
              int(defl.sum()))]
    red_cut = float(np.nanpercentile(c1[defl], 75))

    lc_all = Table.read(G / "grism/line_search/line_candidates.ecsv", format="ascii.ecsv")
    cl = clean_lines(lc_all)
    byid = {}
    for r in cl:
        byid.setdefault(int(r["ID"]), []).append(r)
    rank1 = {i: min(v, key=lambda x: int(x["rank"])) for i, v in byid.items()}
    zconf = {i: float(r["z"]) for i, r in rank1.items() if int(r["rank"]) == 1}
    lc_by_id = {}
    for r in lc_all:
        lc_by_id.setdefault(int(r["ID"]), []).append(r)
    post = {}
    pt = Table.read(G / "post/redshifts_lineid.ecsv", format="ascii.ecsv")
    for r in pt:
        post[int(r["ID"])] = (float(r["z"]), float(np.nan_to_num(r["p_best"])), float(r["z_second"]) if r["z_second"] is not None else np.nan)

    rows = []
    for k in np.where(defl)[0]:
        lst = tree.query_ball_point(xy[k], a.rmax)
        comps = [j for j in lst if j != k and m[j] > m[k] and rc[j] and a.rmin <= np.hypot(*(xy[j] - xy[k])) <= a.rmax]
        sid = int(cat["ID"][k])
        # grism
        zl = zconf.get(sid, np.nan)
        bg, secure, zbg, note = False, False, np.nan, ""
        mine = byid.get(sid, [])
        pz = post.get(sid)
        if mine and pz is not None and pz[1] >= a.min_pbest:
            zl = pz[0]                                    # a secure deflector redshift (line-ID posterior)
            allc = lc_by_id.get(sid, [])
            zs = [float(x["z"]) for x in allc]
            own = [x for x in allc if explained(float(x["center_A"]), float(x["fwhm_A"]), zl)]
            for r in mine:
                c1_ = float(r["center_A"])
                if float(r["snr"]) < 8 or explained(c1_, float(r["fwhm_A"]), zl) or \
                        (np.isfinite(pz[2]) and explained(c1_, float(r["fwhm_A"]), pz[2])):
                    continue
                # one redshift of any candidate explaining this peak and a line of the deflector -> a mis-ID, not two galaxies
                if any(explained(c1_, float(r["fwhm_A"]), zz) and any(explained(float(o["center_A"]), float(o["fwhm_A"]), zz) for o in own)
                       for zz in zs):
                    continue
                alt = [x for x in allc if abs(float(x["center_A"]) - c1_) < 30 and float(x["z"]) > zl + 0.05 * (1 + zl)]
                if not alt:
                    continue
                hz = max(alt, key=lambda x: (len(strong_partners(x)), float(x["z"])))
                bg, zbg = True, float(hz["z"])
                secure = len(strong_partners(hz)) >= 1
                note = (f"line at {c1_:.0f} A (S/N {float(r['snr']):.0f}) not explained by the deflector z={zl:.3f} (p {pz[1]:.2f}); "
                        f"as {hz['anchor']} at z={zbg:.3f} with {hz['partners']}")
                if secure:
                    break
        same_z, comp_hi = False, False
        for j in comps:
            pj = post.get(int(cat["ID"][j]))
            zc = pj[0] if pj is not None and pj[1] >= a.min_pbest else np.nan
            if np.isfinite(zc) and np.isfinite(zl):
                if abs(zc - zl) < 0.01 * (1 + zl):
                    same_z = True
                elif zc > zl + 0.1 * (1 + zl) and pz is not None and pz[1] >= a.min_pbest:
                    comp_hi = True
                    note += f"{'; ' if note else ''}companion {int(cat['ID'][j])} z={zc:.3f} > deflector z={zl:.3f}"
                    zbg = np.nanmax([zbg, zc])
        line_red = bool(mine) and np.isfinite(c1[k]) and c1[k] >= red_cut
        # imaging configuration
        counter = bluer = samecol = False
        pas = [(np.arctan2(*(xy[j] - xy[k])[::-1]), np.hypot(*(xy[j] - xy[k])), j) for j in comps if m[j] >= m[k] + a.comp_dmag]
        for i1 in range(len(pas)):
            j1 = pas[i1][2]
            if (np.isfinite(c1[j1]) and np.isfinite(c1[k]) and c1[j1] < c1[k] - 0.3) or \
               (np.isfinite(c2[j1]) and np.isfinite(c2[k]) and c2[j1] < c2[k] - 0.3):
                bluer = True
            for i2 in range(i1 + 1, len(pas)):
                j2 = pas[i2][2]
                dphi = abs((pas[i1][0] - pas[i2][0] + np.pi) % (2 * np.pi) - np.pi)
                col_ok = not (np.isfinite(c1[j1]) and np.isfinite(c1[j2])) or abs(c1[j1] - c1[j2]) < 0.3
                if dphi > np.deg2rad(120) and max(pas[i1][1], pas[i2][1]) / min(pas[i1][1], pas[i2][1]) < 1.6 and col_ok:
                    counter = True
                if np.isfinite(c1[j1]) and np.isfinite(c1[j2]) and abs(c1[j1] - c1[j2]) < 0.2:
                    samecol = True
        rows.append([sid, k, len(comps), counter, bluer, samecol, secure or comp_hi, bg, comp_hi, line_red, same_z, zl, zbg, note,
                     ",".join(str(int(cat["ID"][j])) for j in comps)])
    T = Table(rows=rows, names=["ID", "row", "n_comp", "counter_image", "comp_bluer", "comp_same_colour", "spec_bg", "bg_line",
                                "comp_z_higher", "line_in_red", "same_z", "z_defl", "z_bg", "grism_note", "comp_ids"])
    red_defl = np.nan_to_num(c1[np.asarray(T["row"])], nan=-9) >= red_cut
    T["red_deflector"] = red_defl
    pre = 2 * T["spec_bg"] + 0.5 * (T["bg_line"] & ~T["spec_bg"]) + 0.5 * T["line_in_red"] + 1 * T["counter_image"] + \
        1 * T["comp_bluer"] + 0.5 * T["comp_same_colour"] + 0.5 * red_defl + 0.25 * np.minimum(T["n_comp"], 2) - 1 * T["same_z"]
    T["score_pre"] = pre
    steps.append((f"with a fainter companion at {a.rmin:g}-{a.rmax:g}\"", int((T["n_comp"] > 0).sum())))
    steps.append((f"bluer companion >= {a.comp_dmag:g} mag fainter", int(T["comp_bluer"].sum())))
    steps.append(("counter-image configuration", int(T["counter_image"].sum())))
    steps.append(("grism: a line no single redshift explains", int(T["bg_line"].sum())))
    steps.append(("grism: background reading with a strong partner line, or a higher-z companion", int(T["spec_bg"].sum())))
    steps.append(("grism: line in a red deflector", int(T["line_in_red"].sum())))
    # residual arcs for the shortlist
    order = np.argsort(-(pre + 0.1 * np.minimum(T["n_comp"], 3)))
    short = [i for i in order if T["spec_bg"][i] or T["n_comp"][i] > 0][: a.max_residual]
    short = sorted(set(short) | set(np.where(T["spec_bg"])[0]), key=lambda i: de[T["row"][i]])
    from romanxyz.imaging.cutouts import Mosaics
    mos = Mosaics(G)
    pix = float(mos._get("F146")[2])
    for col in ("arc_snr", "arc_tan", "arc_asym", "arc_frac", "sky_ratio"):
        T[col] = np.nan
    prev = {}
    if a.reuse and out.with_name(out.stem + "_all.ecsv").exists():
        P = Table.read(out.with_name(out.stem + "_all.ecsv"), format="ascii.ecsv")
        prev = {int(r["ID"]): tuple(float(r[c]) for c in ("arc_snr", "arc_tan", "arc_asym", "arc_frac", "sky_ratio")) for r in P
                if "sky_ratio" in P.colnames and np.isfinite(float(r["arc_snr"]))}
    for n_, i in enumerate(short):
        k = int(T["row"][i])
        if int(T["ID"][i]) in prev:
            T["arc_snr"][i], T["arc_tan"][i], T["arc_asym"][i], T["arc_frac"][i], T["sky_ratio"][i] = prev[int(T["ID"][i])]
            continue
        mk = [(-(xy[j, 0] - xy[k, 0]) / pix, (xy[j, 1] - xy[k, 1]) / pix, max(0.6 / pix, 3 * r50[j]))
              for j in tree.query_ball_point(xy[k], 4.5) if j != k and m[j] < m[k] + 1.5]
        T["arc_snr"][i], T["arc_tan"][i], T["arc_asym"][i], T["arc_frac"][i], T["sky_ratio"][i] = \
            residual_arc(mos, ra[k], de[k], pix, mask_xyr=mk)[:5]
        if n_ % 250 == 0:
            print(f"residuals {n_}/{len(short)}", flush=True)
    arc_s = np.nan_to_num(np.asarray(T["arc_snr"], float))
    arc_t = np.nan_to_num(np.asarray(T["arc_tan"], float))
    arc = np.where((arc_s >= 5) & (arc_t >= 2.5) & (np.nan_to_num(np.asarray(T["arc_asym"], float)) >= 0.6)
                   & (np.nan_to_num(np.asarray(T["arc_frac"], float)) <= 0.5), 1.5, 0.0)
    T["arc_points"] = arc
    T["score"] = pre + arc
    img_signs = T["counter_image"].astype(int) + T["comp_bluer"].astype(int) + T["comp_same_colour"].astype(int) + (arc > 0).astype(int)
    T["imaging"] = (T["n_comp"] > 0) | (arc > 0)          # the PI's definition: a companion within 0.5-1.5", or an arc
    T["grade"] = np.where(T["spec_bg"] & (img_signs > 0), "A", np.where((img_signs >= 2) | (T["spec_bg"] & T["imaging"]), "B", "C"))
    T["mag_ab"] = m[T["row"]]; T["flux_radius"] = r50[T["row"]]; T["RA"] = ra[T["row"]]; T["DEC"] = de[T["row"]]
    T["f106_f158"] = c1[T["row"]]; T["f158_f184"] = c2[T["row"]]
    T["why"] = [f"grade {g}: score {s:.1f}; F146 {mm:.2f}, r50 {rr:.1f} px; {n} companion(s) at {a.rmin:g}-{a.rmax:g}\""
                + ("; counter-image pair" if ci else "") + ("; bluer companion" if cb else "") + ("; same-colour companions" if sc else "")
                + (f"; residual arc S/N {asn:.0f}, tangential/radial {at:.1f}" if ap_ > 0 else "") + (f"; {nt}" if nt else "")
                + ("; line in a red deflector" if lr else "") + ("; companion at the same z" if sz else "")
                for g, s, mm, rr, n, ci, cb, sc, asn, at, ap_, nt, lr, sz in
                zip(T["grade"], T["score"], T["mag_ab"], T["flux_radius"], T["n_comp"], T["counter_image"], T["comp_bluer"],
                    T["comp_same_colour"], arc_s, np.nan_to_num(np.asarray(T["arc_tan"], float)), arc, T["grism_note"],
                    T["line_in_red"], T["same_z"])]
    del T["row"]
    steps.append(("grism background evidence without any imaging sign (not listed)", int((T["spec_bg"] & ~T["imaging"]).sum())))
    clean_sky = np.nan_to_num(np.asarray(T["sky_ratio"], float), nan=9.0) <= a.max_sky_ratio
    steps.append((f"score >= {a.min_score:g} with an imaging sign", int(((np.asarray(T["score"], float) >= a.min_score) & T["imaging"]).sum())))
    steps.append((f"... on clean sky (outer-pixel scatter <= {a.max_sky_ratio:g} x the weight-map noise, full coverage)",
                  int(((np.asarray(T["score"], float) >= a.min_score) & T["imaging"] & clean_sky).sum())))
    keep = T[(np.asarray(T["score"], float) >= a.min_score) & np.asarray(T["imaging"], bool) & clean_sky]
    keep.sort("score", reverse=True)
    for g in "ABC":
        steps.append((f"grade {g}", int((keep["grade"] == g).sum())))
    keep.meta.update({"psf_r50_pix": psf_r50, "red_cut_f106_f158": red_cut, "steps": [f"{k}: {n}" for k, n in steps],
                      "n_residual": len(short)})
    keep.write(out, format="ascii.ecsv", overwrite=True)
    T.write(out.with_name(out.stem + "_all.ecsv"), format="ascii.ecsv", overwrite=True)
    print("; ".join(f"{k}: {n}" for k, n in steps))


if __name__ == "__main__":
    main()

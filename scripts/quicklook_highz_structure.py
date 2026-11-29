"""Quick-look science lists (2): F106 dropouts, bright Lya-emitter candidates, and redshift-space overdensities.

    pixi run python scripts/quicklook_highz_structure.py <output_root>/<group> --out <group>/quicklook
        [--emission-catalog <release>/survey/emission_line_catalog.ecsv]

* ``dropouts`` (``--dropout-selection f106``, default): F106-dropout (Lyman break, z >~ 7.5) candidates
  selected on F106 against F158 / F184 only, from forced mosaic photometry (common r = 3 px apertures,
  ``--forced``, default <group>/external/photz/roman_forced.fits; computed here from the mosaics if missing).  F146
  (0.93-2.0 um, overlapping F106 and F158) is the detection image only, never in a colour: catalogue F146 S/N >= 10 and
  forced F146 S/N >= 5 (real in the mosaic, not a one-exposure spike); forced F158 S/N >= 5 and F184 S/N >= 3; inside
  the F106 coverage and NOT detected there (forced S/N < 2); F106 - F158 > ``--break-min`` (1.5) mag with the F106
  2-sigma limit; F158 - F184 < 0.5 (flat, not a red low-z galaxy).  Vetoed (to dropouts_vetoed.ecsv with ``veto``;
  ``--keep-vetoed`` keeps them flagged): a detection >= 3 sigma blueward of Lya at z = 7.5 (HSC g r i z y, NIRCam
  F090W; <group>/external/photz/phot_input.fits), a bright star's diffraction spike carrying >= 20% of the F106, F158
  or F184 mosaic flux, an inconsistent F158 / F184 (forced flux > 3x every other band), a contaminated F146 detection
  (the catalogue's single-exposure F146 flux > 3x the mosaic's: a spike / neighbour in that exposure), and classified stars /
  artefacts (<group>/imaging/catalogs/{star_class,spike_flags}.ecsv; ``uncertain`` kept, flagged).  Brown dwarfs
  remain possible contaminants (compact sources are marked).  Cross-check with the grism: ``lya_z`` / ``lya_snr`` =
  the strongest narrow (FWHM <= 100 A), uncontaminated line at 0.997-1.85 um (Lya at z >= 7.2) in the source's 1-D
  spectrum (this group or ``--dropout-group``); ``lya_found`` = S/N >= 5 and <= 2 lines at >= 5 sigma; ``in_lae``.  ``--dropout-selection f146`` = the earlier selection (catalogue Kron
  F146/F158/F184, F106 - F146 > 1.5).
* ``lae``: bright Lya candidates among the extracted spectra: best line single (n_lines == 1), Lya at z = 7.2-14.6 for
  that wavelength, and a continuum break (median flux blueward of the line < 0.3 x redward, from the 1-D box);
  plus every dropout with a spectrum is listed for a Lya check.  Photometric cross-check (forced mosaic photometry, F146
  not used): ``drop_consistent`` = F106 no brighter than the fraction of the band redward of Lya at z_lya allows
  (flat f_nu from F158 / F184, + 3 sigma); ``blue_det`` = bands blueward of Lya detected at >= 3 sigma (HSC, NIRCam
  F090W); ``in_dropouts``.  Vetoed (lae_vetoed.ecsv; ``--keep-vetoed`` keeps them flagged): blue detections, F106
  inconsistent with the break, a spike on F106 / F158 / F184, an inconsistent band, star / artefact.
* ``overdensities``: robust or grade-A redshifts; around each galaxy, the number of neighbours within dz = 0.005(1+z)
  and R = 2 cMpc (projected), compared with the same count after shuffling redshifts among the galaxies (100x);
  peaks with excess >= 3 sigma, merged into structures.  Lists the structures (centre, z, N, excess) and members.
The line-search lists (``lae``, ``overdensities``) require the best line on the source's trace (``line_ontrace``,
romanxyz.grism.line_search.line_trace_alignment); ``--no-ontrace`` switches that off.  Prints counts only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from astropy.table import Table


def forced_f106(mosaic, ra, dec, r_arcsec=0.3, strip=2048):
    """Aperture flux, error and nexp at each position, reading the mosaic sequentially in row strips."""
    import asdf
    from astropy.io import fits
    from astropy.wcs import WCS

    with asdf.open(mosaic, lazy_load=True, memmap=True) as af:
        w = dict(af.tree["wcs"])
        wcs = WCS(fits.Header({k: v for k, v in w.items() if k not in ("NAXIS1", "NAXIS2")}))
        x, y = wcs.all_world2pix(np.c_[ra, dec], 0).T
        ny, nx = af.tree["data"].shape
        r = r_arcsec / (abs(float(w["CDELT2"])) * 3600)
        R = int(np.ceil(r)) + 1
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
        ap = (xx ** 2 + yy ** 2) <= r ** 2
        flux = np.full(len(ra), np.nan); err = np.full(len(ra), np.nan); nexp = np.zeros(len(ra), int)
        order = np.argsort(y)
        for y0 in range(0, ny, strip):
            sel = order[(y[order] >= y0) & (y[order] < y0 + strip)]
            if not sel.size:
                continue
            lo, hi = max(y0 - R - 1, 0), min(y0 + strip + R + 1, ny)
            d = np.asarray(af.tree["data"][lo:hi], np.float32)
            wt = np.asarray(af.tree["weight"][lo:hi], np.float32)
            ne = np.asarray(af.tree["nexp"][lo:hi])
            for i in sel:
                xi, yi = int(round(x[i])), int(round(y[i])) - lo
                if not (R <= xi < nx - R and R <= yi < d.shape[0] - R):
                    continue
                sd = d[yi - R:yi + R + 1, xi - R:xi + R + 1][ap]
                sw = wt[yi - R:yi + R + 1, xi - R:xi + R + 1][ap]
                nexp[i] = int(ne[yi, xi])
                good = np.isfinite(sd) & (sw > 0)
                if good.sum() >= 0.8 * ap.sum():
                    flux[i] = float(np.sum(sd[good])) * ap.sum() / good.sum()
                    err[i] = float(np.sqrt(np.sum(1.0 / sw[good]))) * np.sqrt(ap.sum() / good.sum())
    return flux, err, nexp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--emission-catalog", type=Path, default=None)
    ap.add_argument("--no-ontrace", action="store_true", help="do not require line_ontrace (the line on the source's trace)")
    ap.add_argument("--dropout-selection", choices=["f106", "f146"], default="f106",
                    help="f106: F106 vs F158/F184 on forced mosaic photometry, F146 detection only (default); f146: the "
                         "earlier selection (catalogue Kron, F106 - F146 break)")
    ap.add_argument("--break-min", type=float, default=1.5, help="f106 selection: F106 (2-sigma limit) - F158 > this")
    ap.add_argument("--forced", default="auto", help="forced photometry table (ID, f_/e_<band> uJy); auto = "
                    "<group>/external/photz/roman_forced.fits, else measured here")
    ap.add_argument("--star-class", default="auto", help="star_class.ecsv (auto: <group>/imaging/catalogs; none: off)")
    ap.add_argument("--spike-flags", default="auto", help="spike_flags.ecsv (auto: <group>/imaging/catalogs; none: off)")
    ap.add_argument("--external-phot", default="auto", help="phot_input.fits with HSC / NIRCam (auto: <group>/external/photz)")
    ap.add_argument("--dropout-group", type=Path, default=None, help="group with the dropouts' forced extraction (Lya cross-check)")
    ap.add_argument("--keep-vetoed", action="store_true", help="keep vetoed dropouts / LAEs in the lists (flag column veto)")
    a = ap.parse_args()
    import source_class as SC
    from romanxyz.grism.line_search import ontrace_mask
    G = a.group
    # the second red band of the F106-dropout selection: F184 where observed, else F213
    R2 = "F184" if (G / "imaging/mosaics/F184_mosaic.asdf").exists() or not (G / "imaging/mosaics/F213_mosaic.asdf").exists() else "F213"
    a.out.mkdir(parents=True, exist_ok=True)
    c = Table.read(G / "imaging/catalogs/direct_catalog.ecsv", format="ascii.ecsv")
    zp = {}
    for b in [x for x in ("f106", "f146", "f158", "f184", "f213") if f"mag_{x}" in c.colnames]:
        m, f = np.asarray(c[f"mag_{b}"], float), np.asarray(c[f"flux_{b}"], float)
        ok = np.isfinite(m) & (f > 0)
        zp[b] = float(np.median(m[ok] + 2.5 * np.log10(f[ok])))

    # -- dropouts --------------------------------------------------------------------------------------------------
    sc = SC.load_star_class(G, a.star_class)
    sfl = SC.load_spike_flags(G, a.spike_flags)
    forced = None
    fp = (G / "external/photz/roman_forced.fits") if a.forced == "auto" else (None if a.forced == "none" else Path(a.forced))
    if fp is not None and fp.exists():
        forced = Table.read(fp)
        frow = {int(i): k for k, i in enumerate(forced["ID"])}

    def fphot(ids, band):
        """forced (f, e) in uJy for ``ids``: from the table, else measured on the mosaic (0.3" radius, approx. total)."""
        if forced is not None:
            k = np.array([frow.get(int(i), -1) for i in ids])
            f = np.where(k >= 0, np.asarray(forced[f"f_{band}"], float)[np.clip(k, 0, None)], np.nan)
            e = np.where(k >= 0, np.asarray(forced[f"e_{band}"], float)[np.clip(k, 0, None)], np.nan)
            return f, e
        sub = c[np.isin(np.asarray(c["ID"]), np.asarray(ids))]
        o = {int(i): j for j, i in enumerate(sub["ID"])}
        fl, er, _ = forced_f106(G / f"imaging/mosaics/{band}_mosaic.asdf", np.asarray(sub["RA"], float), np.asarray(sub["DEC"], float))
        conv = 10 ** (-0.4 * (zp[band.lower()] - 23.9)) / 0.8
        j = np.array([o[int(i)] for i in ids])
        return fl[j] * conv, er[j] * conv

    if a.dropout_selection == "f146":
        s146, s158, s184 = (np.asarray(c[f"snr_{b}"], float) for b in ("f146", "f158", "f184"))
        pre = (s146 >= 10) & (np.nan_to_num(s158) >= 5) & (np.nan_to_num(s184) >= 5) & ~np.isfinite(np.asarray(c["mag_f106"], float))
        cand = c[pre]
        f, e, ne = forced_f106(G / "imaging/mosaics/F106_mosaic.asdf", np.asarray(cand["RA"], float), np.asarray(cand["DEC"], float))
        snr106 = f / e
        lim2 = np.where(np.isfinite(e) & (e > 0), zp["f106"] - 2.5 * np.log10(2 * e), np.nan)   # 2-sigma limit (aperture)
        m146, m184 = np.asarray(cand["mag_f146"], float), np.asarray(cand["mag_f184"], float)
        drop = (ne > 0) & np.isfinite(snr106) & (snr106 < 2) & (lim2 - m146 > 1.5) & (m146 - m184 < 0.5)
        d = cand[drop]
        d["f106_forced"], d["f106_forced_snr"], d["f106_lim2"], d["f106_nexp"] = f[drop], snr106[drop], lim2[drop], ne[drop]
        d["f106_f146_min"] = lim2[drop] - m146[drop]
        print(f"dropouts (f146 selection): pre-selected {len(cand)}; in F106 coverage {int(np.sum(ne > 0))}; candidates {len(d)}")
    else:
        # detection in F146 (catalogue), not detected in F106 by the catalogue (pre-selection; the forced photometry decides)
        pre = (np.asarray(c["snr_f146"], float) >= 10) & ~(np.nan_to_num(np.asarray(c["snr_f106"], float)) >= 5)
        cand = c[pre]
        ids = np.asarray(cand["ID"], int)
        F = {b: fphot(ids, b) for b in ("F106", "F146", "F158", R2)}
        snr = {b: F[b][0] / F[b][1] for b in F}
        e106 = F["F106"][1]
        lim2 = np.where(np.isfinite(e106) & (e106 > 0), 23.9 - 2.5 * np.log10(2 * e106), np.nan)
        m158 = 23.9 - 2.5 * np.log10(np.where(F["F158"][0] > 0, F["F158"][0], np.nan))
        m184 = 23.9 - 2.5 * np.log10(np.where(F[R2][0] > 0, F[R2][0], np.nan))
        steps = [("F146 forced S/N >= 5 (real in the mosaic)", np.nan_to_num(snr["F146"]) >= 5),
                 (f"F158 S/N >= 5, {R2} S/N >= 3", (np.nan_to_num(snr["F158"]) >= 5) & (np.nan_to_num(snr[R2]) >= 3)),
                 ("F106 covered, S/N < 2", np.isfinite(snr["F106"]) & (snr["F106"] < 2)),
                 (f"F106(2 sigma) - F158 > {a.break_min:g}", np.nan_to_num(lim2 - m158, nan=-9) > a.break_min),
                 (f"F158 - {R2} < 0.5", np.nan_to_num(m158 - m184, nan=9) < 0.5)]
        keep = np.ones(len(cand), bool)
        print(f"dropouts (f106 selection): {len(cand)} with catalogue F146 S/N >= 10 and no catalogue F106 detection")
        for lab, m in steps:
            keep &= m
            print(f"  + {lab}: {int(keep.sum())}")
        d = cand[keep]
        for b in ("F106", "F146", "F158", R2):
            d[f"f_{b.lower()}"], d[f"e_{b.lower()}"] = F[b][0][keep], F[b][1][keep]
        d["f106_forced_snr"], d["f106_lim2"] = snr["F106"][keep], lim2[keep]
        d["f106_f158_min"] = (lim2 - m158)[keep]
        d["f158_f184"] = (m158 - m184)[keep]
        # vetoes
        did = np.asarray(d["ID"], int)
        veto = [[] for _ in range(len(d))]
        blue, cov = SC.blue_detections(G, did, z_min=7.5, path=a.external_phot)
        if blue is not None:
            d["blue_det"] = blue
            for j, bd in enumerate(blue):
                if bd:
                    veto[j].append("blue detection " + bd)
        fl = SC.flags_for(sfl, did)
        if fl is not None:
            d["spike_flag"], d["phot_flag"] = fl["spike_flag"], fl["phot_flag"]
            for j in range(len(d)):
                sp = int(fl["spike_flag"][j])
                bad = [b for b in ("F106", "F158", R2) if sp & SC.SPIKE_BIT[b]]
                if bad:
                    veto[j].append("spike on " + "/".join(bad))
                ph = int(fl["phot_flag"][j])
                inc = [b for b in ("F158", R2) if ph & SC.SED_BIT[b]]
                if inc:
                    veto[j].append("inconsistent " + "/".join(inc))
                if ph & SC.KRON_BIT["F146"]:      # the F146 detection is a single-exposure flux > 3x the mosaic's
                    veto[j].append("F146 detection contaminated")
        # detected in F158 or F184 on its own (the band's own catalogue detection, S/N >= 5), not only in F146 with
        # forced F158 / F184 fluxes at the F146 position
        own = np.zeros(len(d), bool)
        for b in ("f158", R2.lower()):
            if f"snr_{b}" in d.colnames:
                own |= np.nan_to_num(np.asarray(d[f"snr_{b}"], float)) >= 5
        d["own_f158_f184"] = own
        for j in np.flatnonzero(~own):
            veto[j].append("only detected in F146")
        notuse = SC.add_star_columns(d, sc)
        for j in np.flatnonzero(notuse):
            veto[j].append(str(d["star_class"][j]))
        d["veto"] = ["; ".join(v) for v in veto]
        bad = np.array([bool(v) for v in veto], bool)
        print(f"  vetoed {int(bad.sum())} (only detected in F146 {int((~own).sum())}, blue detection {sum('blue' in v for v in d['veto'])}, spike "
              f"{sum('spike' in v for v in d['veto'])}, inconsistent {sum('inconsistent' in v for v in d['veto'])}, F146 detection "
              f"contaminated {sum('F146 detection' in v for v in d['veto'])}, star/artifact "
              f"{int(notuse.sum())}){' (kept, flagged)' if a.keep_vetoed else ' -> dropouts_vetoed.ecsv'}")
        d[bad].write(a.out / "dropouts_vetoed.ecsv", format="ascii.ecsv", overwrite=True)
        if not a.keep_vetoed:
            d = d[~bad]
        d.meta["selection"] = (f"quicklook_highz_structure --dropout-selection f106: catalogue F146 S/N >= 10 (detection), forced "
                               f"F146 S/N >= 5, F158 S/N >= 5, {R2} S/N >= 3, F106 S/N < 2, F106(2sig) - F158 > {a.break_min:g}, "
                               f"F158 - {R2} < 0.5 (forced mosaic photometry, F146 in no colour); vetoes: not detected on its own in F158 or {R2} "
                               "(catalogue S/N >= 5), blue_det, spike on "
                               f"F106/F158/{R2}, inconsistent F158/{R2}, contaminated F146 detection, star/artifact")
    d["compact"] = np.asarray(d["flux_radius"], float) < 1.6
    d.sort("mag_ab")
    print(f"dropouts: {len(d)} (compact {int(np.sum(d['compact']))})")

    # -- bright LAE candidates among the extracted spectra -------------------------------------------------------------
    lc = Table.read(G / "grism/line_search/line_candidates.ecsv", format="ascii.ecsv")
    if "rank" in lc.colnames:
        lc = lc[np.asarray(lc["rank"]) == 1]
    else:
        lc.sort("score", reverse=True)
        _, first = np.unique(np.asarray(lc["ID"]), return_index=True)
        lc = lc[np.sort(first)]
    ontrace = {int(i): bool(v) for i, v in zip(lc["ID"], ontrace_mask(lc, not a.no_ontrace))}
    lc = lc[ontrace_mask(lc, not a.no_ontrace)]
    lam = np.asarray(lc["center_A"], float)
    z_lya = lam / 1215.67 - 1
    single = (np.asarray(lc["n_lines"], int) <= 1) & (z_lya > 7.2) & (z_lya < 14.6) & (np.asarray(lc["snr"], float) >= 7) \
        & (np.nan_to_num(np.asarray(lc["contam_frac"], float), nan=1) <= 0.3)
    rows = []
    for r in lc[single]:
        p = G / "grism/extract1d" / str(r["file"])
        if not p.exists():
            continue
        t = np.loadtxt(p, comments="#", ndmin=2)
        w, fl = t[:, 0] * 1e4, t[:, 1] - np.nan_to_num(t[:, 4])
        L = float(r["center_A"])
        blue = np.nanmedian(fl[(w > max(L - 1500, 10000)) & (w < L - 60)]) if L - 60 > 10100 else np.nan
        red = np.nanmedian(fl[(w > L + 60) & (w < min(L + 1500, 19000))])
        brk = blue / red if np.isfinite(blue) and red > 0 else np.nan
        if np.isfinite(brk) and brk < 0.3:
            rows.append((int(r["ID"]), L / 1215.67 - 1, L, float(r["snr"]), float(r["fwhm_A"]), brk, float(r["mag_ab"]), str(r["file"])))
    lae = Table(rows=rows or None, names=["ID", "z_lya", "center_A", "snr", "fwhm_A", "break_ratio", "mag_ab", "file"],
                dtype=[int, float, float, float, float, float, float, str])
    print(f"bright LAE candidates (single line as Lya, z 7.2-14.6, break < 0.3): {len(lae)} of {int(single.sum())} single lines in range")

    # -- LAE <-> dropout cross-validation (forced photometry; F146 in no colour) -------------------------------------
    lid = np.asarray(lae["ID"], int)
    drop_ids = set(int(i) for i in d["ID"])
    lae["in_dropouts"] = np.array([int(i) in drop_ids for i in lid], bool)
    if len(lae):
        F = {b: fphot(lid, b) for b in ("F106", "F158", R2)}
        red = np.nanmean(np.stack([F["F158"][0], F[R2][0]]), axis=0)
        lam_lya = 0.121567 * (1 + np.asarray(lae["z_lya"], float))
        frac106 = np.clip((1.192 - lam_lya) / (1.192 - 0.927), 0, 1)          # F106 band redward of Lya (top hat)
        lae["f106_snr"] = F["F106"][0] / F["F106"][1]
        lae["f158_snr"] = F["F158"][0] / F["F158"][1]
        lae["f106_expected_frac"] = frac106
        lae["drop_consistent"] = np.isfinite(lae["f106_snr"]) & (F["F106"][0] <= frac106 * np.fmax(np.nan_to_num(red), 0) + 3 * F["F106"][1])
        veto = [[] for _ in range(len(lae))]
        for j in np.flatnonzero(~np.asarray(lae["drop_consistent"], bool)):
            veto[j].append("F106 detected beyond the break" if np.isfinite(lae["f106_snr"][j]) else "no F106 coverage")
        bl = [SC.blue_detections(G, [i], z_min=float(z), path=a.external_phot)[0] for i, z in zip(lid, lae["z_lya"])]
        if bl and bl[0] is not None:
            lae["blue_det"] = [b[0] for b in bl]
            for j, b in enumerate(lae["blue_det"]):
                if b:
                    veto[j].append("blue detection " + b)
        fl = SC.flags_for(sfl, lid)
        if fl is not None:
            lae["spike_flag"], lae["phot_flag"] = fl["spike_flag"], fl["phot_flag"]
            for j in range(len(lae)):
                bad = [b for b in ("F106", "F158", R2) if int(fl["spike_flag"][j]) & SC.SPIKE_BIT[b]]
                bad += [b + "(inconsistent)" for b in ("F158", R2) if int(fl["phot_flag"][j]) & SC.SED_BIT[b]]
                if bad:
                    veto[j].append("spike/inconsistent " + "/".join(bad))
        notuse = SC.add_star_columns(lae, sc)
        for j in np.flatnonzero(notuse):
            veto[j].append(str(lae["star_class"][j]))
        lae["veto"] = ["; ".join(v) for v in veto]
        bad = np.array([bool(v) for v in veto], bool)
        print(f"  LAE cross-check: drop-consistent {int(np.sum(lae['drop_consistent']))}, in dropouts {int(np.sum(lae['in_dropouts']))}; "
              f"vetoed {int(bad.sum())}{' (kept, flagged)' if a.keep_vetoed else ' -> lae_vetoed.ecsv'}")
        lae[bad].write(a.out / "lae_vetoed.ecsv", format="ascii.ecsv", overwrite=True)
        if not a.keep_vetoed:
            lae = lae[~bad]
    lae.write(a.out / "lae_raw.ecsv", format="ascii.ecsv", overwrite=True)

    # dropouts: Lya in the grism (strongest line at 0.997-1.85 um in the 1-D spectrum of this group or --dropout-group)
    if a.dropout_selection == "f106":
        from romanxyz.grism.line_search import search_candidates
        lae_ids = set(int(i) for i in lae["ID"])
        lz, ls, lf, ln, lw = [], [], [], [], []
        for sid in np.asarray(d["ID"], int):
            best = (np.nan, np.nan, "", 0, np.nan)
            for grp in [x for x in (G, a.dropout_group) if x is not None]:
                p = grp / "grism/extract1d" / f"spec_1d_{grp.name}_GRISM_ID{sid}_comb.dat"
                if not p.exists():
                    continue
                try:
                    cands, lines = search_candidates(p, min_snr=4.0)
                except Exception:  # noqa: BLE001
                    cands, lines = [], []
                cq = {round(float(h["center_A"]), 1): (float(h["contam_frac"]), bool(h["contam_edge"])) for h in cands}
                nl = sum(1 for ln_ in lines if ln_[2] >= 5)
                for cen, fwhm, snr_l, _ in lines:
                    cf, edge = cq.get(round(float(cen), 1), (np.nan, False))
                    # a Lya candidate: in range, narrow (<= 100 A), not on a contamination edge / under heavy contamination
                    if not (9970 < cen < 18500 and fwhm <= 100 and not edge and abs(np.nan_to_num(cf)) <= 0.3):
                        continue
                    if not (np.nan_to_num(best[1], nan=-1) >= snr_l):
                        best = (cen / 1215.67 - 1, float(snr_l), str(p), nl, float(fwhm))
                if best[2] == "":
                    best = (np.nan, np.nan, str(p), nl, np.nan)
            lz.append(best[0]); ls.append(best[1]); lf.append(best[2]); ln.append(best[3]); lw.append(best[4])
        d["lya_z"], d["lya_snr"], d["lya_fwhm_A"], d["n_lines_5sig"], d["spec1d_lya"] = lz, ls, lw, ln, lf
        # a single clean line (<= 2 lines at >= 5 sigma in the spectrum): many lines = contamination / a low-z galaxy
        d["lya_found"] = (np.nan_to_num(np.asarray(ls, float)) >= 5) & (np.asarray(ln) <= 2)
        d["in_lae"] = np.array([int(i) in lae_ids for i in d["ID"]], bool)
        print(f"  dropouts with a 1-D spectrum {sum(bool(x) for x in lf)}; a line >= 5 sigma as Lya (z >= 7.2) "
              f"{int(np.sum(d['lya_found']))}; in the LAE list {int(np.sum(d['in_lae']))}")
    d.write(a.out / "dropouts.ecsv", format="ascii.ecsv", overwrite=True)

    # -- overdensities ---------------------------------------------------------------------------------------------
    if a.emission_catalog and a.emission_catalog.exists():
        from astropy.cosmology import Planck18 as cosmo

        E = Table.read(a.emission_catalog, format="ascii.ecsv")
        use = np.asarray(E["robust"], bool) | (np.asarray(E["z_grade"]) == "A")
        use &= np.array([ontrace.get(int(i), a.no_ontrace) for i in E["ID"]], bool)   # the best line on the trace
        E = E[use & np.isfinite(np.asarray(E["z"], float))]
        z = np.where(np.asarray(E["robust"], bool), np.asarray(E["z_line"], float), np.asarray(E["z"], float))
        ra, dec = np.asarray(E["ra"], float), np.asarray(E["dec"], float)
        dA = cosmo.comoving_transverse_distance(z).value                       # cMpc
        x = np.radians(ra - np.median(ra)) * np.cos(np.radians(np.median(dec)))
        y = np.radians(dec - np.median(dec))

        def counts(zz):
            """Neighbours within dz = 0.005(1+z) and 2 cMpc: compare each galaxy only with its redshift window."""
            o = np.argsort(zz)
            zs = zz[o]
            n = np.zeros(len(zz), int)
            dAz = cosmo.comoving_transverse_distance(zz).value
            for i in range(len(zz)):
                h = 0.005 * (1 + zz[i])
                lo, hi = np.searchsorted(zs, zz[i] - h), np.searchsorted(zs, zz[i] + h, side="right")
                j = o[lo:hi]
                rp = np.hypot(x[j] - x[i], y[j] - y[i]) * dAz[i]
                n[i] = int(np.sum(rp < 2.0)) - 1
            return n
        n0 = counts(z)
        rng = np.random.default_rng(1)
        sims = np.array([counts(rng.permutation(z)) for _ in range(50)])
        mu, sd = sims.mean(axis=0), sims.std(axis=0) + 1e-9
        sig = (n0 - mu) / sd
        peak = (sig >= 3) & (n0 >= 4)
        # merge peaks into structures (within dz and 4 cMpc)
        idx = np.flatnonzero(peak)[np.argsort(-sig[peak])]
        used, structs, members = set(), [], []
        for i in idx:
            if i in used:
                continue
            m = (np.abs(z - z[i]) < 0.005 * (1 + z[i])) & (np.hypot(x - x[i], y - y[i]) * dA[i] < 2.0)
            mem = np.flatnonzero(m)
            used.update(int(j) for j in np.flatnonzero(m & peak))
            structs.append((len(structs) + 1, float(np.mean(ra[mem])), float(np.mean(dec[mem])), float(np.median(z[mem])),
                            len(mem), float(n0[i]), float(mu[i]), float(sig[i])))
            members += [(len(structs), str(E["object_id"][j]), int(E["ID"][j]), float(z[j])) for j in mem]
        S = Table(rows=structs or None, names=["structure", "ra", "dec", "z", "n_members", "n_nbr_peak", "n_nbr_expected", "excess_sigma"],
                  dtype=[int, float, float, float, int, float, float, float])
        S.write(a.out / "overdensities.ecsv", format="ascii.ecsv", overwrite=True)
        Table(rows=members or None, names=["structure", "object_id", "ID", "z"], dtype=[int, str, int, float]).write(
            a.out / "overdensity_members.ecsv", format="ascii.ecsv", overwrite=True)
        print(f"overdensities: {len(E)} galaxies with secure-ish z; {len(S)} structures at >= 3 sigma "
              f"(z: {', '.join(f'{s:.3f}' for s in sorted(S['z'])[:10]) if len(S) else '-'})")


if __name__ == "__main__":
    main()

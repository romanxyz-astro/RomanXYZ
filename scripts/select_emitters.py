"""Robust emission-line galaxies from the line search, with a per-exposure check.

    pixi run python scripts/select_emitters.py <output_root>/<group> [--snr 10] [--max-contam 0.2] [--exp-snr 3]
                                               [--out <group>/emitters_robust.ecsv]

From ``grism/line_search/line_candidates.ecsv`` (best row per source): ``clean`` (the line search's own quality
flags, roll check included), anchor-line S/N >= ``--snr``, contamination fraction <= ``--max-contam``, FWHM
between ``--fwhm`` limits (Angstrom), and the line confirmed in the exposures: the flux in a 5 x 5 px box of each exposure's
contamination-subtracted 2-D cutout at the line wavelength, and

* with up to ``--max-each`` (4) exposures: S/N >= ``--exp-snr`` in every exposure and all within 3 sigma of the mean
  (a hot pixel or cosmic ray is in one exposure only);
* with more (T0002: a median of 42, so a line at S/N 20 has ~3 per exposure): S/N >= ``--exp-snr`` in each of two
  interleaved halves of the exposures (a one-exposure artefact cannot pass both), and the exposures consistent,
  reduced chi^2 < 3.

``--ignore-roll-check``: rebuild ``clean`` from contam_frac < 0.3, FWHM < 100 A and no order-0 hit, without the roll
check (on T0002 the 0.5 deg per-SCA roll grouping splits one roll into fake ones and marks most sources "missing").
Candidates run in parallel (``--n-workers``); 2-D products are memory-mapped.

Writes all that pass, with ``oiii_halpha`` = both [OIII]5008 and Halpha at the anchor's redshift, S/N >=
``--pair-snr`` in the 1-D spectrum and >= ``--exp-snr`` in every exposure; prints those first.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from romanxyz.grism.line_search import LINES, _snr_at, read_1d_spectrum


def exposure_snr(path: Path, center_A: float):
    """S/N and flux of the line in each exposure's 2-D cutout (5 x 5 px about the line, contamination removed):
    ``SPEC2D-k - CONTAM2D-k``, or ``LINE2D-k`` (continuum-filtered) for compact sources, which keep no
    per-exposure SPEC2D (the 2-D product policy)."""

    out = []
    with fits.open(path, memmap=True, lazy_load_hdus=True) as h:
        for i in range(len(h)):
            name = h[i].name
            k = name.split("-", 1)[-1]
            if not (name in (f"SPEC2D-{k}", f"LINE2D-{k}") and k.isdigit()):
                continue
            if name == f"LINE2D-{k}" and f"SPEC2D-{k}" in h:
                continue
            wave = np.asarray(h[f"WAVE-{k}"].data["wavelength"], float) * 1e4
            if not (wave.min() < center_A < wave.max()):
                continue
            j = int(np.argmin(np.abs(wave - center_A)))
            s = np.asarray(h[name].data, float)
            c = np.asarray(h[f"CONTAM2D-{k}"].data, float) if name.startswith("SPEC2D") and f"CONTAM2D-{k}" in h else 0.0
            w = np.asarray(h[f"WHT2D-{k}"].data, float)
            mid = s.shape[0] // 2
            sl = (slice(mid - 2, mid + 3), slice(max(j - 2, 0), j + 3))
            # line over the local continuum: the same rows 8-20 px either side along the dispersion
            side = np.r_[max(j - 20, 0):max(j - 8, 0), j + 9:j + 21]
            side = side[side < s.shape[1]]
            cont = np.nanmedian((s - c)[sl[0]][:, side], axis=1, keepdims=True) if side.size else 0.0
            box = (s - c)[sl] - cont
            var = np.where(w[sl] > 0, 1.0 / w[sl], np.nan)
            f, e = np.nansum(box), np.sqrt(np.nansum(var))
            out.append((f, e))
    return out


def exposure_test(ex, exp_snr: float, max_each: int = 4):
    """``(passes, n_exp, statistic)``: every exposure (few exposures) or two interleaved halves (many)."""

    if not ex:
        return False, 0, np.nan
    f = np.array([v[0] for v in ex], float)
    e = np.array([v[1] for v in ex], float)
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0)
    f, e = f[ok], e[ok]
    if f.size == 0:
        return False, 0, np.nan
    w = 1.0 / e ** 2
    mean = np.sum(f * w) / np.sum(w)
    if f.size <= max_each:
        snr = f / e
        return bool(np.all(snr >= exp_snr) and np.max(np.abs(f - mean) / e) < 3.0), int(f.size), float(np.min(snr))
    halves = [np.sum(f[h] * w[h]) / np.sqrt(np.sum(w[h])) for h in (slice(0, None, 2), slice(1, None, 2))]
    chi2r = float(np.sum((f - mean) ** 2 * w) / max(f.size - 1, 1))
    return bool(min(halves) >= exp_snr and chi2r < 3.0), int(f.size), float(min(halves))


def _check_one(task):
    group, file, center_A, z, exp_snr, max_each, pair_snr = task
    path = group / "grism/extract2d" / str(file).replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")
    if not path.exists():
        return False, 0, np.nan, np.nan, np.nan, False
    passes, n_exp, stat = exposure_test(exposure_snr(path, center_A), exp_snr, max_each)
    if not passes:
        return False, n_exp, stat, np.nan, np.nan, False
    w, f, e, _, _, cov = read_1d_spectrum(group / "grism/extract1d" / str(file))
    snr = {k: _snr_at(w, f, e, LINES[k] * (1 + z), cov=cov) for k in ("[OIII]5008", "Halpha")}
    pair = all(np.isfinite(v) and v >= pair_snr for v in snr.values()) and \
        all(exposure_test(exposure_snr(path, LINES[k] * (1 + z)), exp_snr, max_each)[0] for k in snr)
    return True, n_exp, stat, snr["[OIII]5008"], snr["Halpha"], bool(pair)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--max-contam", type=float, default=0.2)
    ap.add_argument("--exp-snr", type=float, default=3.0)
    ap.add_argument("--max-each", type=int, default=4, help="up to this many exposures: test each; more: two halves")
    ap.add_argument("--fwhm", type=float, nargs=2, default=(15.0, 250.0))
    ap.add_argument("--pair-snr", type=float, default=5.0)
    ap.add_argument("--ignore-roll-check", action="store_true")
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor

    t = Table.read(a.group / "grism/line_search/line_candidates.ecsv", format="ascii.ecsv")
    t.sort("score", reverse=True)
    _, first = np.unique(np.asarray(t["ID"]), return_index=True)
    t = t[np.sort(first)]
    clean = np.asarray(t["clean"], bool)
    if a.ignore_roll_check:
        clean = (np.nan_to_num(np.asarray(t["contam_frac"], float), nan=1.0) < 0.3) & (np.asarray(t["fwhm_A"], float) < 100.0)
        if "order0" in t.colnames:
            clean &= ~np.asarray(t["order0"], bool)
    sel = (clean & (t["snr"] >= a.snr) & (t["contam_frac"] <= a.max_contam)
           & (t["fwhm_A"] >= a.fwhm[0]) & (t["fwhm_A"] <= a.fwhm[1]))
    t = t[sel]
    tasks = [(a.group, str(r["file"]), float(r["center_A"]), float(r["z"]), a.exp_snr, a.max_each, a.pair_snr) for r in t]
    with ProcessPoolExecutor(max(1, a.n_workers)) as ex:
        res = list(ex.map(_check_one, tasks, chunksize=8))
    t["n_exp"] = [r[1] for r in res]
    t["min_exp_snr"] = [r[2] for r in res]
    t["snr_oiii5008"] = [r[3] for r in res]
    t["snr_halpha"] = [r[4] for r in res]
    t["oiii_halpha"] = [r[5] for r in res]
    print(f"{len(t)} candidates after the 1-D cuts{' (roll check ignored)' if a.ignore_roll_check else ''}")
    t = t[np.array([r[0] for r in res], bool)] if len(t) else t
    t.sort(["oiii_halpha", "snr"], reverse=True)
    out = a.out or a.group / "emitters_robust.ecsv"
    t.write(out, format="ascii.ecsv", overwrite=True)
    print(f"{len(t)} robust emitters ({int(np.sum(t['oiii_halpha']))} with [OIII]5008 + Halpha) -> {out}")
    for r in t[:40]:
        print(f"  ID{r['ID']:6d} z {r['z']:.4f} {r['anchor']:>10s} {r['center_A']:7.0f} A S/N {r['snr']:5.1f} "
              f"([OIII]5008 {r['snr_oiii5008']:5.1f}, Halpha {r['snr_halpha']:5.1f}) contam {r['contam_frac']:.2f} "
              f"exp/halves S/N >= {r['min_exp_snr']:.1f} (n_exp {r['n_exp']}) mag {r['mag_ab']:.1f}")


if __name__ == "__main__":
    main()

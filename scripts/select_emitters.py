"""Robust emission-line galaxies from the line search, with a per-exposure check.

    pixi run python scripts/select_emitters.py <output_root>/<group> [--snr 10] [--max-contam 0.2] [--exp-snr 3]
                                               [--out <group>/emitters_robust.ecsv]

From ``grism/line_search/line_candidates.ecsv`` (best row per source): ``clean`` (the line search's own quality
flags, roll check included), anchor-line S/N >= ``--snr``, contamination fraction <= ``--max-contam``, FWHM
between ``--fwhm`` limits (Angstrom), and the line seen in **every** exposure on its own: S/N >= ``--exp-snr`` in
a 5 x 5 px box of each exposure's contamination-subtracted 2-D cutout at the line wavelength, and the
exposures' fluxes consistent within 3 sigma (a hot pixel or cosmic ray is in one exposure only).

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
    """S/N and flux of the line in each exposure's 2-D cutout (5 x 5 px about the line, contamination removed)."""

    out = []
    with fits.open(path, memmap=False) as h:
        for i in range(len(h)):
            name = h[i].name
            if not (name.startswith("SPEC2D-") and name[7:].isdigit()):
                continue
            k = name[7:]
            wave = np.asarray(h[f"WAVE-{k}"].data["wavelength"], float) * 1e4
            if not (wave.min() < center_A < wave.max()):
                continue
            j = int(np.argmin(np.abs(wave - center_A)))
            s = np.asarray(h[name].data, float)
            c = np.asarray(h[f"CONTAM2D-{k}"].data, float) if f"CONTAM2D-{k}" in h else 0.0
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--max-contam", type=float, default=0.2)
    ap.add_argument("--exp-snr", type=float, default=3.0)
    ap.add_argument("--fwhm", type=float, nargs=2, default=(15.0, 250.0))
    ap.add_argument("--pair-snr", type=float, default=5.0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    t = Table.read(a.group / "grism/line_search/line_candidates.ecsv", format="ascii.ecsv")
    t.sort("score", reverse=True)
    _, first = np.unique(np.asarray(t["ID"]), return_index=True)
    t = t[np.sort(first)]
    sel = (np.asarray(t["clean"], bool) & (t["snr"] >= a.snr) & (t["contam_frac"] <= a.max_contam)
           & (t["fwhm_A"] >= a.fwhm[0]) & (t["fwhm_A"] <= a.fwhm[1]))
    t = t[sel]
    rows, keep = [], []
    for r in t:
        path = a.group / "grism/extract2d" / str(r["file"]).replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")
        ex = exposure_snr(path, float(r["center_A"])) if path.exists() else []
        if not ex:
            keep.append(False); rows.append((0, np.nan)); continue
        f = np.array([v[0] for v in ex]); e = np.array([v[1] for v in ex])
        snr = f / e
        mean = np.sum(f / e**2) / np.sum(1 / e**2)
        chi = np.max(np.abs(f - mean) / e)
        keep.append(bool(np.all(snr >= a.exp_snr) and chi < 3.0))
        rows.append((len(ex), float(np.min(snr))))
    t["n_exp"] = [r[0] for r in rows]
    t["min_exp_snr"] = [r[1] for r in rows]
    t = t[np.array(keep, bool)] if len(t) else t
    # [OIII]+Halpha: both lines measured at the anchor's redshift, S/N >= --pair-snr in the 1-D spectrum and
    # >= --exp-snr in every exposure (the line search's partner threshold, S/N 2, is only a hint)
    pair, s_oiii, s_ha = [], [], []
    for r in t:
        w, f, e, _, _, cov = read_1d_spectrum(a.group / "grism/extract1d" / str(r["file"]))
        z = float(r["z"])
        snr = {k: _snr_at(w, f, e, LINES[k] * (1 + z), cov=cov) for k in ("[OIII]5008", "Halpha")}
        path = a.group / "grism/extract2d" / str(r["file"]).replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")
        per_exp = [min((v[0] / v[1] for v in exposure_snr(path, LINES[k] * (1 + z))), default=np.nan) for k in snr]
        s_oiii.append(snr["[OIII]5008"]); s_ha.append(snr["Halpha"])
        pair.append(bool(all(np.isfinite(v) and v >= a.pair_snr for v in snr.values())
                         and all(np.isfinite(v) and v >= a.exp_snr for v in per_exp)))
    t["snr_oiii5008"], t["snr_halpha"], t["oiii_halpha"] = s_oiii, s_ha, pair
    t.sort(["oiii_halpha", "snr"], reverse=True)
    out = a.out or a.group / "emitters_robust.ecsv"
    t.write(out, format="ascii.ecsv", overwrite=True)
    print(f"{len(t)} robust emitters ({int(np.sum(t['oiii_halpha']))} with [OIII]5008 + Halpha) -> {out}")
    for r in t[:40]:
        print(f"  ID{r['ID']:6d} z {r['z']:.4f} {r['anchor']:>10s} {r['center_A']:7.0f} A S/N {r['snr']:5.1f} "
              f"([OIII]5008 {r['snr_oiii5008']:5.1f}, Halpha {r['snr_halpha']:5.1f}) contam {r['contam_frac']:.2f} "
              f"exp S/N >= {r['min_exp_snr']:.1f} mag {r['mag_ab']:.1f}")


if __name__ == "__main__":
    main()

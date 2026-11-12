"""Centring test of a trace solution: bright compact stars must peak at the centre of their 2-D cutouts.

    pixi run python scripts/centring_test.py <output_root>/<group> [--min-snr 50] [--max-radius 2.5] [--out centring.ecsv]

For every combined 2-D spectrum (``grism/extract2d/spec_2d_*_comb.fits``) of a catalog source with direct-image
S/N >= ``--min-snr`` and ``flux_radius`` <= ``--max-radius`` (saturated stars excluded), the contamination-
subtracted, inverse-variance weighted profile across the dispersion is fitted with a Gaussian over the whole
cutout; its offset from the nominal centre is written per source.  Prints, per SCA and overall, the median
offset and the fraction within +-1 px (pass: > 80 %).
"""

import argparse
import re
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table


def profile_offset(path):
    with fits.open(path, memmap=False) as h:
        s, w = np.nan_to_num(h["SPEC2D"].data.astype(float)), np.nan_to_num(h["WHT2D"].data.astype(float))
        c = np.nan_to_num(h["CONTAM2D"].data.astype(float)) if "CONTAM2D" in h else 0.0
        from romanxyz.grism.extract2d import frame_header, frame_indices

        scas = sorted({int(fh["SCA"]) for fh in (frame_header(h, k) for k in frame_indices(h)) if fh is not None and "SCA" in fh})
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = np.nansum((s - c) * w, axis=1) / np.nansum(w, axis=1)
    rows = np.arange(prof.size)
    nominal = (prof.size - 1) / 2.0
    ok = np.isfinite(prof)
    if ok.sum() < 5 or np.nanmax(prof) <= 0:
        return np.nan, np.nan, scas
    from scipy.optimize import curve_fit

    p0 = [np.nanmax(prof), rows[np.nanargmax(prof)], 1.2, np.nanmedian(prof)]
    try:
        p, _ = curve_fit(lambda x, a, m, sg, b: a * np.exp(-0.5 * ((x - m) / sg) ** 2) + b, rows[ok], prof[ok], p0=p0, maxfev=2000)
    except Exception:  # noqa: BLE001
        return np.nan, np.nan, scas
    if not (p[0] > 0 and 0.3 < abs(p[2]) < 5):
        return np.nan, np.nan, scas
    return float(p[1] - nominal), float(abs(p[2])), scas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--min-snr", type=float, default=50.0)
    ap.add_argument("--max-radius", type=float, default=2.5)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    cat = Table.read(a.group / "imaging/catalogs/direct_catalog.ecsv", format="ascii.ecsv")
    sel = (cat["snr"] >= a.min_snr) & (cat["flux_radius"] <= a.max_radius)
    if "saturated" in cat.colnames:
        sel &= ~np.asarray(cat["saturated"], bool)
    ids = set(int(i) for i in cat["ID"][sel])
    rows = []
    for f in sorted((a.group / "grism/extract2d").glob("spec_2d_*_comb.fits")):
        m = re.search(r"_ID(\d+)_comb", f.name)
        if not m or int(m.group(1)) not in ids:
            continue
        off, sig, scas = profile_offset(f)
        rows.append((int(m.group(1)), scas[0] if scas else -1, off, sig))
    t = Table(rows=rows, names=["ID", "sca", "offset_pix", "sigma_pix"], dtype=[int, int, float, float])
    t.write(a.out or a.group / "grism/centring_test.ecsv", format="ascii.ecsv", overwrite=True)
    good = np.isfinite(t["offset_pix"])
    print(f"{len(t)} stars, {good.sum()} fitted")
    for sca in sorted(set(t["sca"])):
        u = t[(t["sca"] == sca) & good]
        if len(u):
            print(f"  SCA{sca:2d}: N {len(u):4d}  median offset {np.median(u['offset_pix']):+5.2f} px  within 1 px {np.mean(np.abs(u['offset_pix']) <= 1):5.1%}")
    u = t[good]
    print(f"  all  : N {len(u):4d}  median offset {np.median(u['offset_pix']):+5.2f} px  within 1 px {np.mean(np.abs(u['offset_pix']) <= 1):5.1%}  (pass > 80 %)")


if __name__ == "__main__":
    main()

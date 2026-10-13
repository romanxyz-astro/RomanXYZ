"""Synthetic Roman imaging photometry for the roman_disperser simulation (photo-z prior tests).

Every source of ``direct_catalog_truth.ecsv`` gets its roman_disperser SED
(0.9-2.1 um, f_lambda) integrated through the eazy-py Roman filter curves of
F106, F129, F158 and F184 (the bands the SEDs cover), with Gaussian noise at a
High Latitude Wide Area Survey-like 5 sigma point-source depth.  Output: ``ID,
f_<band>, e_<band>`` in uJy, the input of ``romanxyz.post.photz``.

    pixi run -e post python scripts/validation/make_rdsim_photometry.py ../test_data/rdsim/direct_catalog_truth.ecsv ../test_data/rdsim/photometry.ecsv
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from astropy.table import Table

#: 5 sigma point-source depths (AB), roughly the HLWAS medium tier.
DEPTH_5SIG = {"F106": 26.5, "F129": 26.4, "F158": 26.3, "F184": 25.8}
C_A_S = 2.99792458e18


def band_flux_ujy(wave_A, flam, filt):
    """Photon-weighted f_nu (uJy) of ``flam`` (erg/s/cm2/A) through an eazy filter."""

    T = np.interp(wave_A, filt.wave, filt.throughput, left=0.0, right=0.0)
    num = np.trapezoid(flam * T * wave_A, wave_A)
    den = np.trapezoid(T * C_A_S / wave_A, wave_A)
    return num / den * 1e29                                   # erg/s/cm2/Hz -> uJy


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("truth")
    ap.add_argument("out")
    ap.add_argument("--catalog-dir", default=os.path.join(os.environ.get("ROMAN_DISPERSER_DATA", "data/roman_disperser"), "catalogs"))
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    import eazy.filters
    import pandas as pd
    import zarr

    from romanxyz.post.photz import FILTER_NUMBER, eazy_data

    res = eazy.filters.FilterFile(str(eazy_data() / "filters" / "FILTER.RES.latest"))
    filters = {b: res[FILTER_NUMBER[b]] for b in DEPTH_5SIG}
    truth = Table.read(args.truth, format="ascii.ecsv")
    meta = pd.read_parquet(Path(args.catalog_dir) / "metadata.parquet")
    store = zarr.open_group(str(Path(args.catalog_dir) / "seds.zarr"), mode="r")
    wave = np.asarray(store["wavelengths"][:], float)
    rows = meta.iloc[np.asarray(truth["truth_id"], int)]
    out = {"ID": np.asarray(truth["ID"], int)}
    flux = {b: np.full(len(truth), np.nan) for b in DEPTH_5SIG}
    for (sim, typ), idx in rows.groupby(["sim", "type"]).indices.items():
        sub = rows.iloc[idx]
        arr = store["star_seds"] if typ == "PSF" else store[f"galaxy_seds/sim_{int(sim):03d}"]
        order = np.argsort(sub["sed_index"].to_numpy())
        seds = np.asarray(arr.get_orthogonal_selection((sub["sed_index"].to_numpy()[order], slice(None))), float)
        seds *= sub["flux_scale"].to_numpy()[order][:, None]
        for b, filt in filters.items():
            flux[b][idx[order]] = [band_flux_ujy(wave, s, filt) for s in seds]
    rng = np.random.default_rng(args.seed)
    for b, depth in DEPTH_5SIG.items():
        sigma = 10 ** (-0.4 * (depth - 23.9)) / 5.0
        out[f"f_{b}"] = (flux[b] + rng.normal(0.0, sigma, len(truth))).astype(np.float32)
        out[f"e_{b}"] = np.full(len(truth), sigma, np.float32)
    t = Table(out)
    t.meta["depth_5sig_ab"] = DEPTH_5SIG
    t.meta["note"] = "synthetic: roman_disperser SEDs through eazy-py Roman filters + Gaussian noise"
    t.write(args.out, format="ascii.ecsv", overwrite=True)
    f158 = -2.5 * np.log10(np.clip(flux["F158"], 1e-6, None)) + 23.9
    print(f"{len(t)} sources; F158 synthetic - truth mag: median {np.nanmedian(f158 - truth['truth_mag']):+.3f}")


if __name__ == "__main__":
    main()

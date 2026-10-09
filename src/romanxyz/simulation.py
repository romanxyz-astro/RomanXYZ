"""Helpers that only apply to simulated data with truth tables (Wang et al. 2022)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.table import Table

from .io import read_mot


def match_catalog_to_truth(catalog: Table, manifest: Table, max_sep_pix: float = 1.0) -> Table:
    """Attach truth NUMBER/Z/MAG/MODIMAGE to catalog rows via each row's source exposure."""

    from scipy.spatial import cKDTree

    from .imaging.workflow import truth_path

    truth_by_key = {str(r["pair_key"]): truth_path(r["truth_file"]) for r in manifest if truth_path(r["truth_file"])}
    out = Table({"ID": catalog["ID"]})
    for name, fill in (("truth_id", -1), ("truth_z", np.nan), ("truth_mag", np.nan), ("truth_star", False), ("truth_sep_pix", np.nan)):
        out[name] = np.full(len(catalog), fill)
    for key in sorted(set(str(v) for v in catalog["src_exposure"])):
        path = truth_by_key.get(key)
        if not path:
            continue
        mot = read_mot(path)
        tree = cKDTree(np.c_[mot["x"], mot["y"]])
        sel = np.where(np.asarray(catalog["src_exposure"]) == key)[0]
        dist, idx = tree.query(np.c_[catalog["x"][sel], catalog["y"][sel]])
        ok = dist <= max_sep_pix
        rows, hit = sel[ok], idx[ok]
        out["truth_id"][rows] = mot["NUMBER"][hit]
        out["truth_z"][rows] = mot["Z"][hit]
        out["truth_mag"][rows] = mot["MAG_F158W"][hit]
        out["truth_star"][rows] = mot["MODIMAGE"][hit] == 1
        out["truth_sep_pix"][rows] = dist[ok]
    return out


# ---------------------------------------------------------------------------
# roman_disperser products -> RomanXYZ inputs
# ---------------------------------------------------------------------------


def disperser_to_rate(grism_fits, sources_parquet, catalog_dir, output_dir, sky: float = 0.6, read_noise: float = 15.0,
                      seed: int = 0) -> dict:
    """Turn one roman_disperser SCA product into a noisy rate image plus WCS.

    roman_disperser writes a noiseless MODEL (e-/s) without sky.  This adds a
    flat sky, Poisson noise over ``EXPTIME`` and Gaussian read noise (e-, per
    exposure), and fits a TAN-SIP WCS to the manifest's undispersed source
    positions so that sky -> pixel matches the optical model exactly.
    """

    import pandas as pd
    from astropy.coordinates import SkyCoord
    from astropy.io import fits
    from astropy.wcs.utils import fit_wcs_from_points

    grism_fits = Path(grism_fits)
    with fits.open(grism_fits) as hdul:
        hdr = hdul[0].header
        model = np.asarray(hdul["MODEL"].data, dtype=np.float64)
    sca, exptime = int(hdr["DETNUM"]), float(hdr["EXPTIME"])
    man = pd.read_parquet(sources_parquet)
    man = man[(man["sca"] == sca) & (man["order"].astype(str) == "1")].drop_duplicates("catalog_index")
    x, y = man["xsca"].to_numpy() - 1.0, man["ysca"].to_numpy() - 1.0  # 1-indexed FITS -> 0-indexed
    wcs = fit_wcs_from_points((x, y), SkyCoord(man["ra"].to_numpy(), man["dec"].to_numpy(), unit="deg"),
                              projection="TAN", sip_degree=3)
    rng = np.random.default_rng(seed + 100 * int(round(float(hdr["WFICENPA"]))) + sca)
    electrons = rng.poisson(np.clip(model + sky, 0, None) * exptime) + rng.normal(0.0, read_noise, model.shape)
    sci = (electrons / exptime).astype(np.float32)  # sky left in: the pipeline removes its own
    err = (np.sqrt(np.clip(model + sky, 0, None) * exptime + read_noise**2) / exptime).astype(np.float32)
    roll = float(hdr["WFICENPA"])
    out = Path(output_dir) / f"rdsim_PA{roll:03.0f}_SCA{sca:02d}_grism_rate.fits"
    out.parent.mkdir(parents=True, exist_ok=True)
    whdr = wcs.to_header(relax=True)
    whdr["RG_WCSFT"] = (True, "WCS fitted to optical-model positions")
    primary = fits.PrimaryHDU()
    for key, val in (("RG_KIND", "grism"), ("RG_SCA", sca), ("RG_FIELD", "RDSIM"), ("RG_ROLL", roll),
                     ("RG_DITH", "0"), ("RG_ELEM", "GRISM"), ("RG_FLAV", "rdsim"), ("EXPTIME", exptime)):
        primary.header[key] = val
    for key in ("WFICENRA", "WFICENDEC", "WFICENPA", "OPTMODEL", "CODEVER"):
        if key in hdr:
            primary.header[key] = hdr[key]
    fits.HDUList([primary, fits.ImageHDU(sci, whdr, name="SCI"), fits.ImageHDU(err, whdr, name="ERR"),
                  fits.ImageHDU(np.zeros(sci.shape, np.uint32), name="DQ")]).writeto(out, overwrite=True)
    man = man.assign(roll=roll)
    return {"rate": out, "sca": sca, "sources": man}


def truth_direct_catalog(manifest_rows, catalog_dir, zeropoint_ab: float = 26.435, exptime_direct: float = 141.0,
                         sky_direct: float = 0.25, read_noise: float = 15.0) -> Table:
    """Direct-image-like catalog from roman_disperser truth (positions, F158, shapes) for the grism stage.

    Kron flux is the true F158 count rate; ``snr`` is the expected point-source
    S/N of a ``exptime_direct`` exposure in a 3.5 px radius aperture.
    """

    import pandas as pd

    meta = pd.read_parquet(Path(catalog_dir) / "metadata.parquet")
    rows = pd.concat(manifest_rows).drop_duplicates("catalog_index")
    m = meta.iloc[rows["catalog_index"].to_numpy()]
    mag = -2.5 * np.log10(rows["F158"].to_numpy())
    rate = 10 ** (-0.4 * (mag - zeropoint_ab))
    npix = np.pi * 3.5**2
    snr = rate * exptime_direct / np.sqrt(rate * exptime_direct + npix * (sky_direct * exptime_direct + read_noise**2))
    r_px = np.asarray(m["half_light_radius"], float) / 0.11
    size = np.sqrt((r_px / 1.18) ** 2 + 0.6**2)  # Gaussian-sigma equivalent including the PSF
    out = Table({
        "ID": np.arange(1, len(rows) + 1), "RA": rows["ra"].to_numpy(), "DEC": rows["dec"].to_numpy(),
        "x": np.full(len(rows), np.nan), "y": np.full(len(rows), np.nan),
        "kron_flux": rate, "kron_fluxerr": rate / np.maximum(snr, 1e-3), "snr": snr, "mag_ab": mag,
        "a": size, "b": size, "theta": np.zeros(len(rows)), "flux_radius": np.maximum(r_px, 0.7),
        "segment_flux": rate, "area": np.full(len(rows), 10.0),
        "src_exposure": [f"RDSIM_roll{float(r):g}_0_SCA{int(s):02d}" for r, s in zip(rows["roll"], rows["sca"])],
    })
    truth = Table({"ID": out["ID"], "truth_id": rows["catalog_index"].to_numpy(), "truth_z": np.asarray(m["z_obs"], float),
                   "truth_mag": mag, "truth_star": (np.asarray(m["type"]) == "PSF"), "truth_sep_pix": np.zeros(len(rows))})
    return out, truth

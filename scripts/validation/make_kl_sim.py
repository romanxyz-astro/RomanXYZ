"""Kinematic-lensing simulation: sheared rotating disks seen at two roll angles (uses roman_disperser).

Each galaxy is a thin exponential disk (scale length r_d, inclination i, major-axis
angle phi) with an arctan rotation curve, lensed by a constant shear (g1, g2) and
emitting Halpha.  The emission is split into velocity slices: every slice is the
part of the sheared image at one line-of-sight velocity, dispersed with the
roman_disperser galaxy disperser (optical model + wavelength-dependent PSFs) at its
Doppler-shifted wavelength.  A faint flat-f_lambda continuum with the same
morphology is added.  Exposures are taken at two roll angles (two dithers each)
of one SCA; noisy and noiseless rate images are written.

Sky coordinates are local offsets (xi, eta) in arcsec, xi towards east, eta towards
north; shear components and the disk angle phi (counter-clockwise from +xi) refer
to these axes.

    pixi run python scripts/validation/make_kl_sim.py ../test_data/kl --n-gal 40
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

SKY, READ_NOISE, EXPTIME = 0.6, 15.0, 301.0
ZP_F158 = 26.435
HALPHA_UM = 0.656461
C_KMS = 299792.458
OVERSAMPLE, NPIX = 4, 40          # stamp: 40 native px (4.4"), 4x oversampled
SIGMA_V = 30.0                    # intrinsic velocity dispersion [km/s]
DV = 15.0                         # velocity-slice width [km/s]
WAVE_CONT = np.arange(0.90, 2.0, 0.0002)


def exposure_wcs(roll_deg: float, dither=(0.0, 0.0)):
    """TAN WCS of the SCA for a telescope roll ``roll_deg`` (rotation of the sky on the detector)."""

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [10.0, 0.0]
    w.wcs.crpix = [2044.5 + dither[0], 2044.5 + dither[1]]
    t = np.deg2rad(roll_deg)
    w.wcs.cd = (0.11 / 3600.0) * np.array([[-np.cos(t), np.sin(t)], [np.sin(t), np.cos(t)]])
    return w


def rotation_velocity(r, v_max, r_t):
    return 2.0 / np.pi * v_max * np.arctan(r / r_t)


def disk_fields(xi, eta, p):
    """Surface brightness (unnormalised) and line-of-sight velocity of the lensed disk at image-plane (xi, eta)."""

    g1, g2 = p["g1"], p["g2"]
    xs = (1 - g1) * xi - g2 * eta          # source plane: x_s = A x_img
    ys = -g2 * xi + (1 + g1) * eta
    c, s = np.cos(p["phi"]), np.sin(p["phi"])
    u = xs * c + ys * s                    # along the major axis
    w = -xs * s + ys * c
    cosi = np.cos(p["inc"])
    r = np.hypot(u, w / cosi)
    sb = np.exp(-r / p["r_d"])
    with np.errstate(invalid="ignore", divide="ignore"):
        cosphi = np.where(r > 0, u / r, 0.0)
    v = rotation_velocity(r, p["v_max"], p["r_t"]) * np.sin(p["inc"]) * cosphi
    return sb, v


def draw_galaxies(rng, n, levels):
    rows = []
    fluxes = np.repeat(levels, int(np.ceil(n / len(levels))))[:n]
    for k in range(n):
        lam = rng.uniform(1.25, 1.75)
        rows.append({"ID": k + 1, "line_flux": fluxes[k], "z": lam / HALPHA_UM - 1, "line_um": lam,
                     "r_d": rng.uniform(0.3, 0.5), "inc": np.deg2rad(rng.uniform(30, 70)), "phi": rng.uniform(0, np.pi),
                     "v_max": rng.uniform(150, 250), "g1": rng.uniform(-0.1, 0.1), "g2": rng.uniform(-0.1, 0.1),
                     "mag": 22.5})
    tab = Table(rows=rows)
    tab["r_t"] = 0.4 * tab["r_d"]
    return tab


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("outdir")
    ap.add_argument("--n-gal", type=int, default=40)
    ap.add_argument("--sca", type=int, default=9)
    ap.add_argument("--rolls", type=float, nargs="+", default=[0.0, 170.0])
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--line-flux", type=float, nargs="+", default=[2.5e-16, 5e-16, 1e-15, 2e-15, 4e-15],
                    help="Halpha flux levels [erg/s/cm^2], equal numbers of galaxies")
    args = ap.parse_args()

    import jax.numpy as jnp
    from roman_disperser import optical_model_jax as omj, paths, psf_model
    from roman_disperser.elements import GRISM
    from roman_disperser.galaxy_disperser import make_galaxy_disperser
    from roman_disperser.optical_model import RomanOpticalModel

    from romanxyz.grism.sensitivity import Sensitivity

    out = Path(args.outdir)
    for d in ("noisy", "noiseless"):
        (out / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    gals = draw_galaxies(rng, args.n_gal, args.line_flux)
    # one row of galaxies through the SCA centre, 72 px apart: their traces never overlap, at either roll
    x_ref = np.linspace(2044 - 36 * (args.n_gal - 1), 2044 + 36 * (args.n_gal - 1), args.n_gal)
    ra, dec = exposure_wcs(0.0).all_pix2world(x_ref, np.full(args.n_gal, 2043.5), 0)
    gals["RA"], gals["DEC"] = ra, dec

    model = RomanOpticalModel(str(paths.optical_model_path()))
    opt = omj.make_sca_payload(model, sca=args.sca, order="1")
    psf = psf_model.get_or_make_psf_payload(detector=f"WFI{args.sca:02d}", order="1", element=GRISM,
                                            cache_dir=str(paths.psf_cache_dir()), verbose=False)
    disperse = make_galaxy_disperser(psf, opt)
    sens = Sensitivity({"backend": "optical_model"})
    sens_cont = sens(args.sca, WAVE_CONT) * np.gradient(WAVE_CONT) * 1e4
    n_line = 161

    offs = (np.arange(NPIX * OVERSAMPLE) - (NPIX * OVERSAMPLE - 1) / 2.0) / OVERSAMPLE   # native-pixel offsets
    dyy, dxx = np.meshgrid(offs, offs, indexing="ij")                                        # image[iy, ix]
    exposures = [(roll, d) for roll in args.rolls for d in ((0.0, 0.0), tuple(rng.uniform(-4, 4, 2)))]
    for e, (roll, dith) in enumerate(exposures):
        wcs = exposure_wcs(roll, dith)
        image = jnp.zeros((4088, 4088), dtype=jnp.float32)
        for g in gals:
            x0, y0 = wcs.all_world2pix(g["RA"], g["DEC"], 0)
            jac = wcs.pixel_scale_matrix * 3600.0          # d(xi, eta)/d(x, y), arcsec/px (xi = east at Dec 0)
            xi = jac[0, 0] * dxx + jac[0, 1] * dyy
            eta = jac[1, 0] * dxx + jac[1, 1] * dyy
            sb, v = disk_fields(xi, eta, g)
            sb = sb / sb.sum()
            x1, y1 = float(x0) + 1.0, float(y0) + 1.0                           # roman_disperser: 1-indexed
            # continuum: flat f_lambda at the F158 magnitude, same morphology
            flam = 10 ** (-0.4 * (g["mag"] + 48.6)) * 2.998e18 / 15800.0 ** 2
            image = disperse(jnp.asarray(sb, jnp.float32), x1, y1, jnp.asarray(flam * sens_cont, jnp.float32),
                             jnp.asarray(WAVE_CONT), image)
            # emission line: velocity slices
            lam0 = g["line_um"]
            wl = np.linspace(lam0 * (1 - 600 / C_KMS), lam0 * (1 + 600 / C_KMS), n_line)
            dwl_A = np.gradient(wl) * 1e4
            s_line = sens(args.sca, wl)
            v_edges = np.arange(np.floor(v.min() / DV) * DV - 3 * SIGMA_V, v.max() + 3 * SIGMA_V + DV, DV)
            for vk in 0.5 * (v_edges[1:] + v_edges[:-1]):
                wgt = sb * np.exp(-0.5 * ((v - vk) / SIGMA_V) ** 2)
                wgt *= DV / (np.sqrt(2 * np.pi) * SIGMA_V)
                frac = wgt.sum()
                if frac < 1e-5:
                    continue
                lam_k = lam0 * (1 + vk / C_KMS)
                prof = np.exp(-0.5 * ((wl - lam_k) / (lam0 * DV / C_KMS / 2.0)) ** 2)
                prof /= (prof * dwl_A).sum()
                counts = g["line_flux"] * frac * prof * s_line * dwl_A
                image = disperse(jnp.asarray(wgt / frac, jnp.float32), x1, y1, jnp.asarray(counts, jnp.float32),
                                 jnp.asarray(wl), image)
        rate = np.asarray(image, dtype=np.float64)
        err = (np.sqrt((rate + SKY) * EXPTIME + READ_NOISE ** 2) / EXPTIME).astype(np.float32)
        noisy = (rng.poisson(np.clip(rate + SKY, 0, None) * EXPTIME) + rng.normal(0, READ_NOISE, rate.shape)) / EXPTIME
        hdr = wcs.to_header()
        for kind, sci in (("noisy", noisy), ("noiseless", rate + SKY)):
            primary = fits.PrimaryHDU()
            for key, val in (("RG_KIND", "grism"), ("RG_SCA", args.sca), ("RG_FIELD", "KL"), ("RG_ROLL", float(roll)),
                             ("RG_DITH", f"e{e}"), ("RG_ELEM", "GRISM"), ("RG_FLAV", "klsim"), ("EXPTIME", EXPTIME)):
                primary.header[key] = val
            fits.HDUList([primary, fits.ImageHDU(sci.astype(np.float32), hdr, name="SCI"), fits.ImageHDU(err, hdr, name="ERR"),
                          fits.ImageHDU(np.zeros(sci.shape, np.uint32), name="DQ")]).writeto(
                out / kind / f"kl_e{e}_SCA{args.sca:02d}_grism_rate.fits", overwrite=True)
        print(f"exposure {e}: roll {roll:g}, dither ({dith[0]:+.2f}, {dith[1]:+.2f})", flush=True)

    rate = 10 ** (-0.4 * (gals["mag"] - ZP_F158))
    cat = Table({"ID": gals["ID"], "RA": gals["RA"], "DEC": gals["DEC"], "x": np.zeros(len(gals)), "y": np.zeros(len(gals)),
                 "kron_flux": rate, "kron_fluxerr": rate / 100.0, "snr": np.full(len(gals), 100.0), "mag_ab": gals["mag"],
                 "a": gals["r_d"] / 0.11, "b": gals["r_d"] / 0.11 * np.cos(gals["inc"]), "theta": np.pi - gals["phi"],   # roll-0 detector frame (x points west)
                 "flux_radius": 1.68 * gals["r_d"] / 0.11, "segment_flux": rate, "area": np.full(len(gals), 50.0),
                 "src_exposure": ["kl"] * len(gals)})
    cat.write(out / "direct_catalog.ecsv", format="ascii.ecsv", overwrite=True)
    truth = gals.copy()
    truth.meta["rolls"] = [float(r) for r, _ in exposures]
    truth.write(out / "truth.ecsv", format="ascii.ecsv", overwrite=True)
    print(f"{len(gals)} galaxies, {len(exposures)} exposures -> {out}")


if __name__ == "__main__":
    main()

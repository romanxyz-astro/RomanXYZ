"""Injection simulation for wavelength, noise and flux tests (uses roman_disperser).

A grid of point sources and exponential disks, each with a flat f_lambda
continuum plus one Gaussian emission line of known wavelength and flux, is
dispersed with the roman_disperser optical model and wavelength-dependent PSFs
into ``--n-exp`` dithered exposures of one SCA at each roll angle in ``--rolls``.
Blank positions (no source) are added to the catalog for pure-noise extractions.
For every exposure two rate images are written -- noisy (sky + Poisson + read
noise) and noiseless -- so per-pixel pulls ``(noisy - noiseless) / err`` can be
formed (``--noisy-only`` skips the noiseless copy).  ``--direct`` also writes an
F158 direct image for every exposure (same pointing; Gaussian PSF) and a
reference star list for the astrometry step.

    pixi run python scripts/validation/make_injection_sim.py OUTDIR --sca 9 --n-exp 6
    pixi run python scripts/validation/make_injection_sim.py OUTDIR --n-exp 1 --rolls 0 170 --noisy-only --direct
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

SKY = 0.6           # e-/s/pix
READ_NOISE = 15.0   # e- per exposure
EXPTIME = 301.0
ZP_F158 = 26.435
SKY_DIRECT, EXPTIME_DIRECT = 0.25, 141.0   # F158 direct image: e-/s/pix, s
PSF_SIGMA_DIRECT = 0.6                     # Gaussian approximation of the F158 PSF [px]
WAVE = np.arange(0.90, 2.0, 0.0002)  # um, 2 A sampling


def base_wcs(sca_center=(10.0, 0.0), roll_deg: float = 0.0, dither=(0.0, 0.0)):
    """TAN WCS of the SCA; ``roll_deg`` rotates the sky on the detector (0 = north along +y, east along -x)."""

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = list(sca_center)
    w.wcs.crpix = [2044.5 + dither[0], 2044.5 + dither[1]]
    t = np.deg2rad(roll_deg)
    w.wcs.cd = (0.11 / 3600) * np.array([[-np.cos(t), np.sin(t)], [np.sin(t), np.cos(t)]])
    return w


def scene(rng, n_cols=11, rows=(1150.0, 2300.0, 3450.0)):
    """Source and blank positions (0-indexed pixels of the reference exposure) and properties."""

    out = []
    xs = np.linspace(350, 3700, n_cols)
    sid = 1
    for r, y in enumerate(rows):
        for c, x in enumerate(xs):
            kind = "point" if (r + c) % 2 == 0 else "disk"
            z = rng.uniform(0.7, 1.75)
            lam = 0.656461 * (1 + z)
            out.append({"ID": sid, "kind": kind, "x": x + rng.uniform(-20, 20), "y": y + rng.uniform(-20, 20),
                        "mag": rng.uniform(20.5, 22.5), "line_um": lam, "line_flux": 10 ** rng.uniform(-16.0, -15.2),
                        "r_e_arcsec": 0.0 if kind == "point" else rng.uniform(0.15, 0.35), "ba": 1.0 if kind == "point" else rng.uniform(0.4, 1.0),
                        "pa_deg": rng.uniform(0, 180), "z": z})
            sid += 1
            # a blank position half-way to the next column (traces are ~+-15 px wide)
            out.append({"ID": sid, "kind": "blank", "x": x + 150.0, "y": y + 300.0, "mag": 99.0, "line_um": np.nan,
                        "line_flux": 0.0, "r_e_arcsec": 0.0, "ba": 1.0, "pa_deg": 0.0, "z": np.nan})
            sid += 1
    return Table(rows=out)


def source_flambda(row):
    """f_lambda (erg/s/cm^2/A) on WAVE: flat-f_lambda continuum at the F158 magnitude plus a Gaussian line."""

    fnu = 10 ** (-0.4 * (row["mag"] + 48.6))
    cont = fnu * 2.998e18 / (15800.0 ** 2)
    sigma_a = 3.0  # ~ 50 km/s intrinsic; far below the ~22 A resolution
    line = row["line_flux"] / (np.sqrt(2 * np.pi) * sigma_a) * np.exp(-0.5 * ((WAVE * 1e4 - row["line_um"] * 1e4) / sigma_a) ** 2)
    return cont, cont + line


def disk_image(row, oversample=4, npix=30, to_ref=None):
    """Normalised exponential disk on the PSF payload's oversampled grid.

    The disk shape (``pa_deg``, ``ba``) is defined in the roll-0 detector frame;
    ``to_ref`` maps this exposure's pixel offsets into that frame.
    """

    to_ref = np.eye(2) if to_ref is None else to_ref
    n = npix * oversample
    yy, xx = (np.mgrid[0:n, 0:n] - (n - 1) / 2.0) / oversample  # native pixels
    xx, yy = to_ref[0, 0] * xx + to_ref[0, 1] * yy, to_ref[1, 0] * xx + to_ref[1, 1] * yy
    pa = np.deg2rad(row["pa_deg"])
    u = xx * np.cos(pa) + yy * np.sin(pa)
    v = (-xx * np.sin(pa) + yy * np.cos(pa)) / row["ba"]
    r_e_pix = row["r_e_arcsec"] / 0.11
    img = np.exp(-1.678 * np.hypot(u, v) / r_e_pix)
    return (img / img.sum()).astype(np.float32)


def direct_stamp(row, x, y, to_ref, npix=31, oversample=4):
    """F158 image of one source (e-/s) on an ``npix`` native-pixel stamp, and the stamp's lower-left pixel."""

    from scipy.ndimage import gaussian_filter

    x0, y0 = int(np.rint(x)) - npix // 2, int(np.rint(y)) - npix // 2
    n = npix * oversample
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) / oversample - 0.5          # native-pixel coordinates in the stamp
    dx, dy = xx - (x - x0), yy - (y - y0)
    if row["kind"] == "point":
        img = np.zeros((n, n))
        img[int(np.clip(np.rint((y - y0 + 0.5) * oversample - 0.5), 0, n - 1)),
            int(np.clip(np.rint((x - x0 + 0.5) * oversample - 0.5), 0, n - 1))] = 1.0
    else:
        u_, v_ = to_ref[0, 0] * dx + to_ref[0, 1] * dy, to_ref[1, 0] * dx + to_ref[1, 1] * dy
        pa = np.deg2rad(row["pa_deg"])
        u = u_ * np.cos(pa) + v_ * np.sin(pa)
        v = (-u_ * np.sin(pa) + v_ * np.cos(pa)) / row["ba"]
        img = np.exp(-1.678 * np.hypot(u, v) / (row["r_e_arcsec"] / 0.11))
    img = gaussian_filter(img, PSF_SIGMA_DIRECT * oversample, mode="constant")
    img = img.reshape(npix, oversample, npix, oversample).sum(axis=(1, 3))
    return img / img.sum() * 10 ** (-0.4 * (row["mag"] - ZP_F158)), x0, y0


def write_direct(out, e, roll, dither, sca, tab, w, to_ref, rng):
    """Noisy F158 direct rate image for exposure ``e``, paired with the grism exposure by its labels."""

    image = np.zeros((4088, 4088))
    xs, ys = w.all_world2pix(tab["RA"], tab["DEC"], 0)
    for row, x, y in zip(tab, xs, ys):
        if row["kind"] == "blank" or not (20 < x < 4068 and 20 < y < 4068):
            continue
        stamp, x0, y0 = direct_stamp(row, float(x), float(y), to_ref)
        image[y0:y0 + stamp.shape[0], x0:x0 + stamp.shape[1]] += stamp
    err = (np.sqrt((image + SKY_DIRECT) * EXPTIME_DIRECT + READ_NOISE ** 2) / EXPTIME_DIRECT).astype(np.float32)
    sci = (rng.poisson((image + SKY_DIRECT) * EXPTIME_DIRECT) + rng.normal(0, READ_NOISE, image.shape)) / EXPTIME_DIRECT
    primary = fits.PrimaryHDU()
    for key, val in (("RG_KIND", "direct"), ("RG_SCA", sca), ("RG_FIELD", "INJECT"), ("RG_ROLL", float(roll)),
                     ("RG_DITH", f"e{e}"), ("RG_ELEM", "F158"), ("RG_FLAV", "injection"), ("EXPTIME", EXPTIME_DIRECT),
                     ("DITHX", dither[0]), ("DITHY", dither[1])):
        primary.header[key] = val
    hdr = w.to_header()
    fits.HDUList([primary, fits.ImageHDU(sci.astype(np.float32), hdr, name="SCI"), fits.ImageHDU(err, hdr, name="ERR"),
                  fits.ImageHDU(np.zeros(sci.shape, np.uint32), name="DQ")]).writeto(
        out / "noisy" / f"inject_e{e}_SCA{sca:02d}_direct_rate.fits", overwrite=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("outdir")
    ap.add_argument("--sca", type=int, default=9)
    ap.add_argument("--n-exp", type=int, default=6, help="dithered exposures per roll angle")
    ap.add_argument("--rolls", type=float, nargs="+", default=[0.0], help="telescope roll angles [deg]")
    ap.add_argument("--noisy-only", action="store_true", help="do not write the noiseless copies")
    ap.add_argument("--direct", action="store_true", help="also write F158 direct images (noisy) and reference stars")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    import jax.numpy as jnp
    from roman_disperser import optical_model_jax as omj, paths, psf_model
    from roman_disperser.elements import GRISM
    from roman_disperser.galaxy_disperser import make_galaxy_disperser
    from roman_disperser.optical_model import RomanOpticalModel
    from roman_disperser.star_disperser import make_star_disperser

    from romanxyz.grism.sensitivity import Sensitivity

    out = Path(args.outdir)
    kinds = ("noisy",) if args.noisy_only else ("noisy", "noiseless")
    for kind in kinds:
        (out / kind).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    tab = scene(rng)
    w0 = base_wcs()
    sky = w0.pixel_to_world(tab["x"], tab["y"])
    tab["RA"], tab["DEC"] = sky.ra.deg, sky.dec.deg

    model = RomanOpticalModel(str(paths.optical_model_path()))
    opt = omj.make_sca_payload(model, sca=args.sca, order="1")
    psf = psf_model.get_or_make_psf_payload(detector=f"WFI{args.sca:02d}", order="1", element=GRISM,
                                            cache_dir=str(paths.psf_cache_dir()), verbose=False)
    star = make_star_disperser(psf, opt)
    gal = make_galaxy_disperser(psf, opt)
    sens = Sensitivity({"backend": "optical_model"})(args.sca, WAVE)
    dlam = np.gradient(WAVE) * 1e4
    wl = jnp.asarray(WAVE)

    exposures = [(roll, d) for roll in args.rolls
                 for d in [(0.0, 0.0)] + [tuple(rng.uniform(-6, 6, 2)) for _ in range(args.n_exp - 1)]]
    for e, (roll, (ddx, ddy)) in enumerate(exposures):
        w = base_wcs(roll_deg=roll, dither=(ddx, ddy))
        to_ref = np.linalg.solve(w0.wcs.cd, w.wcs.cd)          # this exposure's pixels -> roll-0 pixels
        xs, ys = w.all_world2pix(tab["RA"], tab["DEC"], 0)
        image = jnp.zeros((4088, 4088), dtype=jnp.float32)
        for row, x, y in zip(tab, xs, ys):
            if row["kind"] == "blank" or not (-50 < x < 4138 and -1100 < y < 5188):
                continue
            _, flam = source_flambda(row)
            counts = jnp.asarray(flam * sens * dlam, dtype=jnp.float32)
            x1, y1 = float(x) + 1.0, float(y) + 1.0  # 1-indexed FITS
            if row["kind"] == "point":
                image = star(x1, y1, wl, counts, image)
            else:
                image = gal(jnp.asarray(disk_image(row, to_ref=to_ref)), x1, y1, counts, wl, image)
        model_rate = np.asarray(image, dtype=np.float64)
        hdr = w.to_header()
        hdr["RG_WCSFT"] = (True, "WCS defined with the injection scene")
        err = (np.sqrt((model_rate + SKY) * EXPTIME + READ_NOISE ** 2) / EXPTIME).astype(np.float32)
        noisy = (rng.poisson(np.clip(model_rate + SKY, 0, None) * EXPTIME) + rng.normal(0, READ_NOISE, model_rate.shape)) / EXPTIME
        for kind, sci in (("noisy", noisy), ("noiseless", model_rate + SKY))[:len(kinds)]:
            primary = fits.PrimaryHDU()
            for key, val in (("RG_KIND", "grism"), ("RG_SCA", args.sca), ("RG_FIELD", "INJECT"), ("RG_ROLL", float(roll)),
                             ("RG_DITH", f"e{e}"), ("RG_ELEM", "GRISM"), ("RG_FLAV", "injection"), ("EXPTIME", EXPTIME),
                             ("DITHX", ddx), ("DITHY", ddy)):
                primary.header[key] = val
            fits.HDUList([primary, fits.ImageHDU(sci.astype(np.float32), hdr, name="SCI"), fits.ImageHDU(err, hdr, name="ERR"),
                          fits.ImageHDU(np.zeros(sci.shape, np.uint32), name="DQ")]).writeto(
                out / kind / f"inject_e{e}_SCA{args.sca:02d}_grism_rate.fits", overwrite=True)
        if args.direct:
            write_direct(out, e, roll, (ddx, ddy), args.sca, tab, w, to_ref, rng)
        print(f"exposure {e}: roll {roll:g} deg, dither ({ddx:+.2f}, {ddy:+.2f}) px", flush=True)

    # direct catalog for the pipeline (sources keep high S/N so they are all extracted; blanks too)
    rate = np.where(tab["kind"] == "blank", 1e-3, 10 ** (-0.4 * (tab["mag"] - ZP_F158)))
    r_px = np.maximum(np.asarray(tab["r_e_arcsec"]) / 0.11, 0.7)
    size = np.sqrt((np.asarray(tab["r_e_arcsec"]) / 0.11 / 1.18) ** 2 + 0.6 ** 2)
    cat = Table({"ID": tab["ID"], "RA": tab["RA"], "DEC": tab["DEC"], "x": tab["x"], "y": tab["y"], "kron_flux": rate,
                 "kron_fluxerr": rate / 100.0, "snr": np.full(len(tab), 100.0), "mag_ab": tab["mag"], "a": size,
                 "b": size * np.asarray(tab["ba"]), "theta": np.deg2rad(np.asarray(tab["pa_deg"])), "flux_radius": r_px,
                 "segment_flux": rate, "area": np.full(len(tab), 10.0), "src_exposure": ["inject"] * len(tab)})
    cat.write(out / "direct_catalog.ecsv", format="ascii.ecsv", overwrite=True)
    truth = tab.copy()
    truth["cont_flam_1e17"] = [source_flambda(r)[0] / 1e-17 if r["kind"] != "blank" else 0.0 for r in tab]
    truth.meta["dithers"] = [list(map(float, d)) for _, d in exposures]
    truth.meta["rolls"] = [float(r) for r, _ in exposures]
    truth.write(out / "truth.ecsv", format="ascii.ecsv", overwrite=True)
    # minimal truth table in the layout the pipeline's plots/validation expect
    Table({"ID": tab["ID"], "truth_id": tab["ID"], "truth_z": tab["z"], "truth_mag": tab["mag"],
           "truth_star": tab["kind"] == "point", "truth_sep_pix": np.zeros(len(tab))}).write(
        out / "direct_catalog_truth.ecsv", format="ascii.ecsv", overwrite=True)
    if args.direct:
        # astrometric reference (Gaia stands in for real data): the point sources
        stars = tab[tab["kind"] == "point"]
        Table({"ra": stars["RA"], "dec": stars["DEC"]}).write(out / "reference_stars.ecsv", format="ascii.ecsv", overwrite=True)
    print(f"{len(tab)} catalog entries ({int(np.sum(tab['kind'] != 'blank'))} sources) -> {out}")


if __name__ == "__main__":
    main()

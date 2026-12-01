"""RomanXYZ quick start: simulate one SCA at two roll angles, reduce it step by step, and look at the products.

    pixi run fetch-simdata --sca 9                          # once: roman_disperser catalog + PSFs for SCA 9
    pixi run python examples/quickstart/run_quickstart.py

The input is a simulated pointing of one detector (SCA 9) observed at two roll
angles (0 and 170 deg).  Each roll has a grism exposure and an F158 direct image
of 33 galaxies and stars with known emission lines.  The script then runs the
whole RomanXYZ chain one step at a time, exactly as ``romanxyz reduce`` would:

    imaging:  prepare -> astrometry -> catalog            (direct images -> source catalog)
    grism:    prepare -> source-lists -> tracecal -> contamination
              -> extract2d -> extract1d -> line-search -> stamps -> linemaps -> plots

Everything is written to examples/quickstart/output/ (git-ignored):

    output/sim/                  simulated rate images (grism + direct), truth table, reference stars
    output/work/                 the reduction (same layout as any RomanXYZ run)
    output/quickstart_summary.png

About one minute on a workstation; the first roman_disperser call compiles for ~20 s.
"""

from __future__ import annotations

import argparse
import glob
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table

from romanxyz.config import load_config
from romanxyz.grism.extract1d import read_1d_spectrum
from romanxyz.grism.extract2d import frame_count, frame_header
from romanxyz.grism.spec2d import open_2d
from romanxyz.grism.workflow import run_grism_group
from romanxyz.imaging.workflow import run_imaging_group
from romanxyz.reduce import scan

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / "output"
SCA = 9
ROLLS = (0, 170)

IMAGING_STEPS = [
    ("prepare", "subtract the sky from each direct image (Background2D)", "imaging/prepared/*_bkgsub.fits"),
    ("astrometry", "match stars to the reference catalog and correct the WCS", "imaging/astrometry/astrometry_offsets.ecsv"),
    ("catalog", "detect sources with SEP in each direct image; merge into one catalog", "imaging/catalogs/direct_catalog.ecsv"),
]
GRISM_STEPS = [
    ("prepare", "subtract the sky from each grism exposure (Background2D)", "grism/prepared/*_prep.fits"),
    ("source-lists", "project the catalog into each exposure; keep sources whose trace lands on the SCA",
     "grism/source_lists/*_sources.ecsv"),
    ("tracecal", "skipped here (self_calibrate: false): the simulation uses the exact trace model", None),
    ("contamination", "model every source's traces: its direct-image cutout dispersed, bright spectra refined", "grism/prepared/*_contam.fits"),
    ("extract2d", "cut 2-D spectra along each trace; flux-calibrate; coadd per roll angle and over all exposures",
     "grism/extract2d/spec_2d_*.fits"),
    ("extract1d", "boxcar (+-2 px) and optimal 1-D spectra with errors and covariances", "grism/extract1d/spec_1d_*.dat"),
    ("line-search", "find emission lines and identify the redshift", "grism/line_search/line_candidates.ecsv"),
    ("stamps", "51x51 native-pixel stamps at each emission line, per exposure, for kinematic fits",
     "grism/stamps/stamps_*.fits"),
    ("linemaps", "emission-line maps on the sky from the stamps, all exposures combined", "grism/linemaps/linemap_*.fits"),
    ("plots", "diagnostic figure for each line candidate", "grism/plots/*.png"),
]


def banner(text):
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}", flush=True)


def simulate():
    """Step 0: the input -- one SCA, a grism exposure and an F158 direct image at each of two roll angles."""

    banner("0. simulate: 33 sources with emission lines on SCA 9; grism + F158 direct image at roll 0 and 170 deg")
    sim = OUT / "sim"
    if len(glob.glob(str(sim / "noisy" / "*_rate.fits"))) == 2 * len(ROLLS):
        print(f"   using the existing simulation in {sim.relative_to(REPO)}")
        return
    cmd = [sys.executable, str(REPO / "scripts/validation/make_injection_sim.py"), str(sim), "--sca", str(SCA),
           "--n-exp", "1", "--rolls", *map(str, ROLLS), "--noisy-only", "--direct"]
    print("   python " + " ".join(str(Path(c).relative_to(REPO)) if c.startswith(str(REPO)) else c for c in cmd[1:]), flush=True)
    subprocess.run(cmd, check=True)


def run_step(chain, manifest, config, step, what, pattern, root, n_workers, number):
    banner(f"{number}. {chain} {step}: {what}")
    t0 = time.time()
    if chain == "imaging":
        res = run_imaging_group(manifest, config["output_root"], config, step=step, overwrite=True, n_workers=n_workers)
    else:
        res = run_grism_group(manifest, config["output_root"], config, step=step, overwrite=True, n_workers=n_workers)
    if pattern is None:
        print("   skipped")
        return
    for row in res.get("status", [])[-1:]:
        print(f"   status: {row['status']}  {row['notes'][:100]}")
    if pattern:
        files = sorted(glob.glob(str(root / pattern)))
        print(f"   {len(files)} file(s), e.g. {Path(files[0]).relative_to(OUT) if files else '-'}   ({time.time() - t0:.1f} s)")


def reduce(config, n_workers):
    """Steps 1-12: the RomanXYZ chain, one step at a time (``romanxyz reduce`` runs the same)."""

    banner("1. scan + group: read the headers of all input rate images, pair grism with direct, group by field")
    group_id, manifest_path = next(iter(scan(config).items()))
    manifest = Table.read(manifest_path, format="ascii.ecsv")
    print(manifest["filename", "kind", "sca", "roll", "dither", "pair_key"])
    root = Path(config["output_root"]) / group_id
    k = 2
    for step, what, pattern in IMAGING_STEPS:
        run_step("imaging", manifest, config, step, what, pattern, root, n_workers, k)
        k += 1
    for step, what, pattern in GRISM_STEPS:
        run_step("grism", manifest, config, step, what, pattern, root, n_workers, k)
        k += 1
    return root


def match_truth(root):
    """Attach the simulation truth to the detected catalog (nearest injected source within 0.3")."""

    cat = Table.read(root / "imaging/catalogs/direct_catalog.ecsv", format="ascii.ecsv")
    truth = Table.read(OUT / "sim" / "truth.ecsv", format="ascii.ecsv")
    truth = truth[truth["kind"] != "blank"]
    idx, sep, _ = SkyCoord(cat["RA"], cat["DEC"], unit="deg").match_to_catalog_sky(SkyCoord(truth["RA"], truth["DEC"], unit="deg"))
    ok = sep.arcsec < 0.3
    out = Table({"ID": cat["ID"][ok], "truth_row": idx[ok]})
    return cat, truth, {int(i): truth[int(r)] for i, r in zip(out["ID"], out["truth_row"])}


def summarize(root):
    banner("results")
    cat, truth, by_id = match_truth(root)
    print(f"   direct catalog: {len(cat)} detections; {len(by_id)} of {len(truth)} injected sources detected")
    cand = Table.read(root / "grism/line_search/line_candidates.ecsv", format="ascii.ecsv")
    rows = []
    for c in cand:
        t = by_id.get(int(c["ID"]))
        z_true = float(t["z"]) if t is not None else np.nan
        rows.append((int(c["ID"]), t["kind"] if t is not None else "-", float(c["z"]), z_true, float(c["snr"]), bool(c["clean"]),
                     bool(abs(c["z"] - z_true) / (1 + z_true) < 0.005) if t is not None else False))
    res = Table(rows=rows, names=["ID", "kind", "z_pipe", "z_true", "snr", "clean", "correct"])
    res.sort("ID")
    for name in ("z_pipe", "z_true", "snr"):
        res[name].info.format = ".3f" if name != "snr" else ".1f"
    res.pprint(max_lines=-1)
    print(f"\n   {int(res['correct'].sum())} of {len(truth)} injected emission-line sources have a correct redshift; "
          f"{int((~res['correct']).sum())} candidates are wrong or unmatched")

    ok = res[res["correct"] & (res["kind"] == "disk")]
    def extended(i):         # the figure shows per-roll coadds, which compact sources (EXTENDED = F) do not keep
        f = glob.glob(str(root / f"grism/extract2d/spec_2d_*_ID{int(i)}_comb.fits"))
        return bool(f) and bool(fits.getheader(f[0]).get("EXTENDED", True))

    ok = ok[[extended(i) for i in ok["ID"]]] if len(ok) else ok
    sid = int(ok["ID"][np.argmax(ok["snr"])]) if len(ok) else int(res["ID"][np.argmax(res["snr"])])
    f2 = glob.glob(str(root / f"grism/extract2d/spec_2d_*_ID{sid}_comb.fits"))[0]
    f1 = glob.glob(str(root / f"grism/extract1d/spec_1d_*_ID{sid}_comb.dat"))[0]
    with fits.open(f2) as h:
        print(f"\n   {Path(f2).name}: {h[0].header['N_COADD']} exposures, {h[0].header['N_ROLL']} roll angles; extensions:")
        print("   " + " ".join(x.name for x in h))
    stp = glob.glob(str(root / f"grism/stamps/stamps_*_ID{sid}.fits"))
    if stp:
        sys.path.insert(0, str(REPO / "src" / "romanxyz"))
        from stamp_reader import read_stamps

        prod = read_stamps(stp[0])
        print(f"\n   {Path(stp[0]).name}: z = {prod.header['Z']:.3f}, {len(prod.stamps)} native stamps ({', '.join(prod.lines)}):")
        for st in prod.stamps:
            data, var, mask = st.combined()             # SCI - CONTAM - CONT and its variance
            yy, xx = np.mgrid[:data.shape[0], :data.shape[1]]
            ap = mask & (np.hypot(xx - st.line_pixel[0], yy - st.line_pixel[1]) <= 4)
            snr = np.sum(data[ap]) / np.sqrt(np.sum(var[ap]))
            print(f"     exposure {st.meta['exposure']} roll {st.meta['roll']:5.1f}  {st.meta['line']:<10s} at detector "
                  f"({st.meta['xline']:.1f}, {st.meta['yline']:.1f}); line S/N (r < 4 px) {snr:5.1f}")
    make_figure(root, sid, by_id[sid], f2, f1, res)


def make_figure(root, sid, t, f2, f1, res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 14))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.35, 0.9, 0.9], hspace=0.42, wspace=0.32)
    lam0 = float(t["line_um"])
    with open_2d(f2) as h:
        hdrs = [frame_header(h, i) for i in range(frame_count(h))]
        frames = [(fh["DATAPATH"], fh["X0"], fh["Y0"], fh["ROLL"]) for fh in hdrs]
        for k, (name, x0, y0, roll) in enumerate(frames[:2]):
            # same detector region in the direct image and in the grism exposure of this roll:
            # the order-1 trace runs from ~900 px below to ~200 px above the source position along y
            xa, xb = int(max(x0 - 120, 0)), int(min(x0 + 120, 4088))
            ya, yb = int(max(y0 - 1000, 0)), int(min(y0 + 300, 4088))
            direct = sorted(glob.glob(str(root / "imaging/prepared" / name.replace("_grism_rate_prep.fits", "_direct_rate_bkgsub.fits"))))
            for j, (path, label) in enumerate(((direct[0] if direct else None, "F158 direct image"),
                                               (root / "grism/prepared" / name, "grism exposure (dispersed)"))):
                ax = fig.add_subplot(gs[0, 2 * k + j])
                if path is None:
                    ax.axis("off")
                    continue
                cut = fits.getdata(path, "SCI")[ya:yb, xa:xb]
                lo, hi = np.percentile(cut, [5, 99.9 if j == 0 else 99.8])
                ax.imshow(cut, origin="lower", cmap="Greys", aspect="auto", extent=[xa, xb, ya, yb], vmin=lo, vmax=hi)
                ax.plot(x0, y0, "o", mfc="none", mec="#eb6834", ms=10, mew=1.4)
                if j == 0:  # zoom on the source itself
                    ins = ax.inset_axes([0.55, 0.04, 0.42, 0.3])
                    zx, zy = int(round(x0)), int(round(y0))
                    stamp = fits.getdata(path, "SCI")[zy - 12:zy + 13, zx - 12:zx + 13]
                    ins.imshow(stamp, origin="lower", cmap="Greys", extent=[zx - 12.5, zx + 12.5, zy - 12.5, zy + 12.5],
                               vmin=np.percentile(stamp, 5), vmax=stamp.max())
                    ins.set_xticks([])
                    ins.set_yticks([])
                    ins.set_title("±12 px", fontsize=8, pad=2)
                if j == 1:
                    ax.axhline(np.interp(lam0, h[f"WAVE-{k}"].data["wavelength"], h[f"WAVE-{k}"].data["ys"]), color="#2a78d6", lw=0.8, ls=":")
                ax.set_title(f"roll {roll:.0f}°: {label}" + ("\n○ source, ··· its Hα row" if j else f"\n○ source ID {sid}"),
                             fontsize=10, loc="left")
                ax.set_xlabel("x [px]")
                if j == 0:
                    ax.set_ylabel("y [px]  (dispersion direction)")

        def panel(ax, name, title):
            if name[7:].isdigit():
                wv = h[f"WAVE-{name[7:]}"].data["wavelength"]
            else:
                wv = h[name].header["WAVE_1"] + np.arange(h[name].data.shape[1]) * h[name].header["D_WAVE"]
            sel = np.abs(wv - lam0) < 0.008
            d = h[name].data[:, sel]
            ax.imshow(d, origin="lower", aspect="auto", cmap="viridis", extent=[(wv[sel][0] - lam0) * 1e4, (wv[sel][-1] - lam0) * 1e4, -10, 10],
                      vmin=np.nanpercentile(d, 2), vmax=np.nanpercentile(d, 99.7))
            ax.set_title(title, fontsize=10, loc="left")
            ax.set_xlabel("λ − λ(Hα) [Å]")
            ax.set_ylabel("Δx [px]")

        panel(fig.add_subplot(gs[1, 0]), "LINE2D-0", "2-D: exposure 0 (LINE2D-0)")
        panel(fig.add_subplot(gs[1, 1]), "LINE2D-ROLL1", f"2-D: coadd at roll {h['LINE2D-ROLL1'].header['ROLL']:.0f}° (LINE2D-ROLL1)")
        panel(fig.add_subplot(gs[1, 2]), "LINE2D", "2-D: combined coadd (LINE2D)")
    ax = fig.add_subplot(gs[1, 3])
    ok = res["correct"]
    ax.plot([0.6, 1.9], [0.6, 1.9], color="0.6", lw=0.8)
    ax.scatter(res["z_true"][ok], res["z_pipe"][ok], s=22, color="#2a78d6", label=f"correct ({ok.sum()})")
    bad = ~ok & np.isfinite(res["z_true"])
    ax.scatter(res["z_true"][bad], res["z_pipe"][bad], s=22, color="#eb6834", label=f"wrong ({bad.sum()})")
    ax.set_xlabel("true z")
    ax.set_ylabel("RomanXYZ z")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("line-search redshifts", fontsize=10, loc="left")

    s = read_1d_spectrum(f1)
    w = np.asarray(s["wavelength_um"])
    ax = fig.add_subplot(gs[2, :])
    ax.fill_between(w, -np.asarray(s["fluxerr_opt"]), np.asarray(s["fluxerr_opt"]), color="#2a78d6", alpha=0.2, step="mid", label="1σ (optimal)")
    ax.step(w, s["flux"], where="mid", color="#eb6834", lw=0.8, label="boxcar ±2 px")
    ax.step(w, s["flux_opt"], where="mid", color="#2a78d6", lw=0.8, label="optimal")
    ax.axhline(t["cont_flam_1e17"], color="0.3", ls="--", lw=1, label="true continuum")
    ax.axvline(t["line_um"], color="0.3", ls=":", lw=1, label=f"true Hα, z = {t['z']:.3f}")
    ax.set_xlim(1.0, 1.92)
    ax.set_ylim(-0.5 * t["cont_flam_1e17"], np.nanmax(s["flux_opt"][(w > 1.0) & (w < 1.9)]) * 1.15)
    ax.set_xlabel("λ [µm]")
    ax.set_ylabel("f_λ [10⁻¹⁷ erg s⁻¹ cm⁻² Å⁻¹]")
    ax.legend(frameon=False, fontsize=9, ncol=5, loc="upper left")
    ax.set_title(f"1-D spectrum of ID {sid} ({t['kind']}, H = {t['mag']:.1f}): {Path(f1).name}", fontsize=10, loc="left")
    fig.suptitle("RomanXYZ quick start: one SCA, two roll angles", x=0.07, y=0.995, ha="left", fontsize=14, weight="bold")
    out = OUT / "quickstart_summary.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\n   summary figure: {out.relative_to(REPO)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-workers", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    simulate()
    config = load_config(HERE / "quickstart.yaml")
    root = reduce(config, args.n_workers)
    summarize(root)
    banner("done -- browse examples/quickstart/output/work/; docs/implementation.md describes every product")


if __name__ == "__main__":
    main()

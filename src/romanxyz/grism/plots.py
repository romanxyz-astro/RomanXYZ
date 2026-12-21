"""Per-source extraction diagnostics (after SAPPHIRES wfss/plots.py).

Layout: direct-image stamp | SPEC2D | LINE2D | 1-D spectrum with the line-search
solution and, for simulations, the truth redshift.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .line_search import LINES


def _robust_limits(image, lo=5, hi=99.5):
    finite = np.asarray(image)[np.isfinite(image)]
    if finite.size == 0:
        return -1, 1
    return np.percentile(finite, lo), np.percentile(finite, hi)


def make_diagnostic_plot(spec2d_path, spec1d_path, output_path, direct_image=None, direct_wcs=None, solution=None,
                         truth_z=None, aperture: int = 2, dpi: int = 300):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.io import fits

    from .spec2d import open_2d

    with open_2d(spec2d_path) as hdul:
        spec2d = hdul["SPEC2D"].data
        line2d = hdul["LINE2D"].data
        hdr = hdul["SPEC2D"].header
        primary = hdul[0].header
    wave = hdr["WAVE_1"] + np.arange(hdr["NAXIS1"]) * hdr["D_WAVE"]
    from .extract1d import read_1d_spectrum

    spec = read_1d_spectrum(spec1d_path)

    fig = plt.figure(figsize=(12, 6.2))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 2.2], width_ratios=[1, 3, 3, 3], hspace=0.35, wspace=0.25)
    ax_stamp = fig.add_subplot(gs[0:2, 0])
    ax_s2 = fig.add_subplot(gs[0, 1:])
    ax_l2 = fig.add_subplot(gs[1, 1:], sharex=ax_s2)
    ax_1d = fig.add_subplot(gs[2, :])

    if direct_image is None or direct_wcs is None:
        ax_stamp.set_visible(False)
    if direct_image is not None and direct_wcs is not None:
        x, y = direct_wcs.world_to_pixel_values(primary["RA0"], primary["DEC0"])
        x, y = int(round(float(x))), int(round(float(y)))
        h = 15
        stamp = direct_image[max(y - h, 0):y + h + 1, max(x - h, 0):x + h + 1]
        lo, hi = _robust_limits(stamp, 20, 99.7)
        ax_stamp.imshow(stamp, origin="lower", cmap="Greys", vmin=lo, vmax=hi)
    ax_stamp.set_title(f"ID {primary.get('ID', '')}", fontsize=10)
    ax_stamp.set_xticks([])
    ax_stamp.set_yticks([])

    extent = [wave[0], wave[-1], -spec2d.shape[0] // 2, spec2d.shape[0] // 2]
    core = (wave > 1.0) & (wave < 1.9)
    for ax, img, title in ((ax_s2, spec2d, "SPEC2D"), (ax_l2, line2d, "LINE2D")):
        lo, hi = _robust_limits(img[:, core], 2, 99.5)
        ax.imshow(img, origin="lower", aspect="auto", extent=extent, cmap="viridis", vmin=lo, vmax=hi)
        ax.set_ylabel(title, fontsize=9)
        for edge in (-aperture - 0.5, aperture + 0.5):
            ax.axhline(edge, color="w", lw=0.6, ls=":")
    plt.setp(ax_s2.get_xticklabels(), visible=False)

    col = {name: np.asarray(spec[name], dtype=float) for name in spec.colnames}
    w, f, e, lf = col["wavelength_um"], col["flux"], col["fluxerr"], col["line_flux"]
    if "flux_opt" in col and np.isfinite(col["flux_opt"]).any():
        ax_1d.step(w, col["flux_opt"], where="mid", color="0.3", lw=0.8, label="flux (optimal)")
        ax_1d.step(w, col["line_flux_opt"], where="mid", color="C4", lw=0.8, label="line_flux (optimal)")
    if "contam" in col:
        ax_1d.step(w, col["contam"], where="mid", color="C2", lw=0.8, label="contamination model")
    ax_1d.step(w, f, where="mid", color="0.55", lw=0.8, label="flux (boxcar)")
    ax_1d.step(w, lf, where="mid", color="C0", lw=1.0, label="line_flux (boxcar)")
    ax_1d.fill_between(w, -e, e, color="C1", alpha=0.25, step="mid", label="1$\\sigma$ (boxcar)")
    ax_1d.set_xlim(wave[0], wave[-1])
    inb = (w > 1.0) & (w < 1.9)
    vals = np.r_[f[inb], lf[inb], col.get("flux_opt", f)[inb]]
    lo, hi = np.nanpercentile(vals, [0.5, 99.8]) if np.isfinite(vals).any() else (-1, 1)
    ax_1d.set_ylim(lo - 0.2 * abs(hi - lo), hi + 0.35 * abs(hi - lo))
    ax_1d.set_xlabel("observed wavelength [$\\mu$m]")
    ax_1d.set_ylabel("$f_\\lambda$ [$10^{-17}$ erg s$^{-1}$ cm$^{-2}$ $\\AA^{-1}$]")
    title = f"RA={primary['RA0']:.5f} Dec={primary['DEC0']:.5f}  N_frames={primary.get('N_COADD', '?')}"
    if solution is not None:
        title += f"  |  z={solution['z']:.4f} ({solution['anchor']}, S/N={solution['snr']:.1f}, {solution['n_lines']} lines, contam {solution.get('contam_frac', float('nan')):.2f})"
        for name, rest in LINES.items():
            obs = rest * (1 + solution["z"]) / 1e4
            if wave[0] < obs < wave[-1]:
                ax_1d.axvline(obs, color="C3", lw=0.7, ls="--", alpha=0.7)
                ax_1d.text(obs, ax_1d.get_ylim()[1], name, rotation=90, va="top", ha="right", fontsize=7, color="C3")
    if truth_z is not None and np.isfinite(truth_z):
        title += f"  |  truth z={truth_z:.4f}"
    ax_1d.set_title(title, fontsize=9)
    ax_1d.legend(fontsize=7, loc="upper left", ncol=3)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path

"""Post-processing of one group's extracted spectra (``romanxyz run-post-group``).

Steps (``--step`` selects one; ``all`` runs those enabled under ``post:``)::

    photz    EAZY photometric redshifts from a Roman photometry table (post/photz.py)
    lineid   line-template redshifts with posteriors, optionally with the photo-z prior (post/lineid.py);
             also every kept mode with its log terms apart (redshifts_lineid_modes.ecsv)
    tfit     full-spectrum template redshifts from the grism spectrum alone, chi2(z) of stellar + nebular templates
             with a Legendre nuisance (post/tfit.py; redshifts_tfit.ecsv, tfit_chi2.npz)
    zbest    one adopted redshift per source (post/zbest.py): the line-ID modes re-weighted by the photo-z p(z) and
             the magnitude-size prior, the line search where the line ID has nothing (redshifts_best.ecsv)
    emitters the robust emission-line galaxies at z_best (post/emitters.py): <group>/emitters_robust.ecsv (the vetoed
             stars in emitters_robust_stars.ecsv) and the star veto of every line-search source, <group>/star_flags.ecsv

``lineid`` and ``tfit`` write tables with the same leading columns
(:data:`COMMON_COLUMNS`) to ``post/redshifts_<method>.ecsv``; ``post.dir`` moves ``post/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from astropy.table import Table

from ..parallel import map_workers

VALID_STEPS = ["photz", "lineid", "tfit", "zbest", "emitters", "all"]
#: Columns of ``redshifts_lineid_modes.ecsv`` (SAPPHIRES ``*_modes.ecsv`` plus the anchor's n_lines).
MODE_COLUMNS = ("ID", "rank", "z", "anchor", "ln_data", "ln_prior", "ln_photz", "ln_break", "n_lines", "explains")
#: Line-ID options (``post.lineid``) besides photz_weight / lyman_break / estimator / detect_snr.  ``morph_width``: the
#: matched filter's kernel adds the source's extent along the dispersion to the LSF (``align``: the direct-image
#: profile along the dispersion in the 2-D product, ALIGN_<morph_band>; ``r50``: FWHM = 2 flux_radius, isotropic;
#: ``none``: point-source kernel).  ``peak_flags``: contamination (1-D model) and line-on-trace (2-D) of every seed
#: peak at matched-filter S/N >= ``peak_flags_snr``, in the ``peaks`` column (post/zbest.py require_peaks_snr).
#: ``morph_psf_px``: the FWHM (detector pixels) of a point source in that measurement, removed in quadrature (the LSF
#: already holds the PSF); 2.5 = a typical median of unsaturated stars (r50 < 1.3 px) in ALIGN_F146
#: (resampled onto the 2-D geometry and averaged over exposures, so broader than the native PSF) and ~2 r50 of stars.
#: ``morph_max_A``: cap on that FWHM: line emission of large galaxies comes from regions smaller than the F146 light
#: (the kernel tracks the S/N-optimal width of strong lines up to ~60 A, beyond which the lines stay at
#: sigma ~ 2.6-2.8 px while the direct-image width keeps growing).
LINEID_DEFAULTS = {"morph_width": "none", "morph_band": "F146", "morph_psf_px": 2.5, "morph_max_A": 60.0,
                   "peak_flags": True, "peak_flags_snr": 8.0}
#: Modes kept in that table: within this of the best in ln_data + ln_prior + ln_break (priors move a mode by < ~10).
MODE_KEEP_DLN = 25.0
#: Leading columns shared by every redshift table: z (best), p_best (its probability),
#: label (anchor line or class), the runner-up, and the number of lines it rests on.
COMMON_COLUMNS = ["ID", "method", "z", "p_best", "label", "z_second", "p_second", "n_lines", "flags"]


def post_dirs(root: Path, sub: str = "post") -> dict[str, Path]:
    """``post.dir`` (default ``post``) under the group root: a test run can write beside the products."""

    return {"post": root / sub, "photz": root / sub / "photz"}


def run_post_group(group_manifest, output_root, config: dict, step: str = "all", overwrite: bool = False, n_workers: int = 1) -> dict:
    if step not in VALID_STEPS:
        raise ValueError(f"step must be one of {VALID_STEPS}")
    from ..restricted import enforce

    restricted = enforce({**config, "output_root": str(output_root)})
    table = Table.read(group_manifest, format="ascii.ecsv") if not isinstance(group_manifest, Table) else group_manifest
    group_id = str(table["group_id"][0])
    root = Path(output_root) / group_id
    pcfg = dict(config.get("post", {}))
    dirs = post_dirs(root, str(pcfg.get("dir") or "post"))
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    out: dict = {"group_id": group_id, "dirs": dirs}

    pz_cfg = dict(pcfg.get("photz", {}))
    pz_path = pz_cfg.get("photz_pz") or (dirs["photz"] / "photz_pz.npz")
    if (step == "photz" or (step == "all" and pz_cfg.get("enabled", False))) and pz_cfg.get("photz_catalog"):
        from .photz import run_photz

        res = run_photz(pz_cfg["photz_catalog"], dirs["photz"], n_proc=n_workers)
        out["photz"] = {k: str(v) for k, v in res.items()}
        pz_path = res["pz"] or pz_path

    spectra = sorted((root / "grism" / "extract1d").glob("spec_1d_*.dat"))
    li_cfg = dict(pcfg.get("lineid", {}))
    if step == "lineid" or (step == "all" and li_cfg.get("enabled", True)):
        pz = str(pz_path) if pz_path and Path(pz_path).exists() else None
        tasks = [{"files": [str(p) for p in spectra[i:i + 200]], "cfg": li_cfg, "photz_pz": pz,
                  "photometry": pz_cfg.get("photz_catalog")} for i in range(0, len(spectra), 200)]
        chunks = map_workers(_lineid_chunk, tasks, n_workers)
        rows = [r for rs, _ in chunks for r in rs]
        path = dirs["post"] / "redshifts_lineid.ecsv"
        _write(rows, path, {"method": "lineid", "photz_pz": pz or "", "photz_weight": float(li_cfg.get("photz_weight", 0.5)),
                            "morph_width": str({**LINEID_DEFAULTS, **li_cfg}["morph_width"]),
                            "peaks": "JSON [[wave_A, snr, contam_frac, contam_edge, ontrace (null: not measured)], ...]: the "
                                     "seed peaks, strongest first (bit k of a mode's explains = peak k)",
                            "restricted": restricted})
        out["lineid"] = str(path)
        modes = Table(rows=[m for _, ms in chunks for m in ms] or None, names=MODE_COLUMNS,
                      dtype=[int, int, float, str, float, float, float, float, int, np.int64])
        modes.meta.update({"description": "every kept line-ID redshift mode (post/lineid.py score_redshifts) within "
                                          f"{MODE_KEEP_DLN:g} of the best in ln_data + ln_prior + ln_break; "
                                          "logpost = ln_data + ln_prior + ln_photz + ln_break (post/zbest.py re-weights); "
                                          "explains: bitmask of the peaks (redshifts_lineid.ecsv peaks, in order) the mode explains",
                           "morph_width": str({**LINEID_DEFAULTS, **li_cfg}["morph_width"]),
                           "photz_pz": pz or "", "photz_weight": float(li_cfg.get("photz_weight", 0.5))})
        modes.write(dirs["post"] / "redshifts_lineid_modes.ecsv", format="ascii.ecsv", overwrite=True)
        out["lineid_modes"] = str(dirs["post"] / "redshifts_lineid_modes.ecsv")

    tf_cfg = dict(pcfg.get("tfit", {}))
    if step == "tfit" or (step == "all" and tf_cfg.get("enabled", False)):
        from .tfit import run_tfit

        out.update({k: str(v) for k, v in run_tfit(spectra, dirs["post"], tf_cfg, n_workers=n_workers).items()})

    zb_cfg = dict(pcfg.get("zbest", {}))
    if step == "zbest" or (step == "all" and zb_cfg.get("enabled", True)):
        from .zbest import run_zbest

        pz_zb = zb_cfg.get("photz_pz") or (str(pz_path) if pz_path and Path(pz_path).exists() else None)
        out["zbest"] = str(run_zbest(root, dirs["post"], zb_cfg, pz_path=pz_zb))

    em_cfg = dict(pcfg.get("emitters", {}))
    if step == "emitters" or (step == "all" and em_cfg.get("enabled", True)):
        from .emitters import select_robust, star_flags_table

        if (root / "grism/line_search/line_candidates.ecsv").exists():
            star_flags_table(root, star_class=em_cfg.get("star_class", "auto"))
            select_robust(root, {k: v for k, v in em_cfg.items() if k != "enabled"}, n_workers=n_workers)
            out["emitters"] = str(root / "emitters_robust.ecsv")
    return out


def _write(rows, path, meta):
    t = Table(rows=rows) if rows else Table(names=COMMON_COLUMNS, dtype=[int, str, float, float, str, float, float, int, str])
    t = t[COMMON_COLUMNS + [c for c in t.colnames if c not in COMMON_COLUMNS]]
    t.meta.update(meta)
    if meta.get("restricted"):
        t.meta["RESTRICT"] = "restricted calibration or model: do not share"
    t.write(path, format="ascii.ecsv", overwrite=True)


def source_id(path) -> int:
    return int(Path(path).stem.split("_ID")[-1].split("_")[0])


def _catalog_value(spec, key: str) -> float:
    """A number from the input-catalog lines of a 1-D product's header (``key = value``); NaN if absent."""

    for c in spec.meta.get("comments", []):
        k, _, v = str(c).partition("=")
        if k.strip() == key:
            try:
                return float(v)
            except ValueError:
                return np.nan
    return np.nan


def _spec2d_path(spec1d) -> Path:
    p = Path(spec1d)
    return p.parent.parent / "extract2d" / p.name.replace("spec_1d_", "spec_2d_").replace(".dat", ".fits")


def peak_flags(spec, peaks, wave_A=None, h=None, fwhm_A: float = 30.0, min_snr: float = 8.0, ontrace_cfg=None) -> list:
    """``[[wave_A, snr, contam_frac, contam_edge, ontrace], ...]`` for the line-ID seed peaks (``(wave_A, snr)``):
    the neighbour-contamination share of the continuum near the peak and the contamination-edge test of the line
    search (1-D optimal columns), and, for peaks with ``snr >= min_snr`` when the 2-D product ``h`` is open, whether
    the line sits on the source's trace (:func:`romanxyz.grism.line_search.line_trace_alignment` /
    ``line_ontrace``; None where not measured)."""

    from ..grism.line_search import contamination_edge, contamination_fraction, line_ontrace, line_trace_alignment, source_profile

    w = np.asarray(spec["wavelength_um"], float) * 1e4 if wave_A is None else wave_A
    opt = "flux_opt" in spec.colnames and np.isfinite(np.asarray(spec["flux_opt"], float)).any()
    sfx = "_opt" if opt else ""
    tot, cm, lf = (np.asarray(spec[c + sfx], float) for c in ("flux", "contam", "line_flux"))
    src = None
    out = []
    for lam, snr in peaks:
        cf = contamination_fraction(w, tot, cm, lam)
        edge = contamination_edge(w, lf, cm, lam)
        on = None
        if h is not None and snr >= min_snr:
            try:
                src = source_profile(h) if src is None else src
                a = line_trace_alignment(h, lam, fwhm_A, src=src)
                on = bool(line_ontrace(a["line_dy_pix"], a["line_width_ratio"], a["line_snr2d"], ontrace_cfg, a["src_sigma_pix"]))
            except Exception:  # noqa: BLE001 - unreadable product: not measured
                on = None
        out.append([round(float(lam), 2), round(float(snr), 2), round(float(cf), 4) if np.isfinite(cf) else None, bool(edge), on])
    return out


def _lineid_chunk(task) -> tuple[list[dict], list[tuple]]:
    from ..grism.extract1d import read_1d_spectrum
    from .lineid import PhotPrior, identify_spectrum
    from .lines import morph_fwhm_A
    from .photz import load_pz

    cfg = {**LINEID_DEFAULTS, **task["cfg"]}
    morph = str(cfg["morph_width"] or "none").lower()
    if morph not in ("none", "align", "r50"):
        raise ValueError(f"post.lineid.morph_width must be none, align or r50, not {morph!r}")
    pz = load_pz(task["photz_pz"]) if task["photz_pz"] else {}
    bands = {}
    if task.get("photometry") and cfg.get("lyman_break", True):
        phot = Table.read(task["photometry"])
        names = [c[2:] for c in phot.colnames if c.startswith("f_")]
        bands = {int(r["ID"]): {b: (float(r[f"f_{b}"]), float(r[f"e_{b}"])) for b in names} for r in phot}
    est = str(cfg.get("estimator", "optimal"))
    rows, modes = [], []
    for f in task["files"]:
        sid = source_id(f)
        spec = read_1d_spectrum(f)
        line, err = (("line_flux_opt", "fluxerr_opt") if est == "optimal" else ("line_flux", "fluxerr"))
        prior = PhotPrior(weight=float(cfg.get("photz_weight", 0.5)) if sid in pz else 0.0,
                          use_break=bool(cfg.get("lyman_break", True)) and sid in bands)
        if sid in pz:
            prior.zgrid, prior.pz = pz[sid]
        if sid in bands:
            prior.bands = bands[sid]
        p2d = _spec2d_path(f)
        h = None
        try:
            mfw = 0.0
            if morph == "r50":
                mfw = float(morph_fwhm_A(2.0 * _catalog_value(spec, "flux_radius") / 2.3548, float(cfg["morph_psf_px"])))
            elif morph == "align" and p2d.exists():
                from astropy.io import fits

                from ..grism.line_search import source_width

                h = fits.open(p2d, memmap=True, lazy_load_hdus=True)
                mfw = float(morph_fwhm_A(source_width(h, str(cfg["morph_band"])), float(cfg["morph_psf_px"])))
            mfw = min(mfw, float(cfg["morph_max_A"])) if np.isfinite(mfw) else 0.0
            r = identify_spectrum(np.asarray(spec["wavelength_um"], float), np.asarray(spec[line], float),
                                  np.asarray(spec[err], float), phot=prior, detect_snr=float(cfg.get("detect_snr", 4.0)),
                                  morph_fwhm_A=mfw or None)
            peaks = []
            if r.peaks and cfg["peak_flags"]:
                strong = any(snr >= float(cfg["peak_flags_snr"]) for _, snr in r.peaks)
                if h is None and strong and p2d.exists():
                    from astropy.io import fits

                    h = fits.open(p2d, memmap=True, lazy_load_hdus=True)
                d_wave = float(np.median(np.diff(np.asarray(spec["wavelength_um"], float)))) * 1e4
                peaks = peak_flags(spec, r.peaks, h=h, fwhm_A=2.3548 * r.sigma_px * d_wave, min_snr=float(cfg["peak_flags_snr"]))
            elif r.peaks:
                peaks = [[round(lam, 2), round(snr, 2), None, None, None] for lam, snr in r.peaks]
        finally:
            if h is not None:
                h.close()
        rows.append({"ID": sid, "method": "lineid", "z": r.z, "p_best": r.p_best, "label": r.anchor, "z_second": r.z_second,
                     "p_second": r.p_second, "n_lines": r.n_lines, "flags": ",".join(r.flags), "anchor_second": r.anchor_second,
                     "gain": r.gain, "logpost": r.logpost, "prior_terms": r.prior_terms, "noise_scale": r.noise_scale,
                     "n_peaks": r.n_peaks, "line_snr": json.dumps({k: round(v, 2) for k, v in r.meas_snr.items()}), "file": Path(f).name,
                     "morph_fwhm_A": round(mfw, 2), "sigma_px": round(float(r.sigma_px), 3) if np.isfinite(r.sigma_px) else np.nan,
                     "peaks": json.dumps(peaks)})
        m = r.modes_all
        if m:
            base = np.asarray(m["ln_data"]) + np.asarray(m["ln_prior"]) + np.asarray(m["ln_break"])
            ex = m.get("explains", np.zeros(len(base), np.int64))
            for k in np.flatnonzero(base >= base.max() - MODE_KEEP_DLN):
                modes.append((sid, int(k), float(m["z"][k]), str(m["anchor"][k]), float(m["ln_data"][k]), float(m["ln_prior"][k]),
                              float(m["ln_photz"][k]), float(m["ln_break"][k]), int(m["n_lines"][k]), int(ex[k])))
    return rows, modes

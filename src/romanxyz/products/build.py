"""Assemble the product folder of one reduced group: ``<output_root>/products_<version>/<group>/``.

::

    README.md            what is where, units, how the confident sample was chosen, provenance
    imaging/             <band>_mosaic.asdf (north up, native scale) + previews, overview.png, direct_catalog.ecsv
    catalogs/            spec_catalog.ecsv (direct S/N >= min_snr sources: best line, z, flags, file names),
                         line_candidates.ecsv (every line-search candidate), confident_emitters.ecsv,
                         emission_lines.ecsv (all common lines measured at each confident emitter's z),
                         broad_line_candidates.ecsv
    spectra/2d, spectra/1d   the combined products of the spec_catalog sources (hard links): every plane for
                         science -- coadd, per roll, per exposure; with continuum (SPEC2D), continuum-filtered
                         (LINE2D), contamination (CONTAM2D, CONTAMERR2D), decontaminated (DECONTAM2D), weights,
                         covariances, DQ, wavelengths with the trace Jacobian (WAVE-i); 1-D boxcar + optimal
    stamps/, linemaps/   emission-line stamps and maps of the confident emitters (when stamps are enabled)
    vi/                  VI pages of the confident emitters, common lines labelled
    science/             line_stack.png, examples.png ([OIII] + Halpha galaxies) + examples_rotation.png (their rotation
                         curves), broad_lines.png, rotation_curves.png (+ .ecsv)
    quality/             quality.txt / .json, trace_performance.png, distortion.png, centring_test.ecsv, tracecal tables

Re-run any time (``romanxyz make-products``); the folder is rebuilt, and with ``products.lite`` also the small
quick-science subset ``products_<version>_emitters/<group>/`` (:mod:`.lite`).
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from astropy.table import Table

from .. import __version__

PRODUCT_VERSION = "v" + ".".join(__version__.split(".")[:2])

DEFAULTS = {
    "enabled": True,
    "min_snr": 10.0,            # direct-image S/N of the sources whose spectra go in (spec_catalog, spectra/)
    "emitter_snr": 5.0,         # confident emitters: anchor line S/N (1-D and 2-D)
    "max_offset_pix": 1.5,      #   ... line centroid within this of the trace centre
    "exp_snr": 2.0,             #   ... and S/N >= this in every exposure covering it
    "max_fwhm_A": 120.0,        #   ... no broader than this (broader: broad_line_candidates)
    "min_ew_A": 20.0,           #   ... observed equivalent width at least this
    "vi_max": 300,              # VI pages for at most this many (best first), 5 per page
    "stamps": True,             # run the stamps (+ linemaps) step on the confident emitters
    "mosaic_bin": 8,
    "dpi": 300,
    "lite": True,               # also products_<version>_emitters/<group>/: the line-emitter sample only
    "ownership": True,          # drop confident lines a neighbour on the same trace owns (products.ownership)
}


def _link(src: Path, dst: Path):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _header_info(path):
    from astropy.io import fits

    try:
        h = fits.getheader(path, 0)
        return float(h.get("SCATFRAC", 0.0)), int(h.get("N_coadd", 0)), str(h.get("ROLLCHK", ""))
    except Exception:  # noqa: BLE001
        return np.nan, 0, ""


def make_products(group_dir, config: dict, manifest=None, n_workers: int = 1, log=print) -> Path:
    """Build ``<output_root>/products_<version>/<group>/`` from a reduced group directory."""

    from ..grism.trace import build_trace_model
    from ..parallel import map_workers
    from . import emitters as em
    from . import quality as qa
    from . import science as sc
    from .mosaic import write_mosaic
    from .vi import vi_page

    from ..restricted import enforce

    group = Path(group_dir)
    restricted = enforce({**config, "output_root": str(group.parent)})   # restricted runs: products stay under restricted_root
    cfg = {**DEFAULTS, **(config.get("products") or {})}
    out = group.parent / f"products_{PRODUCT_VERSION}" / group.name
    if out.exists():
        shutil.rmtree(out)
    d = {k: out / k for k in ("imaging", "catalogs", "spectra/2d", "spectra/1d", "vi", "science", "quality")}
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    notes = {"RESTRICTED": "derived from restricted data or calibration: do not share, commit or upload"} if restricted else {}

    # -- catalogs --------------------------------------------------------------
    cat_path = group / "imaging/catalogs/direct_catalog.ecsv"
    cat = Table.read(cat_path, format="ascii.ecsv")
    shutil.copy2(cat_path, d["imaging"] / "direct_catalog.ecsv")
    cand_path = group / "grism/line_search/line_candidates.ecsv"
    cand = Table.read(cand_path, format="ascii.ecsv") if cand_path.exists() else None
    if cand is not None:
        shutil.copy2(cand_path, d["catalogs"] / "line_candidates.ecsv")
    conf = em.confident_emitters(group, cand, cfg["emitter_snr"], cfg["max_offset_pix"], cfg["exp_snr"], max_fwhm_A=cfg["max_fwhm_A"],
                                 min_ew_A=cfg["min_ew_A"], n_workers=n_workers) \
        if cand is not None and len(cand) else Table()
    # who owns the line: a neighbour on the same trace (single roll) whose own spectrum confirms it takes it
    trace_cfg = dict(config.get("grism", {}).get("trace", {}))
    if (group / "grism/tracecal/trace_offsets.ecsv").exists():
        trace_cfg["offsets_file"] = str(group / "grism/tracecal/trace_offsets.ecsv")
    if len(conf) and cfg.get("ownership", True):
        from .ownership import line_ownership

        conf = line_ownership(group, conf, trace_cfg, cat, n_workers=n_workers)
        notes["ownership"] = ", ".join(f"{k} {int(np.sum(conf['ownership'] == k))}" for k in ("self", "ambiguous", "neighbour"))
        conf[conf["ownership"] == "neighbour"].write(d["catalogs"] / "lines_owned_by_neighbours.ecsv", format="ascii.ecsv", overwrite=True)
        conf = conf[conf["ownership"] != "neighbour"]
    if len(conf):
        conf.write(d["catalogs"] / "confident_emitters.ecsv", format="ascii.ecsv", overwrite=True)
        em.line_catalog(group, conf).write(d["catalogs"] / "emission_lines.ecsv", format="ascii.ecsv", overwrite=True)
    pairs = sc.oiii_halpha_pairs(group, cand, cat) if cand is not None and len(cand) else Table()
    if len(pairs):
        pairs.write(d["catalogs"] / "oiii_halpha_pairs.ecsv", format="ascii.ecsv", overwrite=True)
    # line-emitter sample: the confident emitters and the [OIII] + Halpha galaxies (an extended galaxy's Halpha can
    # be broader than the confident cut)
    targets = Table({"ID": np.r_[np.asarray(conf["ID"], int) if len(conf) else [], np.asarray(pairs["ID"], int) if len(pairs) else []].astype(int),
                     "z": np.r_[np.asarray(conf["z"], float) if len(conf) else [], np.asarray(pairs["z"], float) if len(pairs) else []]})
    if len(targets):
        _, first = np.unique(np.asarray(targets["ID"]), return_index=True)
        targets = targets[np.sort(first)]
        targets.write(d["catalogs"] / "line_emitter_sample.ecsv", format="ascii.ecsv", overwrite=True)
    sample_ids = set(int(i) for i in targets["ID"]) if len(targets) else set()
    log(f"[products] {len(conf)} confident emitters, {len(pairs)} [OIII] + Halpha pairs ({time.time() - t0:.0f}s)")

    # spec catalog: direct S/N >= min_snr sources with a combined spectrum
    bright = cat[np.asarray(cat["snr"], float) >= float(cfg["min_snr"])]
    files2d = {int(p.name.split("_ID")[1].split("_")[0]): p for p in (group / "grism/extract2d").glob("spec_2d_*_comb.fits")}
    bright = bright[[int(i) in files2d for i in bright["ID"]]]
    info = map_workers(_header_info, [str(files2d[int(i)]) for i in bright["ID"]], n_workers)
    keep = [c for c in ("ID", "RA", "DEC", "x", "y", "mag_ab", "snr", "kron_flux", "kron_fluxerr", "flux_radius", "a", "b", "theta",
                        "saturated", "src_exposure") if c in bright.colnames]
    spec = bright[keep]
    spec["scat_frac"] = [v[0] for v in info]
    spec["n_exposures"] = [v[1] for v in info]
    spec["roll_check"] = [v[2] for v in info]
    best = {}
    if cand is not None:
        from ..grism.line_search import best_per_source

        for r in best_per_source(cand):
            best.setdefault(int(r["ID"]), r)
    conf_ids = set(int(i) for i in conf["ID"]) if len(conf) else set()
    for col, default in (("z", np.nan), ("anchor", ""), ("center_A", np.nan), ("fwhm_A", np.nan), ("snr", np.nan),
                         ("line_flux", np.nan), ("n_lines", 0), ("partners", ""), ("contam_frac", np.nan), ("clean", False),
                         ("scattered_light", False)):
        name = {"snr": "line_snr", "z": "z_line"}.get(col, col)
        spec[name] = [best[int(i)][col] if int(i) in best and col in best[int(i)].colnames else default for i in spec["ID"]]
    spec["confident_emitter"] = [int(i) in conf_ids for i in spec["ID"]]
    pair_ids = set(int(i) for i in pairs["ID"]) if len(pairs) else set()
    spec["oiii_halpha_pair"] = [int(i) in pair_ids for i in spec["ID"]]
    spec["file_2d"] = [f"spectra/2d/{files2d[int(i)].name}" for i in spec["ID"]]
    spec["file_1d"] = [f"spectra/1d/{files2d[int(i)].name.replace('spec_2d_', 'spec_1d_').replace('.fits', '.dat')}" for i in spec["ID"]]
    spec.meta["description"] = (f"direct-image S/N >= {cfg['min_snr']:g} sources with combined spectra; z_line/anchor/... = "
                                "best line-search candidate; scat_frac = share of the trace on bright-star halo/ghost pixels")
    # -- stamps / line maps for the line-emitter sample (before the spectra are linked: they go into the 2-D files)
    if cfg["stamps"] and len(targets) and manifest is not None:
        from ..grism.workflow import run_grism_group

        # only the exposures this group was reduced with (a run restricted to some SCAs has no lists for the rest)
        lists_dir = group / "grism/source_lists"
        manifest = manifest[[str(k) != "grism" or (lists_dir / (Path(str(f)).stem + "_sources.ecsv")).exists()
                             for k, f in zip(manifest["kind"], manifest["filepath"])]]

        scfg = json.loads(json.dumps(config, default=str))
        scfg.setdefault("grism", {}).setdefault("stamps", {})["targets"] = str(d["catalogs"] / "line_emitter_sample.ecsv")
        try:
            for step in ("stamps", "linemaps"):
                run_grism_group(manifest, group.parent, scfg, step=step, overwrite=True, n_workers=n_workers)
            for sub in ("stamps", "linemaps"):
                src = group / "grism" / sub
                if src.exists():
                    (out / sub).mkdir(exist_ok=True)
                    for f in src.glob("*.fits"):
                        if int(f.name.split("_ID")[1].split("_")[0].split(".")[0]) in sample_ids:
                            _link(f, out / sub / f.name)
        except Exception as exc:  # noqa: BLE001
            notes["stamps"] = f"stamps/linemaps failed: {exc}"
            log(f"[products] {notes['stamps']}")

    spec.write(d["catalogs"] / "spec_catalog.ecsv", format="ascii.ecsv", overwrite=True)
    for i in spec["ID"]:
        p2 = files2d[int(i)]
        _link(p2, d["spectra/2d"] / p2.name)
        p1 = group / "grism/extract1d" / p2.name.replace("spec_2d_", "spec_1d_").replace(".fits", ".dat")
        if p1.exists():
            _link(p1, d["spectra/1d"] / p1.name)
    log(f"[products] spec catalog {len(spec)} sources, spectra linked ({time.time() - t0:.0f}s)")

    # -- imaging mosaics (confident emitters marked) ---------------------------------
    marks = None
    if len(conf):
        top = conf[: min(len(conf), 60)]
        cid = {int(r["ID"]): r for r in cat}
        marks = Table({"RA": [cid[int(i)]["RA"] for i in top["ID"]], "DEC": [cid[int(i)]["DEC"] for i in top["ID"]],
                       "label": [f"{int(i)}" for i in top["ID"]]})
    native = sorted((group / "imaging/mosaics").glob("*_mosaic.*")) if (group / "imaging/mosaics").exists() else []
    for f in native:                                  # north-up, native pixel scale, one per band (imaging step mosaic)
        _link(f, d["imaging"] / f.name)
    # binned overview of the direct and grism frames, emitters marked (and an ASDF of it only without native mosaics)
    write_mosaic(group, d["imaging"] / "overview", ("direct", "grism"), int(cfg["mosaic_bin"]), marks, int(cfg["dpi"]),
                 formats=() if native else ("asdf",), meta={"pipeline": "RomanXYZ", "version": __version__})
    log(f"[products] mosaics ({time.time() - t0:.0f}s)")

    # -- VI pages ----------------------------------------------------------------
    def entry(r, note=""):
        flags = [note] if note else []
        if "scattered_light" in r.colnames and bool(r["scattered_light"]):
            flags.append("SCATTERED LIGHT at the line")
        if "ownership" in r.colnames and str(r["ownership"]) == "ambiguous":
            flags.append(f"owner ambiguous ({int(r['n_competitors'])} other trace(s) there)")
        return {"ID": int(r["ID"]), "z": float(r["z"]), "center_A": float(r["center_A"]),
                "note": f"{r['anchor']} S/N {r['snr']:.1f}" + ("; " + "; ".join(flags) if flags else "")}

    vi_rows = conf[: int(cfg["vi_max"])] if len(conf) else []
    for k in range(0, len(vi_rows), 5):
        vi_page(group, [entry(r) for r in vi_rows[k:k + 5]], d["vi"] / f"vi_{k // 5 + 1:03d}.png", dpi=int(cfg["dpi"]), catalog=cat)
    log(f"[products] {len(vi_rows)} VI entries ({time.time() - t0:.0f}s)")

    # -- quick science --------------------------------------------------------------
    if len(conf):
        sc.line_stack_figure(group, conf, d["science"] / "line_stack.png", dpi=int(cfg["dpi"]))
        if not sc.oiii_halpha_figure(group, pairs, cat, d["science"] / "examples.png", dpi=int(cfg["dpi"])):
            vi_page(group, [entry(r) for r in conf[:3]], d["science"] / "examples.png", dpi=int(cfg["dpi"]), catalog=cat)
        sc.rotation_companion_figure(group, pairs, cat, d["science"] / "examples_rotation.png", dpi=int(cfg["dpi"]))
        notes["oiii_halpha_pairs"] = len(pairs)
        fig, rc = sc.rotation_curves(group, conf, cat, d["science"] / "rotation_curves.png", dpi=int(cfg["dpi"]))
        rc.write(d["science"] / "rotation_curves.ecsv", format="ascii.ecsv", overwrite=True)
    if cand is not None and len(cand):
        broad = sc.broad_line_candidates(group, cand)
        broad.write(d["catalogs"] / "broad_line_candidates.ecsv", format="ascii.ecsv", overwrite=True)
        if len(broad):
            vi_page(group, [entry(r, f"FWHM {r['fwhm_kms']:.0f} km/s") for r in broad[:6]], d["science"] / "broad_lines.png",
                    dpi=int(cfg["dpi"]), catalog=cat)
        notes["broad"] = len(broad)
    log(f"[products] science ({time.time() - t0:.0f}s)")

    # -- quality ---------------------------------------------------------------------
    tc = group / "grism/tracecal"
    if (tc / "trace_offsets.ecsv").exists():
        for f in ("trace_offsets.ecsv", "trace_offsets_per_source.ecsv"):
            if (tc / f).exists():
                shutil.copy2(tc / f, d["quality"] / f)
        cent = qa.centring_test(group, cat)
        cent.write(d["quality"] / "centring_test.ecsv", format="ascii.ecsv", overwrite=True)
        qa.trace_performance_figure(group, d["quality"] / "trace_performance.png", cent, dpi=int(cfg["dpi"]))
        qa.distortion_figure(group, d["quality"] / "distortion.png", dpi=int(cfg["dpi"]))
        q = qa.quality_summary(group, d["quality"], cent, build_trace_model(trace_cfg))
        notes["centring_pass"] = q.get("centring", {}).get("pass")
    for f in ("status_summary.txt",):
        if (group / f).exists():
            shutil.copy2(group / f, d["quality"] / f)
    log(f"[products] quality ({time.time() - t0:.0f}s)")
    _readme(out, group, cfg, len(spec), len(conf), notes, config)
    log(f"[products] done: {out} ({time.time() - t0:.0f}s)")
    if cfg.get("lite", True) and (out / "catalogs/line_emitter_sample.ecsv").exists():
        from .lite import make_lite

        make_lite(out, group_dir=group, dpi=int(cfg["dpi"]), n_workers=n_workers, log=log)
    return out


def _readme(out: Path, group: Path, cfg: dict, n_spec: int, n_conf: int, notes: dict, config: dict):
    import yaml

    (out / "config_used.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(config, default=str)), sort_keys=False))
    text = f"""# RomanXYZ products {PRODUCT_VERSION} -- {group.name}

Pipeline RomanXYZ {__version__}; built {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} from `{group}`.
The configuration used is in `config_used.yaml`.

## Contents

| folder | what |
|---|---|
| `imaging/` | `<band>_mosaic.asdf`: north-up mosaic per band at the native pixel scale, every exposure of the group (arrays `data` e-/s, `weight` inverse variance, `nexp`; `wcs` FITS keywords; `meta`), with `<band>_mosaic.png` and `rgb_mosaic.png` previews; `overview.png`: binned direct + grism frames, confident emitters circled; `direct_catalog.ecsv` (several bands: detected in one, `mag_<band>` of all) |
| `catalogs/` | `spec_catalog.ecsv`: the {n_spec} direct-image sources with S/N >= {cfg['min_snr']:g} and a spectrum (best line, z, flags, file names); `line_candidates.ecsv`: the line search's candidates, up to 3 redshifts per source (`rank` 1 = best, by `score_eff` = score x (1 - contam_frac); `contam_edge`: on an edge of the contamination model); `confident_emitters.ecsv` ({n_conf}); `emission_lines.ecsv`: all common lines measured at each confident emitter's z; `broad_line_candidates.ecsv` |
| `spectra/2d/` | combined 2-D products (one FITS per source; see below) |
| `spectra/1d/` | 1-D spectra (`wavelength_um`, boxcar `flux`/`fluxerr`/`line_flux`/`contam`/`flux_cov`, the same with `_opt` for the optimal extraction, `contam_err`) |
| `stamps/`, `linemaps/` | emission-line stamps (native pixels, per exposure) and line maps of the confident emitters |
| `vi/` | VI pages of the confident emitters (best first, 5 per page): direct stamp, each exposure and the coadd in 2-D, 1-D; the measured line red, common lines at its z labelled |
| `science/` | `line_stack.png` (spectra sorted by z, lines dark, z histogram inset), `examples.png` (resolved galaxies with [OIII]5008 and Halpha each detected in every exposure at the rest-frame wavelength ratio; list in `catalogs/oiii_halpha_pairs.ecsv`), `examples_rotation.png` (their quick rotation curves from both lines, with the shift the morphology alone would produce), `broad_lines.png`, `rotation_curves.png` + `.ecsv` |
| `quality/` | `quality.txt` / `.json` (per SCA: trace residuals, wavelength error in px and A, centring test), `trace_performance.png`, `distortion.png`, `centring_test.ecsv`, the tracecal tables, `status_summary.txt` |

## 2-D product planes (`spectra/2d/*.fits`)

Coadd of all exposures (no suffix), per roll (`-ROLL<r>`), per exposure (`-<i>`, native trace sampling):
`SPEC2D` sky-subtracted (with continuum), `LINE2D` continuum-filtered (lines only), `CONTAM2D` / `CONTAMERR2D`
contamination model and its error, `DECONTAM2D` = SPEC2D - CONTAM2D, `WHT2D` inverse variance (error = WHT^-0.5),
`COV2D` coverage, `COVX2D` / `COVL2D` covariances of neighbouring rows / wavelength bins, per exposure `DQ2D`
(Roman DQ bits; bit 14 = 16384 = RomanXYZ SCATTERED_LIGHT: a bright star's halo or ghost) and `WAVE-i`
(wavelength, detector x/y, offsets, dlam, wavelength errors, trace Jacobian t_xx..t_yy). `STATS`: per exposure
SCA, position, wavelength range, errors, roll, `pa_disp`, `roll_index`, line check, `scat_frac`. Header: `SCATFRAC`, `ROLLCHK`,
`N_coadd`, `N_ROLL`. Rolls are grouped by the sky dispersion direction at the source (`PA_DISP` within `ROLLTOL` deg).
The exposure's SCA / position / roll / `PA_DISP` / Jacobian are on the `WAVE-i` header. HDU order (`HDUORDER =
META_FIRST`): coadd, `STATS`, direct-image cut-outs, all `WAVE-i`, all `DQ2D-i`, per-roll coadds, then the per-exposure
planes; loop over exposures with `i < NFRAMEHD` (lazy FITS reads then never touch the large planes).
Direct image (from the band mosaics): `DIRECT_<band>` north-up cut-out with WCS; `ALIGN_<band>` (per exposure) and
`ALIGNROLL_<band>` (per roll coadd) cubes resampled on the strip geometry -- rows = the 2-D rows (cross-dispersion),
columns along increasing wavelength (`ROWPA<i>`, `COLPA<i>`). Line stamps are in `stamps/` (copied into the 2-D
product as `STAMP_*` only with `grism.stamps.embed_in_2d`).
Extended sources (header `EXTENDED = T`: direct-image half-light radius >= `EXTMINR` px) carry all of the above;
compact sources keep the coadd and, per exposure, only `LINE2D-i`, `WHT2D-i`, `DQ2D-i`, `WAVE-i` (the exposure's
SCA / position / roll / Jacobian on the `WAVE-i` and `LINE2D-i` headers), no per-roll coadds, no `ALIGNROLL_*`.
Fluxes: f_lambda in {config.get('grism', {}).get('extraction', {}).get('flux_scale', '1e-17')} erg/s/cm^2/A; line
fluxes in `emission_lines.ecsv` in 1e-17 erg/s/cm^2.

## Confident emitters

A line-search candidate whose anchor line is >= {cfg['emitter_snr']:g} sigma in the 1-D spectrum and in a 5 x 5 px
box of the 2-D coadd, whose continuum-filtered line sits on the trace (centroid within {cfg['max_offset_pix']:g} px
of the cutout centre), seen with S/N >= {cfg['exp_snr']:g} in every exposure covering it with consistent fluxes,
not on another bright source's zeroth-order image (`order0` in `line_candidates.ecsv`: the order-0 images are
placed with the order-1 calibration, applied as a rigid translation), contamination <= 30 %, FWHM <= {cfg['max_fwhm_A']:g} A, observed equivalent width >= {cfg['min_ew_A']:g} A (continuum
residuals of bright sources fail it), the line within 1.03-1.89 um (stars' residuals pile up at the
sensitivity edges), and not flagged `shift` / `offtrace` by the exposure check. Stars: a point-like source
(`point_like`: r50 < 1.45 px and brighter than 22 mag, the stellar sequence) needs a line of EW >= 100 A on a
measured continuum, and every source brighter than 23 mag a finite EW (a continuum under the line). Lines on
scattered light are kept and labelled (`scattered_light`, VI title); so are features shaped like a zeroth-order
image is excluded (`order0_shape`: the run's own order-0 profile, stacked from the candidates on catalogued
stars' order-0 images, fits the feature better than a line by chi2 > 25 -- order 0 of stars off the detector), as
are lines carrying more than 0.8 of the source's direct-image band flux (`line_band_ratio`: not its line) and, at
S/N >= 15, blue-lopsided ones (`asymmetry` < -0.3, the zeroth-order shape); narrower than 20 A (spikes), where the
1-D error exceeds 3x its median, or on a structured neighbourhood (side chi2 > 3).

Ownership (`ownership`): every catalogued source whose trace passes through the line's pixel is a candidate owner,
with the wavelength the line would have in its spectrum; a candidate on whose trace the line is centred and for
which it is photometrically possible is scored by the partner lines its own spectrum shows at the redshift that
implies. Lines a neighbour's partner lines confirm (and the target's do not) are removed
(`lines_owned_by_neighbours.ecsv`: owner_id, owner_z); `ambiguous` ones are kept and labelled.

Tested on the roman_disperser simulation (single roll, truth known): 78 % of the confident emitters have the right
redshift (|dz|/(1+z) < 0.005), 95 % at S/N >= 10, 64 % at S/N 5-10; most failures are residual stars and
[OIII] read as Halpha. With one roll, a neighbour's line on the same trace cannot be told from the source's own:
treat single-line redshifts as provisional until a second roll or a partner line confirms them
(`oiii_halpha_pairs.ecsv`: both lines at the rest-frame ratio, 100 % correct on the simulation).

## Notes

{chr(10).join(f'- {k}: {v}' for k, v in notes.items()) or '- none'}
- Wavelength errors per SCA are in `quality/quality.txt`; the absolute zero point rests on the sensitivity
  cut-on / cut-off until a known-wavelength source confirms it.
"""
    (out / "README.md").write_text(text)

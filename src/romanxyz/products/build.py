"""Assemble the product folder of one reduced group: ``<output_root>/products_<version>/<group>/``.

::

    README.md            what is where, units, how the emitter sample was chosen, provenance
    imaging/             <band>_mosaic.asdf (north up, native scale) + previews, overview.png, direct_catalog.ecsv
    catalogs/            spec_catalog.ecsv (direct S/N >= min_snr sources: best line, z, flags, file names),
                         line_candidates.ecsv (every line-search candidate), emitters_robust.ecsv (the robust
                         emitters, romanxyz.post.emitters), emission_lines.ecsv (all common lines measured at each
                         robust emitter's z), broad_line_candidates.ecsv, oiii_halpha_pairs.ecsv
    spectra/2d, spectra/1d   the combined products of the spec_catalog sources (hard links): every plane for
                         science -- coadd, per roll, per exposure; with continuum (SPEC2D), continuum-filtered
                         (LINE2D), contamination (CONTAM2D, CONTAMERR2D), decontaminated (DECONTAM2D), weights,
                         covariances, DQ, wavelengths with the trace Jacobian (WAVE-i); 1-D boxcar + optimal
    stamps/, linemaps/   emission-line stamps and maps of the robust emitters (when stamps are enabled)
    vi/                  VI pages of the robust emitters (common lines labelled) and of the broad-line candidates
    quality/             the trace self-calibration tables

Re-run any time (``romanxyz make-products``); the folder is rebuilt.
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
from ..grism.spec2d import sidecar_path

PRODUCT_VERSION = "v" + ".".join(__version__.split(".")[:2])

DEFAULTS = {
    "enabled": True,
    "min_snr": 10.0,            # direct-image S/N of the sources whose spectra go in (spec_catalog, spectra/)
    "vi_max": 300,              # VI pages for at most this many robust emitters (best first), 5 per page
    "stamps": True,             # run the stamps (+ linemaps) step on the line-emitter sample
    "mosaic_bin": 8,
    "dpi": 300,
    "ownership": True,          # drop robust lines a neighbour on the same trace owns (products.ownership)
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

    from ..parallel import map_workers
    from ..post.emitters import select_robust
    from . import emitters as em
    from .mosaic import write_mosaic
    from .vi import vi_page

    from ..restricted import enforce

    group = Path(group_dir)
    restricted = enforce({**config, "output_root": str(group.parent)})   # restricted runs: products stay under restricted_root
    cfg = {**DEFAULTS, **(config.get("products") or {})}
    out = group.parent / f"products_{PRODUCT_VERSION}" / group.name
    if out.exists():
        shutil.rmtree(out)
    d = {k: out / k for k in ("imaging", "catalogs", "spectra/2d", "spectra/1d", "vi", "quality")}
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
    # the robust emitters (post --step emitters), or the same selection made here when the group has none
    robust = group / "emitters_robust.ecsv"
    if robust.exists():
        conf = Table.read(robust, format="ascii.ecsv")
    elif cand is not None and len(cand):
        conf = select_robust(group, {k: v for k, v in (config.get("post", {}).get("emitters") or {}).items() if k != "enabled"},
                             out=d["catalogs"] / "emitters_robust_selected.ecsv", n_workers=n_workers, log=log)
    else:
        conf = Table()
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
        conf.write(d["catalogs"] / "emitters_robust.ecsv", format="ascii.ecsv", overwrite=True)
        em.line_catalog(group, conf).write(d["catalogs"] / "emission_lines.ecsv", format="ascii.ecsv", overwrite=True)
    pairs = em.oiii_halpha_pairs(group, cand, cat) if cand is not None and len(cand) else Table()
    if len(pairs):
        pairs.write(d["catalogs"] / "oiii_halpha_pairs.ecsv", format="ascii.ecsv", overwrite=True)
    # line-emitter sample: the robust emitters and the [OIII] + Halpha galaxies
    targets = Table({"ID": np.r_[np.asarray(conf["ID"], int) if len(conf) else [], np.asarray(pairs["ID"], int) if len(pairs) else []].astype(int),
                     "z": np.r_[np.asarray(conf["z"], float) if len(conf) else [], np.asarray(pairs["z"], float) if len(pairs) else []]})
    if len(targets):
        _, first = np.unique(np.asarray(targets["ID"]), return_index=True)
        targets = targets[np.sort(first)]
        targets.write(d["catalogs"] / "line_emitter_sample.ecsv", format="ascii.ecsv", overwrite=True)
    sample_ids = set(int(i) for i in targets["ID"]) if len(targets) else set()
    log(f"[products] {len(conf)} robust emitters, {len(pairs)} [OIII] + Halpha pairs ({time.time() - t0:.0f}s)")

    # spec catalog: direct S/N >= min_snr sources with a combined spectrum
    bright = cat[np.asarray(cat["snr"], float) >= float(cfg["min_snr"])]
    from ..grism.store import STORE_2D, export_objects, list_2d

    files2d = {int(p.name.split("_ID")[1].split("_")[0]): p for p in list_2d(group / "grism/extract2d")}
    bright = bright[[int(i) in files2d for i in bright["ID"]]]
    if (group / "grism/extract2d" / STORE_2D).is_dir():     # run store: the public per-object files, written once
        n_exp = export_objects(group, ids=[int(i) for i in bright["ID"]])
        log(f"[products] exported from the run store: {n_exp}")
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
    spec["robust_emitter"] = [int(i) in conf_ids for i in spec["ID"]]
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
        side = sidecar_path(p2)          # format v2: the per-exposure sidecar goes with its coadd file
        if side.exists():
            _link(side, d["spectra/2d"] / side.name)
        p1 = group / "grism/extract1d" / p2.name.replace("spec_2d_", "spec_1d_").replace(".fits", ".dat")
        if p1.exists():
            _link(p1, d["spectra/1d"] / p1.name)
    log(f"[products] spec catalog {len(spec)} sources, spectra linked ({time.time() - t0:.0f}s)")

    # -- imaging mosaics (robust emitters marked) ------------------------------------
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

    # -- broad-line candidates -----------------------------------------------------------
    notes["oiii_halpha_pairs"] = len(pairs)
    if cand is not None and len(cand):
        broad = em.broad_line_candidates(group, cand)
        broad.write(d["catalogs"] / "broad_line_candidates.ecsv", format="ascii.ecsv", overwrite=True)
        if len(broad):
            vi_page(group, [entry(r, f"FWHM {r['fwhm_kms']:.0f} km/s") for r in broad[:6]], d["vi"] / "broad_lines.png",
                    dpi=int(cfg["dpi"]), catalog=cat)
        notes["broad"] = len(broad)

    # -- quality: the trace self-calibration tables (the trace-performance report is in RomanXYZ_cal) -----------------
    tc = group / "grism/tracecal"
    for f in ("trace_offsets.ecsv", "trace_offsets_per_source.ecsv"):
        if (tc / f).exists():
            shutil.copy2(tc / f, d["quality"] / f)
    _readme(out, group, cfg, len(spec), len(conf), notes, config)
    log(f"[products] done: {out} ({time.time() - t0:.0f}s)")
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
| `imaging/` | `<band>_mosaic.asdf`: north-up mosaic per band at the native pixel scale, every exposure of the group (arrays `data` e-/s, `weight` inverse variance, `nexp`; `wcs` FITS keywords; `meta`), with `<band>_mosaic.png` and `rgb_mosaic.png` previews; `overview.png`: binned direct + grism frames, robust emitters circled; `direct_catalog.ecsv` (several bands: detected in one, `mag_<band>` of all) |
| `catalogs/` | `spec_catalog.ecsv`: the {n_spec} direct-image sources with S/N >= {cfg['min_snr']:g} and a spectrum (best line, z, flags, file names); `line_candidates.ecsv`: the line search's candidates, up to 3 redshifts per source (`rank` 1 = best, by `score_eff` = score x (1 - contam_frac); `contam_edge`: on an edge of the contamination model); `emitters_robust.ecsv` ({n_conf}); `emission_lines.ecsv`: all common lines measured at each robust emitter's z; `broad_line_candidates.ecsv`; `oiii_halpha_pairs.ecsv` ([OIII]5008 and Halpha each detected in every exposure at the rest-frame wavelength ratio) |
| `spectra/2d/` | combined 2-D products (one FITS per source; see below) |
| `spectra/1d/` | 1-D spectra (`wavelength_um`, boxcar `flux`/`fluxerr`/`line_flux`/`contam`/`flux_cov`, the same with `_opt` for the optimal extraction, `contam_err`) |
| `stamps/`, `linemaps/` | emission-line stamps (native pixels, per exposure) and line maps of the line-emitter sample (robust emitters and [OIII] + Halpha pairs) |
| `vi/` | VI pages of the robust emitters (best first, 5 per page): direct stamp, each exposure and the coadd in 2-D, 1-D; the measured line red, common lines at its z labelled; `broad_lines.png`: the broad-line candidates |
| `quality/` | the trace self-calibration tables (`trace_offsets.ecsv`: per-SCA offsets and wavelength-zero-point scatter) |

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
planes; loop over exposures with `i < NFRAMEHD` (lazy FITS reads then never touch the large planes). File format 2
(`PRODVER = 2`): the per-exposure planes are in the sidecar `*_exp.fits`, with the exposure table and traces
(`EXPOSURES`, `EXPTRACE`) in `*_comb.fits`; open with `romanxyz.grism.spec2d.open_2d` (then `h["SPEC2D-3"]` etc.).
Direct image (from the band mosaics): `DIRECT_<band>` north-up cut-out with WCS; `ALIGN_<band>` (per exposure) and
`ALIGNROLL_<band>` (per roll coadd) cubes resampled on the strip geometry -- rows = the 2-D rows (cross-dispersion),
columns along increasing wavelength (`ROWPA<i>`, `COLPA<i>`). Line stamps are in `stamps/` (copied into the 2-D
product as `STAMP_*` only with `grism.stamps.embed_in_2d`).
Extended sources (header `EXTENDED = T`: direct-image half-light radius >= `EXTMINR` px) carry all of the above;
compact sources keep the coadd and, per exposure, only `LINE2D-i`, `WHT2D-i`, `DQ2D-i`, `WAVE-i` (the exposure's
SCA / position / roll / Jacobian on the `WAVE-i` and `LINE2D-i` headers), no per-roll coadds, no `ALIGNROLL_*`.
Fluxes: f_lambda in {config.get('grism', {}).get('extraction', {}).get('flux_scale', '1e-17')} erg/s/cm^2/A; line
fluxes in `emission_lines.ecsv` in 1e-17 erg/s/cm^2.

## Robust emitters

`emitters_robust.ecsv` is the robust sample of `romanxyz.post.emitters` (written by `romanxyz run-post-group --step
emitters`; the product build makes it when the group has none): the best line-search candidate of each source
with the line search's quality flags clean, anchor S/N >= 10, contamination <= 20 %, FWHM 15-250 A, on the source's
trace, and confirmed in the exposures (S/N >= 3 in every exposure, or in each of two interleaved halves of many,
with consistent fluxes); stars vetoed. The redshift is the adopted z_best where `post/redshifts_best.ecsv` exists
(`z_ls`: the line search's). `tilted_line` flags grism streaks (a flag, not a cut).

Ownership (`ownership`): every catalogued source whose trace passes through the line's pixel is a candidate owner,
with the wavelength the line would have in its spectrum; a candidate on whose trace the line is centred and for
which it is photometrically possible is scored by the partner lines its own spectrum shows at the redshift that
implies. Lines a neighbour's partner lines confirm (and the target's do not) are removed
(`lines_owned_by_neighbours.ecsv`: owner_id, owner_z); `ambiguous` ones are kept and labelled.

With one roll, a neighbour's line on the same trace cannot be told from the source's own: treat single-line
redshifts as provisional until a second roll or a partner line confirms them.

## Notes

{chr(10).join(f'- {k}: {v}' for k, v in notes.items()) or '- none'}
- The absolute wavelength zero point rests on the sensitivity cut-on / cut-off until a known-wavelength source
  confirms it.
"""
    (out / "README.md").write_text(text)

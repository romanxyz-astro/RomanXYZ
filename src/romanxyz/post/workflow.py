"""Post-processing of one group's extracted spectra (``romanxyz run-post-group``).

Steps (``--step`` selects one; ``all`` runs those enabled under ``post:``)::

    photz    EAZY photometric redshifts from a Roman photometry table (post/photz.py)
    lineid   line-template redshifts with posteriors, optionally with the photo-z prior (post/lineid.py)
    model    a learned spectral model on the 1-D and 2-D spectra (post/model.py; restricted weights)

``lineid`` and ``model`` write tables with the same leading columns
(:data:`COMMON_COLUMNS`) to ``post/redshifts_<method>.ecsv``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from astropy.table import Table

from ..parallel import map_workers

VALID_STEPS = ["photz", "lineid", "model", "all"]
#: Leading columns shared by every redshift table: z (best), p_best (its probability),
#: label (anchor line or class), the runner-up, and the number of lines it rests on.
COMMON_COLUMNS = ["ID", "method", "z", "p_best", "label", "z_second", "p_second", "n_lines", "flags"]


def post_dirs(root: Path) -> dict[str, Path]:
    return {"post": root / "post", "photz": root / "post" / "photz"}


def run_post_group(group_manifest, output_root, config: dict, step: str = "all", overwrite: bool = False, n_workers: int = 1) -> dict:
    if step not in VALID_STEPS:
        raise ValueError(f"step must be one of {VALID_STEPS}")
    from ..restricted import enforce

    restricted = enforce({**config, "output_root": str(output_root)})
    table = Table.read(group_manifest, format="ascii.ecsv") if not isinstance(group_manifest, Table) else group_manifest
    group_id = str(table["group_id"][0])
    root = Path(output_root) / group_id
    dirs = post_dirs(root)
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    pcfg = dict(config.get("post", {}))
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
        rows = [r for chunk in map_workers(_lineid_chunk, tasks, n_workers) for r in chunk]
        path = dirs["post"] / "redshifts_lineid.ecsv"
        _write(rows, path, {"method": "lineid", "photz_pz": pz or "", "photz_weight": float(li_cfg.get("photz_weight", 0.5)),
                            "restricted": restricted})
        out["lineid"] = str(path)

    m_cfg = dict(pcfg.get("model", {}))
    if step == "model" or (step == "all" and m_cfg.get("enabled", False)):
        from .model import load_model, predict_files

        model = load_model(m_cfg, config)
        rows = predict_files(model, spectra, root / "grism" / "extract2d")
        path = dirs["post"] / f"redshifts_{model.name}.ecsv"
        _write(rows, path, {"method": model.name, "weights": "restricted" if restricted else str(m_cfg.get("weights")),
                            "restricted": True})
        out["model"] = str(path)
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


def _lineid_chunk(task) -> list[dict]:
    from ..grism.extract1d import read_1d_spectrum
    from .lineid import PhotPrior, identify_spectrum
    from .photz import load_pz

    cfg = task["cfg"]
    pz = load_pz(task["photz_pz"]) if task["photz_pz"] else {}
    bands = {}
    if task.get("photometry") and cfg.get("lyman_break", True):
        phot = Table.read(task["photometry"])
        names = [c[2:] for c in phot.colnames if c.startswith("f_")]
        bands = {int(r["ID"]): {b: (float(r[f"f_{b}"]), float(r[f"e_{b}"])) for b in names} for r in phot}
    est = str(cfg.get("estimator", "optimal"))
    rows = []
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
        r = identify_spectrum(np.asarray(spec["wavelength_um"], float), np.asarray(spec[line], float), np.asarray(spec[err], float),
                              phot=prior, detect_snr=float(cfg.get("detect_snr", 4.0)))
        rows.append({"ID": sid, "method": "lineid", "z": r.z, "p_best": r.p_best, "label": r.anchor, "z_second": r.z_second,
                     "p_second": r.p_second, "n_lines": r.n_lines, "flags": ",".join(r.flags), "anchor_second": r.anchor_second,
                     "gain": r.gain, "logpost": r.logpost, "prior_terms": r.prior_terms, "noise_scale": r.noise_scale,
                     "n_peaks": r.n_peaks, "line_snr": json.dumps({k: round(v, 2) for k, v in r.meas_snr.items()}), "file": Path(f).name})
    return rows

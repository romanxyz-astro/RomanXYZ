"""Interface for learned spectral models (a foundation model later; a random-forest placeholder now).

A model maps one source's 1-D spectrum and 2-D coadd to a redshift, its
probability distribution and a label.  Any object with ``name`` and
``predict(features) -> dict`` (keys ``z, z_lo, z_hi, p_best, label,
z_second, p_second``) fits; :func:`features` builds the inputs from the
RomanXYZ products so every model sees the same thing.

**Weights are restricted.**  They are read only from under the restricted root
(``restricted_root`` / ``$ROMANXYZ_RESTRICTED_ROOT``); RomanXYZ never ships or
downloads them, :func:`load_model` refuses a path elsewhere, and every table
made with a model is marked ``RESTRICT``.

The placeholder (:class:`RandomForestModel`) is a scikit-learn random forest
trained on simulated spectra (``scripts/validation/train_model_placeholder.py``);
its p(z) is the spread of the trees' predictions.  It stands in for the API,
not for the science.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

#: Feature grid: the 1-D S/N spectrum and the 2-D coadd's cross-dispersion profile, in bins of 0.01 um.
FEATURE_EDGES_UM = np.arange(0.97, 1.92 + 1e-9, 0.01)
FEATURE_VERSION = 1


def features(spec1d, spec2d_path=None) -> np.ndarray:
    """Model inputs of one source: 1-D line S/N per bin, and the 2-D line S/N in 3 cross-dispersion bands per bin.

    1-D: ``line_flux_opt / fluxerr_opt`` averaged (in quadrature-weighted S/N) per bin.
    2-D: ``LINE2D * sqrt(WHT2D)`` of the combined coadd in rows 7-9, 10, 11-13 (the trace
    centre is row 10), averaged per bin: the line's spatial extent and asymmetry.
    """

    edges = FEATURE_EDGES_UM
    w = np.asarray(spec1d["wavelength_um"], float)
    snr = np.asarray(spec1d["line_flux_opt"], float) / np.asarray(spec1d["fluxerr_opt"], float)
    idx = np.digitize(w, edges) - 1
    nb = edges.size - 1
    one = np.zeros(nb)
    for k in range(nb):
        s = snr[(idx == k) & np.isfinite(snr)]
        one[k] = s.sum() / np.sqrt(s.size) if s.size else 0.0
    two = np.zeros((3, nb))
    if spec2d_path is not None and Path(spec2d_path).exists():
        from astropy.io import fits

        with fits.open(spec2d_path) as h:
            line = np.asarray(h["LINE2D"].data, float)
            wht = np.asarray(h["WHT2D"].data, float)
            wl = h["LINE2D"].header["WAVE_1"] + np.arange(line.shape[1]) * h["LINE2D"].header["D_WAVE"]
        c = line.shape[0] // 2
        s2 = np.where(wht > 0, line * np.sqrt(wht), 0.0)
        bands = (s2[c - 3:c].sum(0), s2[c], s2[c + 1:c + 4].sum(0))
        idx2 = np.digitize(wl, edges) - 1
        for j, b in enumerate(bands):
            for k in range(nb):
                sel = idx2 == k
                two[j, k] = b[sel].mean() if sel.any() else 0.0
    return np.nan_to_num(np.concatenate([one, two.ravel()]), nan=0.0, posinf=0.0, neginf=0.0)


class RandomForestModel:
    """Placeholder: a random forest regressing z; p(z) from the spread of its trees."""

    name = "rf_placeholder"

    def __init__(self, forest, meta: dict | None = None):
        self.forest = forest
        self.meta = dict(meta or {})

    def predict(self, x: np.ndarray) -> dict:
        x = np.atleast_2d(x)
        trees = np.array([t.predict(x) for t in self.forest.estimators_])[:, 0]
        z = float(np.median(trees))
        lo, hi = np.percentile(trees, [16, 84])
        near = np.abs(trees - z) <= 0.05 * (1 + z)
        far = trees[~near]
        z2 = float(np.median(far)) if far.size else np.nan
        return {"z": z, "z_lo": float(lo), "z_hi": float(hi), "p_best": float(near.mean()), "label": "",
                "z_second": z2, "p_second": float(1 - near.mean()) if far.size else 0.0}

    def save(self, path) -> Path:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"forest": self.forest, "meta": {**self.meta, "feature_version": FEATURE_VERSION}}, path)
        return path


def load_model(model_cfg: dict, config: dict | None = None):
    """The model named by ``post.model``: weights must lie under the restricted root."""

    from ..restricted import RestrictedDataError, is_under, restricted_root

    weights = model_cfg.get("weights")
    root = restricted_root(config or {})
    if not weights:
        raise ValueError("post.model.weights is not set")
    if root is None or not is_under(weights, root):
        raise RestrictedDataError(f"model weights must be kept under the restricted root ({root}); got {weights}")
    if not Path(weights).exists():
        raise FileNotFoundError(f"{weights} not found (weights are not distributed with RomanXYZ)")
    kind = str(model_cfg.get("kind", "rf_placeholder"))
    if kind != "rf_placeholder":
        raise ValueError(f"unknown model kind {kind!r}")
    import joblib

    blob = joblib.load(weights)
    if blob.get("meta", {}).get("feature_version") != FEATURE_VERSION:
        raise ValueError("model was trained on a different feature version")
    return RandomForestModel(blob["forest"], blob["meta"])


def predict_files(model, spectra, extract2d_dir) -> list[dict]:
    from ..grism.extract1d import read_1d_spectrum
    from .workflow import source_id

    rows = []
    for f in spectra:
        sid = source_id(f)
        s2 = Path(extract2d_dir) / Path(f).name.replace("spec_1d", "spec_2d").replace(".dat", ".fits")
        r = model.predict(features(read_1d_spectrum(f), s2))
        rows.append({"ID": sid, "method": model.name, "z": r["z"], "p_best": r["p_best"], "label": r["label"],
                     "z_second": r["z_second"], "p_second": r["p_second"], "n_lines": -1, "flags": "",
                     "z_lo": r["z_lo"], "z_hi": r["z_hi"], "file": Path(f).name})
    return rows

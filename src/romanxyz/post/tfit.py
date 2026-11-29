"""Full-spectrum template redshifts from the grism spectrum alone (``romanxyz run-post-group --step tfit``).

The line ID (post/lineid.py) uses only the continuum-filtered lines.  Bright galaxies with weak lines, and passive
galaxies with none, carry their redshift in the continuum: the 4000 A / Balmer break, the CaII H+K, G-band, Mgb, NaD
and TiO features, the 1.6 um stellar bump.  This step fits the whole decontaminated spectrum, as grizli does, with no
photometry and no prior:

* data: ``flux - contam`` of the chosen extraction (``estimator``: ``optimal`` -> ``*_opt`` columns), in the usable
  G150 range (:func:`romanxyz.post.lineid.prepare_spectrum`), with
  ``sigma^2 = fluxerr^2 + contam_err^2 + (sys_frac * flux)^2`` (the last term: template mismatch on bright sources);
* model: a non-negative combination of eazy-py's ``blue_sfhz_13`` templates (their z ~ 0 column; stellar continuum
  with nebular lines), smoothed to the G150 line-spread function (a Gaussian of constant sigma in ln lambda, the
  median over the band), plus additive Legendre polynomials of order ``poly_order`` in wavelength (both signs, so
  free) that absorb flux-calibration and continuum-shape errors;
* grid: ln(1 + z) from ``z_min`` to ``z_max`` in steps of ``dlnz``; at each step one NNLS solve gives chi2(z).

The adopted redshift is the global chi2 minimum, refined by a parabola through the three grid points around it.
Every other local minimum at least ``min_sep_dlnz`` away (in ln(1 + z)) is kept as a candidate, best first, up to
``n_candidates``.  ``tfit_gain = chi2_poly - chi2_min`` (``chi2_poly``: the polynomial-only fit) measures how much the
spectral structure of the templates adds; ``dchi2`` (runner-up chi2 minus best) how unique the redshift is.
``p_best`` / ``p_second`` are the nominal exp(-chi2 / 2) weights of the candidates, normalised over them: with
correlated pixel noise they are not calibrated probabilities.

Products (``post/``): ``redshifts_tfit.ecsv`` (the common redshift columns, then ``chi2_min, chi2_poly, chi2_red,
tfit_gain, dchi2, npix, candidates``) and, with ``save_chi2``, ``tfit_chi2.npz`` (``ids``, ``lnz`` grid, ``chi2``
(n, n_z) float32, ``chi2_poly``, ``npix``) for downstream use.

Needs eazy-py and its data (the optional ``post`` environment: ``pixi run -e post fetch-eazy``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Defaults (``post.tfit``).
TFIT_DEFAULTS = {
    "enabled": False,
    "estimator": "optimal",      # optimal | boxcar: which extraction's flux / fluxerr / contam / contam_err
    "templates": "blue_sfhz_13",  # eazy-py templates/sfhz/<name>.param
    "z_min": 0.03,
    "z_max": 3.6,
    "dlnz": 1.0e-3,              # step in ln(1 + z); the G150 LSF sigma is ~7e-4 in ln lambda
    "poly_order": 10,            # additive Legendre nuisance order; -1: none
    "sys_frac": 0.03,            # fractional flux error added in quadrature
    "min_pix": 150,              # fewer usable pixels: no fit
    "n_candidates": 5,
    "min_sep_dlnz": 0.01,        # candidates are local minima at least this far apart in ln(1 + z)
    "save_chi2": True,           # post/tfit_chi2.npz
}
#: Template rest-frame grid: ln lambda from 1500 to 20000 A in steps of 1e-4 (finer than the LSF).
REST_LNL = np.arange(np.log(1500.0), np.log(20000.0), 1e-4)
_TEMPLATES: dict = {}


def load_templates(name: str = "blue_sfhz_13") -> np.ndarray:
    """Rest-frame templates (n_templates, len(REST_LNL)) from eazy-py's ``templates/sfhz/<name>.param``.

    The sfhz templates are tabulated per redshift (their star-formation histories end at the age of the Universe);
    the first (z ~ 0) column is used at every redshift, the grism constrains the spectral shape, not the age."""

    if name not in _TEMPLATES:
        import contextlib
        import io

        from .photz import eazy_data

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):  # eazy is chatty
            data = eazy_data()
        param = data / "templates" / "sfhz" / f"{name}.param"
        files = [line.split()[1] for line in param.read_text().splitlines() if line.strip() and not line.startswith("#")]
        from astropy.io import fits

        rows = []
        for f in files:
            with fits.open(data / f) as h:
                d = h[1].data
                w = np.asarray(d["wave"], float)
                fl = np.asarray(d["flux"], float)
                fl = fl[:, 0] if fl.ndim == 2 else fl
            rows.append(np.interp(REST_LNL, np.log(w), fl))
        _TEMPLATES[name] = np.array(rows)
    return _TEMPLATES[name]


def lnz_grid(z_min: float = TFIT_DEFAULTS["z_min"], z_max: float = TFIT_DEFAULTS["z_max"],
             dlnz: float = TFIT_DEFAULTS["dlnz"]) -> np.ndarray:
    return np.arange(np.log1p(z_min), np.log1p(z_max), dlnz)


def smooth_templates(T: np.ndarray, sigma_ln: float, dln: float = 1e-4) -> np.ndarray:
    """Gaussian smoothing of templates on a uniform ln-lambda grid (step ``dln``) to ``sigma_ln``."""

    k = int(np.ceil(4 * sigma_ln / dln))
    x = np.arange(-k, k + 1) * dln
    g = np.exp(-0.5 * (x / sigma_ln) ** 2)
    g /= g.sum()
    return np.array([np.convolve(t, g, mode="same") for t in T])


def legendre_basis(x: np.ndarray, order: int) -> np.ndarray:
    """(order + 1, len(x)) Legendre polynomials on x mapped to [-1, 1]."""

    if order < 0:
        return np.zeros((0, x.size))
    from numpy.polynomial import legendre

    u = 2 * (x - x.min()) / (x.max() - x.min()) - 1
    return np.array([legendre.legval(u, np.eye(order + 1)[k]) for k in range(order + 1)])


def _nnls_chi2(A: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import nnls

    nrm = np.sqrt((A ** 2).sum(0))
    nrm[nrm == 0] = 1
    try:
        _, r = nnls(A / nrm, y, maxiter=200)
    except RuntimeError:  # iteration limit: no solution at this step
        return np.nan
    return r ** 2


def chi2_minima(lnz: np.ndarray, chi2: np.ndarray, n: int = 5, min_sep: float = 0.01) -> list[tuple[float, float]]:
    """``[(z, chi2), ...]``: local minima of chi2(ln(1 + z)) at least ``min_sep`` apart, best first, each refined by
    a parabola through its three grid points (grid-edge minima unrefined)."""

    c = np.where(np.isfinite(chi2), chi2, np.inf)
    if not np.isfinite(c).any():
        return []
    left = np.r_[np.inf, c[:-1]]
    right = np.r_[c[1:], np.inf]
    idx = np.flatnonzero((c <= left) & (c <= right) & np.isfinite(c))
    idx = idx[np.argsort(c[idx], kind="stable")]
    step = lnz[1] - lnz[0] if lnz.size > 1 else 0.0
    out, taken = [], []
    for j in idx:
        if any(abs(lnz[j] - lnz[t]) < min_sep for t in taken):
            continue
        taken.append(j)
        lz, cm = lnz[j], c[j]
        if 0 < j < c.size - 1 and np.isfinite(c[j - 1]) and np.isfinite(c[j + 1]):
            a, b, d = c[j - 1], c[j], c[j + 1]
            den = a - 2 * b + d
            if den > 0:
                off = float(np.clip(0.5 * (a - d) / den, -1, 1))
                lz, cm = lz + off * step, b + 0.5 * (d - a) * off + 0.5 * den * off ** 2
        out.append((float(np.expm1(lz)), float(cm)))
        if len(out) >= n:
            break
    return out


@dataclass
class TfitResult:
    z: float = np.nan
    chi2_min: float = np.nan
    chi2_poly: float = np.nan     # polynomial-only fit
    npix: int = 0
    n_par: int = 0
    candidates: list = field(default_factory=list)   # [(z, chi2)], best first
    chi2: np.ndarray | None = None                   # on the lnz grid

    @property
    def dchi2(self) -> float:
        return self.candidates[1][1] - self.candidates[0][1] if len(self.candidates) > 1 else np.inf

    @property
    def chi2_red(self) -> float:
        dof = self.npix - self.n_par
        return self.chi2_min / dof if dof > 0 else np.nan

    def probabilities(self) -> np.ndarray:
        if not self.candidates:
            return np.zeros(0)
        c = np.array([cm for _, cm in self.candidates])
        w = np.exp(-0.5 * (c - c.min()))
        return w / w.sum()


def fit_spectrum(wave_um, flux, fluxerr, contam=None, contam_err=None, lnz: np.ndarray | None = None,
                 templates: str = "blue_sfhz_13", poly_order: int = 10, sys_frac: float = 0.03, min_pix: int = 150,
                 n_candidates: int = 5, min_sep_dlnz: float = 0.01, block: int = 64) -> TfitResult:
    """chi2(z) of the template + Legendre-nuisance fit to ``flux - contam`` (see the module docstring)."""

    from .lineid import prepare_spectrum
    from .lines import instrumental_sigma_A

    lnz = lnz_grid() if lnz is None else np.asarray(lnz, float)
    flux = np.asarray(flux, float)
    cont = np.zeros_like(flux) if contam is None else np.nan_to_num(np.asarray(contam, float))
    cerr = np.zeros_like(flux) if contam_err is None else np.nan_to_num(np.asarray(contam_err, float))
    wave_A, f, e, good = prepare_spectrum(wave_um, flux - cont, fluxerr)
    if good.sum() < min_pix:
        return TfitResult(npix=int(good.sum()))
    dw = float(np.median(np.diff(wave_A)))
    sigma_ln = float(np.median(instrumental_sigma_A(wave_A[good], dw, None))) / float(np.median(wave_A[good]))
    Ts = smooth_templates(load_templates(templates), sigma_ln)
    x = np.log(wave_A[good])
    y = f[good]
    s = np.sqrt(e[good] ** 2 + cerr[good] ** 2 + (sys_frac * np.abs(y)) ** 2)
    yw = y / s
    P = legendre_basis(x, poly_order)
    Pw = (np.vstack([P, -P]) / s).T                      # both signs: NNLS leaves the polynomial free
    chi2 = np.full(lnz.size, np.nan)
    for i0 in range(0, lnz.size, block):                 # template interpolation vectorised over a block of z
        lz = lnz[i0:i0 + block]
        xr = (x[None, :] - lz[:, None]).ravel()
        Tz = np.array([np.interp(xr, REST_LNL, t, left=0.0, right=0.0) for t in Ts]).reshape(len(Ts), lz.size, x.size)
        for k in range(lz.size):
            chi2[i0 + k] = _nnls_chi2(np.hstack([(Tz[:, k, :] / s).T, Pw]), yw)
    chi2_poly = _nnls_chi2(Pw, yw) if Pw.size else float((yw ** 2).sum())
    cands = chi2_minima(lnz, chi2, n_candidates, min_sep_dlnz)
    return TfitResult(z=cands[0][0] if cands else np.nan, chi2_min=cands[0][1] if cands else np.nan, chi2_poly=chi2_poly,
                      npix=int(good.sum()), n_par=len(Ts) + P.shape[0], candidates=cands, chi2=chi2)


def fit_file(path, cfg: dict | None = None, lnz: np.ndarray | None = None) -> TfitResult:
    """Fit one RomanXYZ 1-D product (``spec_1d_*.dat``)."""

    from ..grism.extract1d import read_1d_spectrum

    c = {**TFIT_DEFAULTS, **(cfg or {})}
    spec = read_1d_spectrum(path)
    sfx = "_opt" if str(c["estimator"]) == "optimal" else ""
    col = lambda n: np.asarray(spec[n + sfx], float) if n + sfx in spec.colnames else None  # noqa: E731
    lnz = lnz_grid(c["z_min"], c["z_max"], c["dlnz"]) if lnz is None else lnz
    return fit_spectrum(np.asarray(spec["wavelength_um"], float), col("flux"), col("fluxerr"), col("contam"), col("contam_err"),
                        lnz=lnz, templates=str(c["templates"]), poly_order=int(c["poly_order"]), sys_frac=float(c["sys_frac"]),
                        min_pix=int(c["min_pix"]), n_candidates=int(c["n_candidates"]), min_sep_dlnz=float(c["min_sep_dlnz"]))


def result_row(sid: int, r: TfitResult, file: str = "") -> dict:
    p = r.probabilities()
    c = r.candidates
    return {"ID": int(sid), "method": "tfit", "z": r.z, "p_best": float(p[0]) if p.size else np.nan, "label": "template",
            "z_second": c[1][0] if len(c) > 1 else np.nan, "p_second": float(p[1]) if p.size > 1 else 0.0, "n_lines": 0,
            "flags": "" if c else "no_fit", "chi2_min": r.chi2_min, "chi2_poly": r.chi2_poly, "chi2_red": r.chi2_red,
            "tfit_gain": r.chi2_poly - r.chi2_min if c else np.nan, "dchi2": r.dchi2 if np.isfinite(r.dchi2) else np.nan,
            "npix": r.npix, "candidates": json.dumps([[round(z, 5), round(cm - c[0][1], 2)] for z, cm in c]), "file": file}


def _tfit_chunk(task) -> tuple[list[dict], list]:
    from .workflow import source_id

    c = task["cfg"]
    lnz = lnz_grid(c["z_min"], c["z_max"], c["dlnz"])
    rows, grids = [], []
    for f in task["files"]:
        sid = source_id(f)
        r = fit_file(f, c, lnz)
        rows.append(result_row(sid, r, Path(f).name))
        grids.append((sid, r.chi2 if r.chi2 is not None else np.full(lnz.size, np.nan), r.chi2_poly, r.npix))
    return rows, grids


def run_tfit(spectra, post_dir, cfg: dict | None = None, n_workers: int = 1) -> dict:
    """Fit every 1-D product in ``spectra``; write ``redshifts_tfit.ecsv`` (and ``tfit_chi2.npz``) under ``post_dir``."""

    from ..parallel import map_workers
    from .workflow import _write

    c = {**TFIT_DEFAULTS, **(cfg or {})}
    spectra = [str(p) for p in spectra]
    tasks = [{"files": spectra[i:i + 100], "cfg": c} for i in range(0, len(spectra), 100)]
    chunks = map_workers(_tfit_chunk, tasks, n_workers)
    post_dir = Path(post_dir)
    path = post_dir / "redshifts_tfit.ecsv"
    _write([r for rs, _ in chunks for r in rs], path,
           {"method": "tfit", "templates": str(c["templates"]), "poly_order": int(c["poly_order"]), "sys_frac": float(c["sys_frac"]),
            "z_range": [float(c["z_min"]), float(c["z_max"])], "dlnz": float(c["dlnz"]),
            "candidates": "JSON [[z, chi2 - chi2_min], ...]: local chi2 minima, best first",
            "p_best": "nominal exp(-chi2/2) weights over the candidates (not calibrated)"})
    out = {"tfit": path}
    if c["save_chi2"]:
        g = [x for _, gs in chunks for x in gs]
        npz = post_dir / "tfit_chi2.npz"
        np.savez_compressed(npz, ids=np.array([x[0] for x in g], np.int64), lnz=lnz_grid(c["z_min"], c["z_max"], c["dlnz"]),
                            chi2=np.array([x[1] for x in g], np.float32).reshape(len(g), -1),
                            chi2_poly=np.array([x[2] for x in g], float), npix=np.array([x[3] for x in g], int))
        out["tfit_chi2"] = npz
    return out

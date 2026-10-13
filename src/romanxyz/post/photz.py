"""EAZY photometric redshifts from Roman WFI photometry (SAPPHIRES ``science/photz.py``, fitting part).

Input: a photometry table with ``ID`` and ``f_<band>``/``e_<band>`` in uJy for
any of the Roman bands F062, F087, F106, F129, F146, F158, F184, F213 (NaN
where not measured).  Each source is fitted against eazy-py's ``blue_sfhz_13``
templates (IGM included) one template at a time, with eazy's template error
function and a 5 % flux floor; p(z) is marginalised over templates.  As in
SAPPHIRES, one template at a time instead of eazy's non-negative combination:
with four bands a combination fits the photometry at almost any redshift and
p(z) comes out flat.

Products (``post/photz/``): ``photz.fits`` (one row per source: ``ID, n_bands,
z_phot, z_phot_p025/p16/p50/p84/p975, chi2, photz_ok``) and ``photz_pz.npz``
(``ids, zgrid, pz``; p(z) peak-normalised, float16).  :func:`load_pz` reads the
p(z) back for :class:`romanxyz.post.lineid.PhotPrior`.

Needs the optional ``post`` environment (``pixi run -e post ...``) and eazy-py's
data (``pixi run -e post fetch-eazy``, ~220 MB, includes the Roman filter curves).
"""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path

import numpy as np

#: eazy FILTER.RES.latest numbers of the Roman WFI imaging filters (roman_*_sci02, v20240301).
FILTER_NUMBER = {"F062": 425, "F087": 426, "F106": 427, "F129": 428, "F158": 429, "F184": 430, "F146": 431, "F213": 432}
MIN_BANDS = 3
Z_MIN, Z_MAX, Z_STEP = 0.01, 12.0, 0.01
SYS_ERR = 0.05
TEF_SCALE = 0.2


def eazy_data() -> Path:
    try:
        import eazy
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("EAZY photo-z needs the optional 'post' environment: pixi run -e post ...") from exc
    path = Path(eazy.__file__).parent / "data" / "eazy-photoz"
    if not (path / "templates").exists():
        raise FileNotFoundError(f"eazy-py data not found in {path}; run `pixi run -e post fetch-eazy` once")
    return path


def _params() -> dict:
    data = eazy_data()
    return {"FILTERS_RES": str(data / "filters" / "FILTER.RES.latest"),
            "TEMPLATES_FILE": str(data / "templates" / "sfhz" / "blue_sfhz_13.param"),
            "TEMP_ERR_FILE": str(data / "templates" / "TEMPLATE_ERROR.eazy_v1.0")}


@contextlib.contextmanager
def _in_eazy_data():
    """Template files list their spectra relative to the eazy-photoz tree; eazy is chatty."""

    cwd = os.getcwd()
    os.chdir(eazy_data())
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            yield
    finally:
        os.chdir(cwd)


def zgrid() -> np.ndarray:
    import eazy.utils

    return np.asarray(eazy.utils.log_zgrid([Z_MIN, Z_MAX], Z_STEP), float)


def template_setup(bands, n_proc: int = 1) -> dict:
    """Template fluxes through ``bands`` at every redshift (IGM included) and the template error function.

    ``verbose=2`` matters: eazy-py's ``TemplateGrid`` stores the parallel
    integration only when ``verbose > 1`` (SAPPHIRES note for 0.8.7).
    """

    import eazy.filters
    import eazy.photoz
    import eazy.templates

    params = _params()
    zg = zgrid()
    with _in_eazy_data():
        templates = eazy.templates.read_templates_file(params["TEMPLATES_FILE"])
        grid = eazy.photoz.TemplateGrid(zg, templates, RES=params["FILTERS_RES"], f_numbers=[FILTER_NUMBER[b] for b in bands],
                                        add_igm=True, n_proc=n_proc, verbose=2)
        res = eazy.filters.FilterFile(params["FILTERS_RES"])
        pivots = [float(res[FILTER_NUMBER[b]].pivot) for b in bands]
        tef = eazy.templates.TemplateError(params["TEMP_ERR_FILE"], filter_wavelengths=pivots, scale=1.0)
        tef_grid = np.array([np.atleast_1d(tef(z)) for z in zg], float)
    tempfilt = np.asarray(grid.tempfilt, float)
    norm = np.nanmax(tempfilt, axis=(0, 2))
    if not np.all(norm > 0):
        raise RuntimeError("eazy returned an empty template grid")
    return {"bands": list(bands), "zgrid": zg, "tempfilt": (tempfilt / norm[None, :, None]).astype(np.float32),
            "tef": tef_grid.astype(np.float32)}


def fit_single_templates(flux: np.ndarray, err: np.ndarray, setup: dict) -> dict:
    """chi2(z) with one free, non-negative amplitude per template; p(z) marginalised over templates.

    ``flux``/``err``: (N, NF) in uJy, NaN where a band is missing.  (SAPPHIRES ``photz.fit_single_templates``.)
    """

    M = setup["tempfilt"]
    zg = setup["zgrid"]
    f = np.asarray(flux, np.float32)
    e = np.asarray(err, np.float32)
    good = np.isfinite(f) & np.isfinite(e) & (e > 0)
    f = np.where(good, f, 0.0).astype(np.float32)
    pos = np.clip(f, 0.0, None)
    var = (e**2)[:, None, :] + (SYS_ERR * pos)[:, None, :] ** 2 + (TEF_SCALE * setup["tef"][None, :, :] * pos[:, None, :]) ** 2
    w = np.where(good[:, None, :], 1.0 / np.where(var > 0, var, np.inf), 0.0).astype(np.float32)
    num = np.einsum("nzf,nf,ztf->nzt", w, f, M, optimize=True)
    den = np.einsum("nzf,ztf->nzt", w, M * M, optimize=True)
    ff = np.einsum("nzf,nf->nz", w, f * f, optimize=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        amp = np.clip(np.where(den > 0, num / den, 0.0), 0.0, None)
    chi2 = ff[:, :, None] - 2 * amp * num + amp**2 * den
    best = np.nanmin(np.nanmin(chi2, axis=2), axis=1)
    pz = np.exp(-0.5 * (chi2 - best[:, None, None])).sum(axis=2)
    norm = np.trapezoid(pz, zg, axis=1)
    pz = pz / np.where(norm > 0, norm, 1.0)[:, None]
    iz = np.argmax(pz, axis=1)
    rows = np.arange(len(f))
    it = np.argmin(chi2[rows, iz, :], axis=1)
    cdf = np.concatenate([np.zeros((len(f), 1)), np.cumsum(0.5 * (pz[:, 1:] + pz[:, :-1]) * np.diff(zg)[None, :], axis=1)], axis=1)
    pct = np.array([[np.interp(q, c, zg) for q in (0.025, 0.16, 0.5, 0.84, 0.975)] for c in cdf]) if len(f) else np.zeros((0, 5))
    return {"z_phot": zg[iz], "pct": pct, "chi2": chi2[rows, iz, it],
            "pz": (pz / np.maximum(pz.max(axis=1, keepdims=True), 1e-30)).astype(np.float16), "zgrid": zg}


def run_photz(photometry, out_dir, n_proc: int = 1, chunk: int = 2000) -> dict:
    """Fit every source of a photometry table (path or Table); writes ``photz.fits`` and ``photz_pz.npz``."""

    from astropy.table import Table

    phot = Table.read(photometry) if not isinstance(photometry, Table) else photometry
    bands = [b for b in FILTER_NUMBER if f"f_{b}" in phot.colnames and f"e_{b}" in phot.colnames]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flux = np.stack([np.asarray(phot[f"f_{b}"], float) for b in bands], axis=1) if bands else np.zeros((len(phot), 0))
    err = np.stack([np.asarray(phot[f"e_{b}"], float) for b in bands], axis=1) if bands else np.zeros((len(phot), 0))
    n_bands = (np.isfinite(flux) & np.isfinite(err) & (err > 0)).sum(axis=1)
    res = Table({"ID": np.asarray(phot["ID"], int), "n_bands": n_bands})
    for name in ("z_phot", "z_phot_p025", "z_phot_p16", "z_phot_p50", "z_phot_p84", "z_phot_p975", "chi2"):
        res[name] = np.full(len(phot), np.nan, np.float32)
    res["photz_ok"] = np.zeros(len(phot), bool)
    fit = np.where(n_bands >= MIN_BANDS)[0]
    pz_all, zg = None, None
    if len(bands) >= MIN_BANDS and len(fit):
        setup = template_setup(bands, n_proc=n_proc)
        zg = setup["zgrid"]
        pz_all = np.zeros((len(fit), zg.size), np.float16)
        for i in range(0, len(fit), chunk):
            sel = fit[i:i + chunk]
            r = fit_single_templates(flux[sel], err[sel], setup)
            res["z_phot"][sel] = r["z_phot"]
            for j, name in enumerate(("z_phot_p025", "z_phot_p16", "z_phot_p50", "z_phot_p84", "z_phot_p975")):
                res[name][sel] = r["pct"][:, j]
            res["chi2"][sel] = r["chi2"]
            res["photz_ok"][sel] = np.isfinite(r["z_phot"])
            pz_all[i:i + len(sel)] = r["pz"]
    res.meta.update({"bands": bands, "templates": "eazy sfhz/blue_sfhz_13, one template at a time (+IGM), no prior",
                     "sys_err": SYS_ERR, "tef_scale": TEF_SCALE, "min_bands": MIN_BANDS})
    res.write(out_dir / "photz.fits", overwrite=True)
    if pz_all is not None:
        np.savez(out_dir / "photz_pz.npz", ids=np.asarray(res["ID"])[fit], zgrid=zg, pz=pz_all)
    return {"table": out_dir / "photz.fits", "pz": out_dir / "photz_pz.npz" if pz_all is not None else None,
            "bands": bands, "n_fit": int(len(fit)), "n": len(phot)}


def load_pz(path) -> dict:
    """``{ID: (zgrid, pz)}`` from a ``photz_pz.npz`` (or any npz with ``ids``, ``zgrid``, ``pz``)."""

    data = np.load(path)
    zg = np.asarray(data["zgrid"], float)
    return {int(i): (zg, np.asarray(p, float)) for i, p in zip(data["ids"], data["pz"])}

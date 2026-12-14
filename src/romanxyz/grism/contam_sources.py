"""Per-source inputs of the contamination model: total-flux normalisation, spectra and extended light.

Built once per run (:func:`build_sources`, the contamination step) and stored beside the prepared frames
(``prepared/contam_sources/``, memory-mapped arrays + ``meta.json``), so that every frame's model and the own-trace
subtraction in extract2d / stamps use exactly the same numbers.

* **Normalisation** (``normalisation: total``): each source's model carries its *total* flux, ``f_tot_<band>`` (uJy)
  of the first band of ``norm_bands`` that is measured (the deep catalogue's Kron x c(r) totals), instead of the
  detection-band Kron flux (``normalisation: kron``, the historical model).
* **Spectra** (``sed.mode``): ``template`` -- the best of the photo-z templates (eazy ``blue_sfhz_13``, emission lines
  median-filtered out) at the source's photo-z, fitted to its multi-band totals (one free amplitude, one template at a
  time, as the photo-z); ``photometry`` -- log-linear interpolation of the multi-band totals between the band pivots
  (constant beyond the outermost ones); ``flat`` -- flat f_nu.  Each source falls back template -> photometry -> flat.
  The spectrum is stored as a multiplier of the flat-f_nu spectrum on :data:`WAVE_GRID_UM`, normalised to 1 over the
  normalisation band, with its fractional error ``sed_err``.  F146 is never used for colours (it spans the grism).
* **Extended light** (``extended``, sources brighter than ``extended.mag_limit``): the segmentation-masked direct
  image misses the PSF wings and the galaxy light beyond the segment.  Each such source gets a model
  ``A x (Sersic(n, r_e, q, theta) * PSF)`` outside its segment, with the empirical WFI PSF radial profile
  (:class:`RadialPSF`, stacked EDF-N stars, to ~10" + a power-law tail), ``r_e`` from the catalogue half-light radius
  minus the PSF's, ``n`` the better of ``sersic_n`` on the segment's outer pixels and ``A`` matching the model to the
  segment's flux; saturated / masked-core sources use the model everywhere.  The outer radius is where the light
  per detector column, ``F x 2 r I(r)``, falls below ``wing_floor_ujy``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

#: wavelength grid (um) of the stored spectrum multipliers (orders 0-2 included); linear interpolation in between.
WAVE_GRID_UM = np.round(np.arange(0.45, 2.30001, 0.025), 4)

#: top-hat approximations of the WFI imaging filters (um), for band means of a spectrum.
BAND_EDGES_UM = {"F062": (0.48, 0.76), "F087": (0.76, 0.977), "F106": (0.927, 1.192), "F129": (1.131, 1.454),
                 "F146": (0.927, 2.000), "F158": (1.380, 1.774), "F184": (1.683, 2.000), "F213": (1.950, 2.300)}
BAND_PIVOT_UM = {"F062": 0.620, "F087": 0.869, "F106": 1.060, "F129": 1.293, "F146": 1.464, "F158": 1.577,
                 "F184": 1.842, "F213": 2.125}
#: bands that carry colour (F146 spans the whole grism band: normalisation only)
COLOUR_BANDS = ("F062", "F087", "F106", "F129", "F158", "F184", "F213")
SED_KIND = {"flat": 0, "colours": 1, "photometry": 2, "template": 3}

#: Empirical WFI PSF radial profile (F146, the thumbnail and grism-spanning band): median of 230 unsaturated isolated
#: stars (16-19.5 mag) inside 12 px, 40 stars brighter than 16.5 mag beyond (scaled at 6-20 px), on the EDF-N
#: gain-fixed mosaics (0.1075"/px; nr_detect region A; scratch/nr_contam/psf_profile.py).  log10 of the surface
#: density per arcsec^2 of a unit-flux star; power law r^PSF_TAIL_BETA beyond the last point.  EE(0.32") 0.75,
#: EE(1.1") 0.91, EE(3.2") 0.978, EE(10.8") 0.996.
PSF_R_ARCSEC = np.array([0.0403, 0.1075, 0.1613, 0.2151, 0.2688, 0.336, 0.4301, 0.5377, 0.6721, 0.8603, 1.0754, 1.3173,
                         1.613, 1.9625, 2.4195, 2.9572, 3.6024, 4.4089, 5.3768, 6.5596, 8.0114, 9.7857])
PSF_LOG10 = np.array([1.036, 0.76, 0.418, 0.109, -0.151, -0.523, -0.944, -1.179, -1.393, -1.648, -1.861, -2.067, -2.298,
                      -2.558, -2.881, -3.23, -3.543, -3.797, -4.053, -4.303, -4.646, -5.011])
PSF_TAIL_BETA = -3.34

#: code defaults = the v1.2.0.1 model (configs/default.yaml switches the new inputs on)
DEFAULTS = {
    "normalisation": "kron",                # total | kron (historical: detection-band Kron flux)
    "norm_bands": ["F146", "F158", "F129", "F106", "F184", "F087", "F062", "F213"],
    "sed": {"mode": "flat", "bands": list(COLOUR_BANDS), "min_snr": 3.0, "min_bands": 2, "template_min_bands": 3,
            "templates": None, "photz": {}, "interp_floor": 0.08, "template_floor": 0.05, "max_err": 0.5},
    "extended": {"enabled": False, "mag_limit": 23.0, "sersic_n": [1.0, 4.0], "point_re_px": 0.3, "r_max_arcsec": 12.0,
                 "wing_floor_ujy": 0.005, "uncertainty": 0.5, "psf_profile": None},
}


def merged_config(cfg: dict | None) -> dict:
    """``DEFAULTS`` updated by ``cfg`` (one level deep for ``sed`` / ``extended``)."""

    cfg = dict(cfg or {})
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for k, v in cfg.items():
        if k in ("sed", "extended") and isinstance(v, dict):
            out[k].update(v)
        elif k in DEFAULTS:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# normalisation and spectra
# ---------------------------------------------------------------------------

def band_mean(fnu, band: str, grid=WAVE_GRID_UM) -> np.ndarray:
    """Photon-weighted mean f_nu of ``fnu`` (..., len(grid)) over the top-hat ``band``."""

    lo, hi = BAND_EDGES_UM[band]
    w = np.where((grid >= lo) & (grid <= hi), 1.0 / grid, 0.0)
    return np.asarray(fnu, float) @ w / w.sum()


def _col(catalog, name, n):
    return np.asarray(catalog[name], float) if name in catalog.colnames else np.full(n, np.nan)


def normalisation(catalog, zeropoint_ab: float, cfg: dict):
    """``(mag_ab, rel_err, band)`` of every source's model normalisation (``band`` '' = catalogue Kron flux)."""

    n = len(catalog)
    with np.errstate(invalid="ignore", divide="ignore"):
        kf = _col(catalog, "kron_flux", n)
        ke = _col(catalog, "kron_fluxerr", n)
        mag = -2.5 * np.log10(kf) + float(zeropoint_ab)
        rel = np.where((kf > 0) & np.isfinite(ke), ke / kf, 0.0)
    band = np.full(n, "", dtype="U8")
    if str(cfg.get("normalisation", "total")).lower() != "total":
        return mag, rel, band
    have = np.zeros(n, bool)
    for b in cfg.get("norm_bands", DEFAULTS["norm_bands"]):
        b = str(b).upper()
        f, e = _col(catalog, f"f_tot_{b}", n), _col(catalog, f"e_tot_{b}", n)
        ok = ~have & np.isfinite(f) & (f > 0)
        if not ok.any():
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            mag[ok] = 23.9 - 2.5 * np.log10(f[ok])
            rel[ok] = np.where(np.isfinite(e[ok]) & (e[ok] > 0), e[ok] / f[ok], 0.0)
        band[ok] = b
        have |= ok
    return mag, rel, band


def _band_photometry(catalog, bands, min_snr):
    n = len(catalog)
    f = np.column_stack([_col(catalog, f"f_tot_{b}", n) for b in bands]) if bands else np.zeros((n, 0))
    e = np.column_stack([_col(catalog, f"e_tot_{b}", n) for b in bands]) if bands else np.zeros((n, 0))
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0) & (f > min_snr * e)
    return f, e, ok


def photometric_seds(catalog, bands, norm_band, min_snr: float = 3.0, min_bands: int = 2, floor: float = 0.08,
                     max_err: float = 0.5):
    """Multi-band totals interpolated (log f_nu, linear in wavelength) between the band pivots; constant beyond.

    Returns ``(mult (N, G), err (N,), ok (N,))``: the multiplier of the flat spectrum normalised to 1 over each source's
    ``norm_band`` (its own photometric band mean; F146 when empty), NaN rows where fewer than ``min_bands`` bands have
    S/N >= ``min_snr``."""

    bands = [b for b in bands if b in BAND_PIVOT_UM and b != "F146"]
    f, e, ok = _band_photometry(catalog, bands, min_snr)
    piv = np.array([BAND_PIVOT_UM[b] for b in bands])
    n, G = len(catalog), WAVE_GRID_UM.size
    mult = np.full((n, G), np.nan, np.float32)
    err = np.full(n, np.nan)
    good = ok.sum(axis=1) >= int(min_bands)
    for i in np.where(good)[0]:
        k = ok[i]
        o = np.argsort(piv[k])
        x, lf = piv[k][o], np.log(f[i, k][o])
        s = np.exp(np.interp(WAVE_GRID_UM, x, lf))
        nb = str(norm_band[i]) or "F146"
        m = band_mean(s, nb if nb in BAND_EDGES_UM else "F146")
        if not (np.isfinite(m) and m > 0):
            good[i] = False
            continue
        mult[i] = s / m
        err[i] = min(float(np.sqrt(np.mean((e[i, k] / f[i, k]) ** 2) + floor ** 2)), max_err)
    return mult, err, good


def _eazy_param_default():
    """eazy-py's ``blue_sfhz_13.param`` if eazy-py with its data is importable (the ``post`` environment)."""

    try:
        from ..post.photz import eazy_data

        p = eazy_data() / "templates" / "sfhz" / "blue_sfhz_13.param"
        return p if p.exists() else None
    except Exception:  # noqa: BLE001 - optional
        return None


def load_templates(param=None, rest_grid=None, median_frac: float = 0.015):
    """Line-free continua of an eazy template set: ``(rest_um (L,), fnu (T, Z, L), z_cols (Z,))``, or None.

    ``param``: an eazy ``.param`` file (paths relative to the eazy-photoz root, two levels above it) or a directory of
    template FITS files (``wave`` [A], ``flux`` [f_lambda; one column per template redshift]).  Each template is resampled
    to a log-wavelength grid and median filtered over +-``median_frac`` (removes the template emission lines: the model
    must not predict line flux), then converted to f_nu.  ``z_cols``: the redshift of each template column (meta Z0..)."""

    from astropy.io import fits

    param = Path(param) if param else _eazy_param_default()
    if param is None or not Path(param).exists():
        return None
    param = Path(param)
    if param.is_dir():
        files = sorted(param.glob("*.fits"))
    else:
        root = param.parent.parent.parent
        files = []
        for line in param.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and not line.lstrip().startswith("#"):
                p = Path(parts[1])
                files.append(p if p.is_absolute() else root / p)
    rest = np.exp(np.arange(np.log(0.05), np.log(5.0), 0.001)) if rest_grid is None else np.asarray(rest_grid, float)
    half = max(1, int(round(median_frac / 0.001)))
    from scipy.ndimage import median_filter

    out, zc = [], None
    for f in files:
        with fits.open(f) as h:
            d = h[1].data
            wave = np.asarray(d["wave"], float) / 1e4
            flux = np.asarray(d["flux"], float)
            hdr = h[1].header
        flux = flux.reshape(len(wave), -1)
        nz = flux.shape[1]
        z = np.array([float(hdr.get(f"Z{k}", np.nan)) for k in range(nz)]) if nz > 1 else np.zeros(1)
        if zc is None:
            zc = np.nan_to_num(z, nan=0.0)
        if flux.shape[1] != zc.size:          # a single-redshift template in a redshift-dependent set: repeat it
            flux = np.repeat(flux[:, :1], zc.size, axis=1)
        cols = []
        for k in range(zc.size):
            fl = np.interp(rest, wave, flux[:, k], left=0.0, right=0.0)
            fl = median_filter(fl, size=2 * half + 1, mode="nearest")
            cols.append(fl * rest ** 2)                                 # f_lambda -> f_nu (arbitrary units)
        out.append(cols)
    if not out:
        return None
    return rest, np.asarray(out, float), zc


def template_seds(catalog, z, bands, norm_band, templates, min_snr: float = 3.0, min_bands: int = 3,
                  floor: float = 0.05, max_err: float = 0.5, sys_err: float = 0.05):
    """Best single template at each source's redshift ``z``, fitted to its multi-band totals (one non-negative
    amplitude; errors + ``sys_err`` of the flux in quadrature, as the photo-z).  Returns ``(mult, err, ok)`` as
    :func:`photometric_seds`; ``err`` = noise-debiased fractional rms residual over the bands (+ ``floor``)."""

    rest, T, zc = templates
    bands = [b for b in bands if b in BAND_EDGES_UM and b != "F146"]
    f, e, ok = _band_photometry(catalog, bands, min_snr)
    n, G = len(catalog), WAVE_GRID_UM.size
    mult = np.full((n, G), np.nan, np.float32)
    err = np.full(n, np.nan)
    z = np.asarray(z, float)
    good = (ok.sum(axis=1) >= int(min_bands)) & np.isfinite(z) & (z >= 0) & (z < 8)
    fine = np.arange(0.40, 2.40, 0.005)
    zkey = np.round(np.where(good, z, 0.0), 2)
    for zz in np.unique(zkey[good]):
        rows = np.where(good & (zkey == zz))[0]
        kz = int(np.argmin(np.abs(zc - zz)))
        tf = np.array([np.interp(fine / (1 + zz), rest, T[t, kz], left=0.0, right=0.0) for t in range(T.shape[0])])
        tg = np.array([np.interp(WAVE_GRID_UM / (1 + zz), rest, T[t, kz], left=0.0, right=0.0) for t in range(T.shape[0])])
        tb = np.column_stack([band_mean(tf, b, fine) for b in bands])            # (T, B)
        for i in rows:
            k = ok[i]
            fb, eb = f[i, k], e[i, k]
            w = 1.0 / (eb ** 2 + (sys_err * fb) ** 2)
            M = tb[:, k]
            den = (M * M) @ w
            amp = np.where(den > 0, (M * fb) @ w / np.where(den > 0, den, 1.0), 0.0).clip(0.0)
            chi2 = ((fb[None, :] - amp[:, None] * M) ** 2) @ w
            chi2[(amp <= 0) | ~np.isfinite(chi2)] = np.inf
            t = int(np.argmin(chi2))
            if not np.isfinite(chi2[t]):
                good[i] = False
                continue
            s = amp[t] * tg[t]
            nb = str(norm_band[i]) or "F146"
            m = band_mean(s, nb if nb in BAND_EDGES_UM else "F146")
            if not (np.isfinite(m) and m > 0):
                good[i] = False
                continue
            mult[i] = s / m
            mod = amp[t] * M[t]
            r2 = np.sum(w * (fb - mod) ** 2) / np.sum(w) / np.mean(mod ** 2)
            noise2 = np.mean((eb / np.where(mod > 0, mod, np.inf)) ** 2)
            err[i] = min(float(np.sqrt(max(r2 - noise2, 0.0) + floor ** 2)), max_err)
    return mult, err, good


def photz_column(catalog, pz_cfg: dict) -> np.ndarray:
    """Each catalogue source's photo-z: ``z_column`` of the catalogue, or of ``file`` matched on the catalogue's
    ``id_column`` (e.g. the deep catalogue's ``id_v1201`` against the v1.2.0.1 photo-z table)."""

    n = len(catalog)
    pz_cfg = dict(pz_cfg or {})
    zc = str(pz_cfg.get("z_column", "z_phot"))
    if not pz_cfg.get("file"):
        return _col(catalog, zc, n)
    from astropy.table import Table

    t = Table.read(pz_cfg["file"])
    tid = np.asarray(t[str(pz_cfg.get("file_id_column", "ID"))], np.int64)
    tz = np.asarray(t[zc], float)
    if "photz_ok" in t.colnames and pz_cfg.get("require_ok", True):
        tz = np.where(np.asarray(t["photz_ok"], bool), tz, np.nan)
    cid = np.asarray(catalog[str(pz_cfg.get("id_column", "ID"))], np.int64) if str(pz_cfg.get("id_column", "ID")) in catalog.colnames \
        else np.full(n, -1, np.int64)
    o = np.argsort(tid)
    j = np.clip(np.searchsorted(tid[o], cid), 0, max(len(tid) - 1, 0))
    hit = (len(tid) > 0) & (tid[o][j] == cid) & (cid >= 0)
    return np.where(hit, tz[o][j], np.nan)


# ---------------------------------------------------------------------------
# extended light: PSF wings and galaxy profiles beyond the segment
# ---------------------------------------------------------------------------

class RadialPSF:
    """Circular PSF radial profile ``P(r)`` (per arcsec^2, unit total) with a power-law tail."""

    def __init__(self, r_arcsec=PSF_R_ARCSEC, log10p=PSF_LOG10, beta: float = PSF_TAIL_BETA):
        self.r = np.asarray(r_arcsec, float)
        self.lp = np.asarray(log10p, float)
        self.beta = float(beta)
        rr = np.linspace(0, 60.0, 60001)
        self._ee_r = rr
        ee = np.cumsum(self(rr) * 2 * np.pi * rr) * (rr[1] - rr[0])
        total = ee[-1] + self._tail_beyond(rr[-1])
        self.lp = self.lp - np.log10(total)          # the interpolated profile itself integrates to 1
        self._ee = ee / total

    @classmethod
    def from_file(cls, path):
        """An ECSV with ``r_px`` and ``profile`` (per px^2) and meta ``pixscale_arcsec``, ``tail_beta``
        (scratch/nr_contam/psf_profile.py output)."""

        from astropy.table import Table

        t = Table.read(path, format="ascii.ecsv")
        ps = float(t.meta.get("pixscale_arcsec", 0.1075))
        p = np.asarray(t["profile"], float)
        ok = np.isfinite(p) & (p > 0)
        return cls(np.asarray(t["r_px"], float)[ok] * ps, np.log10(p[ok] / ps ** 2), float(t.meta.get("tail_beta", PSF_TAIL_BETA)))

    def __call__(self, r_arcsec):
        r = np.asarray(r_arcsec, float)
        lr = np.log10(np.clip(r, self.r[0], None))
        v = np.interp(lr, np.log10(self.r), self.lp)
        tail = self.lp[-1] + self.beta * (lr - np.log10(self.r[-1]))
        return 10 ** np.where(r > self.r[-1], tail, v)

    def _tail_beyond(self, r):
        if self.beta >= -2:
            return 0.0
        a = 10 ** self.lp[-1] * self.r[-1] ** -self.beta
        return float(2 * np.pi * a * r ** (self.beta + 2) / -(self.beta + 2))

    def ee(self, r_arcsec):
        return np.interp(r_arcsec, self._ee_r, self._ee)

    def r50(self) -> float:
        return float(np.interp(0.5, self._ee, self._ee_r))

    def image(self, half: int, pixscale: float, dx: float = 0.0, dy: float = 0.0, oversample: int = 1) -> np.ndarray:
        """(2 half + 1)^2 image of a unit-flux star centred at (half + dx, half + dy), sampled at pixel centres."""

        return _sample(lambda x, y: self(np.hypot(x, y) * pixscale) * pixscale ** 2, half, dx, dy, oversample)


def _sample(f, half: int, dx: float, dy: float, oversample: int) -> np.ndarray:
    o = max(int(oversample), 1)
    ax = np.arange(-half, half + 1, dtype=float)
    if o > 1:
        sub = (np.arange(o) + 0.5) / o - 0.5
        ax = (ax[:, None] + sub[None, :]).ravel()
    X, Y = np.meshgrid(ax - dx, ax - dy)
    img = f(X, Y)
    if o > 1:
        n = 2 * half + 1
        img = img.reshape(n, o, n, o).mean(axis=(1, 3))
    return img


def sersic_bn(n: float) -> float:
    return 2.0 * n - 1.0 / 3.0 + 4.0 / (405.0 * n) + 46.0 / (25515.0 * n * n)


def sersic_image(re_px: float, n: float, q: float, theta: float, half: int, dx: float = 0.0, dy: float = 0.0,
                 oversample: int = 3) -> np.ndarray:
    """Elliptical Sersic image (semi-major half-light radius ``re_px``, axis ratio ``q``, major axis at ``theta`` rad
    from +x), unit sum over the box."""

    bn = sersic_bn(n)
    c, s = np.cos(theta), np.sin(theta)

    def f(x, y):
        xp, yp = x * c + y * s, -x * s + y * c
        r = np.hypot(xp, yp / max(q, 0.05))
        return np.exp(-bn * ((r / max(re_px, 1e-3)) ** (1.0 / n) - 1.0))

    img = _sample(f, half, dx, dy, oversample if half <= 60 else 1)
    return img / img.sum()


def _sersic_profile_1d(r_px, re_px, n):
    """Circular Sersic surface density per px^2, unit total."""

    from scipy.special import gamma

    bn = sersic_bn(n)
    ie = bn ** (2 * n) / (2 * np.pi * n * np.exp(bn) * gamma(2 * n) * re_px ** 2)
    return ie * np.exp(-bn * ((np.asarray(r_px, float) / re_px) ** (1.0 / n) - 1.0))


def outer_radius(flux_ujy: float, psf: RadialPSF, pixscale: float, re_px: float, n: float, floor_ujy: float,
                 r_max_px: float) -> float:
    """Radius (px) beyond which the source's light per detector column, ``F x 2 r I(r)``, is below ``floor_ujy``
    (``I`` = the larger of the PSF and the Sersic profile; capped at ``r_max_px``)."""

    r = np.arange(1.0, r_max_px + 1.0)
    prof = psf(r * pixscale) * pixscale ** 2
    if re_px > 0:
        prof = np.maximum(prof, _sersic_profile_1d(r, re_px, n))
    above = np.where(flux_ujy * 2 * r * prof >= floor_ujy)[0]
    return float(r[above[-1]] + 1.0) if above.size else 1.0


def _thumb_geometry(thumb):
    img = np.clip(np.nan_to_num(np.asarray(thumb["img"], float)), 0.0, None)
    jd = np.array(thumb["jac"], float).reshape(2, 2)
    pixscale = float(np.sqrt(abs(np.linalg.det(jd))))
    cx, cy = float(thumb["xc"]) - float(thumb["bx"]), float(thumb["yc"]) - float(thumb["by"])
    return img, pixscale, cx, cy


def fit_extended(thumb: dict, row: dict, mag: float, psf: RadialPSF, cfg: dict) -> np.ndarray | None:
    """Extended-light parameters of one source: ``[n, re_px, q, theta, half, model_only]`` (``n`` 0 = point source,
    PSF only), or None.  ``n`` is the ``sersic_n`` whose PSF-convolved model, scaled to the segment's flux, best
    matches the segment's pixels beyond the half-light radius."""

    from scipy import ndimage

    img, ps, cx, cy = _thumb_geometry(thumb)
    if img.sum() <= 0 or not np.isfinite(mag):
        return None
    a, b = float(row.get("a", 1.0) or 1.0), float(row.get("b", 1.0) or 1.0)
    theta = float(np.nan_to_num(row.get("theta", 0.0)))
    q = float(np.clip(b / a if a > 0 else 1.0, 0.2, 1.0))
    r50 = float(np.nan_to_num(row.get("flux_radius", np.nan), nan=0.0))
    r50_psf = psf.r50() / ps
    re_c = float(np.sqrt(max(r50 ** 2 - r50_psf ** 2, 0.0)))
    point = re_c < float(cfg.get("point_re_px", 0.3))
    re_major = re_c / np.sqrt(q)
    model_only = bool(row.get("saturated", False)) or (int(np.nan_to_num(row.get("deep_flag", 0))) & 8) != 0
    seg = ndimage.binary_fill_holes(img > 0)
    yy, xx = np.nonzero(seg)
    seg_r = float(np.max(np.hypot(xx - cx, yy - cy))) if xx.size else 0.0
    flux = 10 ** (-0.4 * (mag - 23.9))
    ns = [0.0] if point else [float(v) for v in cfg.get("sersic_n", [1.0, 4.0])]
    r_max = float(cfg.get("r_max_arcsec", 12.0)) / ps
    half = max(outer_radius(flux, psf, ps, 0.0 if point else re_major, max(ns), float(cfg.get("wing_floor_ujy", 0.005)), r_max),
               seg_r + 2.0)
    half = int(np.ceil(min(half, max(r_max, seg_r + 2.0))))
    best, n_best = np.inf, ns[0]
    if len(ns) > 1 and not model_only:
        S, sg, _ = _paste(img, seg, cx, cy, half)
        ell = _ell_radius(half, cx - np.rint(cx), cy - np.rint(cy), q, theta)
        outer = sg & (ell > max(r50, 1.0))
        if outer.sum() >= 5:
            for n in ns:
                M = _model(psf, ps, re_major, n, q, theta, half, cx - np.rint(cx), cy - np.rint(cy))
                A = S[sg].sum() / max(M[sg].sum(), 1e-30)
                res = float(np.sum((S[outer] - A * M[outer]) ** 2))
                if res < best:
                    best, n_best = res, n
    return np.array([n_best, re_major, q, theta, half, float(model_only)], np.float32)


def _ell_radius(half, dx, dy, q, theta):
    ax = np.arange(-half, half + 1, dtype=float)
    X, Y = np.meshgrid(ax - dx, ax - dy)
    c, s = np.cos(theta), np.sin(theta)
    return np.hypot(X * c + Y * s, (-X * s + Y * c) / max(q, 0.05))


def _model(psf, pixscale, re_px, n, q, theta, half, dx, dy):
    """PSF-convolved Sersic (or the PSF for ``n`` = 0) on a (2 half + 1)^2 box centred at (half + dx, half + dy)."""

    if n <= 0 or re_px <= 0:
        return psf.image(half, pixscale, dx, dy, oversample=3)
    from scipy.signal import fftconvolve

    G = sersic_image(re_px, n, q, theta, half, dx, dy)
    Pc = psf.image(half, pixscale, oversample=3)
    return np.clip(fftconvolve(G, Pc, mode="same"), 0.0, None)


def _paste(img, seg, cx, cy, half):
    """The thumbnail and its segment mask on the (2 half + 1)^2 box centred at the source's nearest pixel, with the
    box's offset (oy, ox) inside the thumbnail array (pixels of the thumbnail outside the box are dropped)."""

    n = 2 * half + 1
    icx, icy = int(np.rint(cx)), int(np.rint(cy))
    ox, oy = icx - half, icy - half
    S = np.zeros((n, n))
    sg = np.zeros((n, n), bool)
    ys, xs = max(oy, 0), max(ox, 0)
    ye, xe = min(oy + n, img.shape[0]), min(ox + n, img.shape[1])
    if ye > ys and xe > xs:
        S[ys - oy:ye - oy, xs - ox:xe - ox] = img[ys:ye, xs:xe]
        sg[ys - oy:ye - oy, xs - ox:xe - ox] = seg[ys:ye, xs:xe]
    return S, sg, (oy, ox)


def extended_thumbnail(thumb: dict, params, psf: RadialPSF) -> dict:
    """``thumb`` (segmentation-masked cut-out) with the model light outside its segment added on a larger box (or
    the model alone for ``model_only``), in the same format (:func:`contamination.morphology_kernel`)."""

    from scipy import ndimage

    n, re_px, q, theta, half, model_only = (float(v) for v in params)
    half = int(half)
    img, ps, cx, cy = _thumb_geometry(thumb)
    seg = ndimage.binary_fill_holes(img > 0)
    S, sg, (oy, ox) = _paste(img, seg, cx, cy, half)
    M = _model(psf, ps, re_px, n, q, theta, half, cx - np.rint(cx), cy - np.rint(cy))
    if model_only or S[sg].sum() <= 0:
        out = M
    else:
        out = S + (S[sg].sum() / max(M[sg].sum(), 1e-30)) * M * ~sg
    return {"img": out.astype(np.float32), "bx": float(thumb["bx"]) + ox, "by": float(thumb["by"]) + oy,
            "xc": float(thumb["xc"]), "yc": float(thumb["yc"]), "jac": thumb["jac"]}


def outer_fraction(thumb: dict, ext_thumb: dict) -> float:
    """Fraction of the extended thumbnail's light outside the original segment."""

    a = float(np.clip(np.nan_to_num(np.asarray(thumb["img"], float)), 0, None).sum())
    b = float(np.asarray(ext_thumb["img"], float).sum())
    return float(np.clip(1.0 - a / b, 0.0, 1.0)) if b > 0 else 0.0


# ---------------------------------------------------------------------------
# the per-run table
# ---------------------------------------------------------------------------

class ContamSources:
    """Per-source model inputs of one run (memory-mapped).  ``index(ids)`` -> row numbers (-1 = absent)."""

    ARRAYS = ("ids", "mag", "rel_err", "kind", "sed_err", "sed_row", "mult", "ext", "f_out")

    def __init__(self, **arrays):
        self.meta = dict(arrays.pop("meta", {}) or {})
        for k in self.ARRAYS:
            setattr(self, k, arrays.get(k))
        self._psf = None

    @property
    def psf(self) -> RadialPSF:
        if self._psf is None:
            p = self.meta.get("psf")
            self._psf = RadialPSF(*p) if p else RadialPSF()
        return self._psf

    def save(self, path) -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for k in self.ARRAYS:
            np.save(path / f"{k}.npy", np.asarray(getattr(self, k)))
        (path / "meta.json").write_text(json.dumps(self.meta, indent=1, default=float))
        return path

    @classmethod
    def load(cls, path, mmap: bool = True):
        path = Path(path)
        if not (path / "meta.json").exists():
            return None
        arrays = {}
        for k in cls.ARRAYS:
            try:
                arrays[k] = np.load(path / f"{k}.npy", mmap_mode="r" if mmap else None)
            except ValueError:                 # empty arrays cannot be memory-mapped
                arrays[k] = np.load(path / f"{k}.npy")
        return cls(meta=json.loads((path / "meta.json").read_text()), **arrays)

    def index(self, ids) -> np.ndarray:
        ids = np.atleast_1d(np.asarray(ids, np.int64))
        if self.ids.size == 0:
            return np.full(ids.shape, -1, np.int64)
        j = np.clip(np.searchsorted(self.ids, ids), 0, self.ids.size - 1)
        return np.where(self.ids[j] == ids, j, -1)

    def spectrum(self, j: int):
        """Source row ``j``'s multiplier on :data:`WAVE_GRID_UM`, or None (flat)."""

        r = int(self.sed_row[j]) if j >= 0 else -1
        return None if r < 0 else np.asarray(self.mult[r], float)

    def ext_params(self, j: int):
        e = np.asarray(self.ext[j], float) if j >= 0 else None
        return None if e is None or not np.isfinite(e[0]) else e

    def extended_thumb(self, j: int, thumb):
        """The source's extended thumbnail, or ``thumb`` itself."""

        e = self.ext_params(j)
        return thumb if (e is None or thumb is None) else extended_thumbnail(thumb, e, self.psf)


_SOURCES: dict = {}


def load_sources(path):
    """:class:`ContamSources` from ``path`` (cached per process: the last directory read), or None."""

    if not path or not (Path(path) / "meta.json").exists():
        return None
    p = Path(path)
    key = (str(p.resolve()), (p / "meta.json").stat().st_mtime_ns)
    if key not in _SOURCES:
        _SOURCES.clear()
        _SOURCES[key] = ContamSources.load(p)
    return _SOURCES[key]


def sources_path(prepared) -> Path:
    """Where the contamination step keeps the run's :class:`ContamSources`: ``<prepared dir>/contam_sources``."""

    return Path(prepared).with_name("contam_sources")


def catalog_pixscale(catalog, thumbnails=None) -> float:
    """The catalogue grid's pixel scale (arcsec): meta ``pixscale_arcsec``, else the thumbnails' Jacobians, else 0.11."""

    ps = (catalog.meta or {}).get("pixscale_arcsec") if hasattr(catalog, "meta") else None
    if ps:
        return float(ps)
    if thumbnails:
        dets = [abs(np.linalg.det(np.asarray(t["jac"], float).reshape(2, 2))) for t in list(thumbnails.values())[:200]]
        if dets:
            return float(np.sqrt(np.median(dets)))
    return 0.11


def _ext_chunk(task):
    psf = RadialPSF(*task["psf"])
    out = []
    for th, row, mag in zip(task["thumbs"], task["rows"], task["mags"]):
        e = fit_extended(th, row, mag, psf, task["cfg"])
        f = outer_fraction(th, extended_thumbnail(th, e, psf)) if e is not None else np.nan
        out.append((e, f))
    return out


def build_sources(catalog, cfg: dict | None, zeropoint_ab: float, thumbnails=None, mag_limit: float = 27.0,
                  sed_uncertainty: float = 0.2, n_workers: int = 1) -> ContamSources:
    """Normalisation, spectrum and extended-light parameters of every catalogue source (see the module docstring).

    ``thumbnails``: ``{ID: thumb}`` (:func:`contamination.load_thumbnails`); the extended model needs them.
    ``rel_err`` is the normalisation flux error; the spectrum error ``sed_err`` is ``sed_uncertainty`` for flat
    spectra.  ``meta`` records the configuration, the counts per spectrum kind and the PSF profile used."""

    cfg = merged_config(cfg)
    n = len(catalog)
    ids = np.asarray(catalog["ID"], np.int64) if "ID" in catalog.colnames else np.arange(n, dtype=np.int64) + 1
    o = np.argsort(ids, kind="stable")
    cat = catalog[o]
    ids = ids[o]
    mag, rel, nband = normalisation(cat, zeropoint_ab, cfg)
    scfg = dict(cfg["sed"])
    mode = str(scfg.get("mode", "flat")).lower()
    bands = [str(b).upper() for b in scfg.get("bands", COLOUR_BANDS)]
    kind = np.zeros(n, np.int8)
    sed_err = np.full(n, float(sed_uncertainty))
    mult = np.full((n, WAVE_GRID_UM.size), np.nan, np.float32)
    live = np.isfinite(mag) & (mag < mag_limit)
    notes = {}
    if mode in ("template", "photometry") and n:
        if mode == "template":
            tpl = load_templates(scfg.get("templates"))
            notes["templates"] = str(scfg.get("templates") or _eazy_param_default() or "none")
            if tpl is not None:
                z = photz_column(cat, scfg.get("photz", {}))
                m_t, e_t, ok_t = template_seds(cat[live], z[live], bands, nband[live], tpl, float(scfg["min_snr"]),
                                               int(scfg["template_min_bands"]), float(scfg["template_floor"]), float(scfg["max_err"]))
                li = np.where(live)[0]
                mult[li[ok_t]], sed_err[li[ok_t]], kind[li[ok_t]] = m_t[ok_t], e_t[ok_t], SED_KIND["template"]
        todo = live & (kind == 0)
        m_p, e_p, ok_p = photometric_seds(cat[todo], bands, nband[todo], float(scfg["min_snr"]), int(scfg["min_bands"]),
                                          float(scfg["interp_floor"]), float(scfg["max_err"]))
        li = np.where(todo)[0]
        mult[li[ok_p]], sed_err[li[ok_p]], kind[li[ok_p]] = m_p[ok_p], e_p[ok_p], SED_KIND["photometry"]
    has = kind >= SED_KIND["photometry"]
    sed_row = np.full(n, -1, np.int32)
    sed_row[has] = np.arange(int(has.sum()), dtype=np.int32)
    ecfg = dict(cfg["extended"])
    psf = RadialPSF.from_file(ecfg["psf_profile"]) if ecfg.get("psf_profile") else RadialPSF()
    ext = np.full((n, 6), np.nan, np.float32)
    f_out = np.full(n, np.nan, np.float32)
    if ecfg.get("enabled", False) and thumbnails:
        cand = np.where(live & (mag < float(ecfg["mag_limit"])))[0]
        cand = [i for i in cand if int(ids[i]) in thumbnails]
        names = [c for c in ("a", "b", "theta", "flux_radius", "saturated", "deep_flag") if c in cat.colnames]
        rows = [{c: (cat[c][i].item() if hasattr(cat[c][i], "item") else cat[c][i]) for c in names} for i in cand]
        p = (psf.r.tolist(), psf.lp.tolist(), psf.beta)
        chunk = 500
        tasks = [{"thumbs": [thumbnails[int(ids[i])] for i in cand[k:k + chunk]], "rows": rows[k:k + chunk],
                  "mags": [float(mag[i]) for i in cand[k:k + chunk]], "psf": p, "cfg": ecfg} for k in range(0, len(cand), chunk)]
        if n_workers > 1 and len(tasks) > 1:
            from ..parallel import map_workers

            results = map_workers(_ext_chunk, tasks, n_workers)
        else:
            results = [_ext_chunk(t) for t in tasks]
        k = 0
        for res in results:
            for e, f in res:
                i = cand[k]
                k += 1
                if e is not None:
                    ext[i], f_out[i] = e, f
    meta = {"config": cfg, "zeropoint_ab": float(zeropoint_ab), "mag_limit": float(mag_limit),
            "sed_uncertainty": float(sed_uncertainty), "wave_grid_um": [float(WAVE_GRID_UM[0]), float(WAVE_GRID_UM[-1]), 0.025],
            "pixscale_arcsec": catalog_pixscale(catalog, thumbnails), "theta_sky": "theta_sky" in cat.colnames,
            "psf": [psf.r.tolist(), psf.lp.tolist(), psf.beta],
            "n_sources": int(n), "n_live": int(live.sum()), "n_total_norm": int(np.sum(nband != "")),
            "n_kind": {k: int(np.sum(live & (kind == v))) for k, v in SED_KIND.items()},
            "n_extended": int(np.isfinite(ext[:, 0]).sum()), **notes}
    return ContamSources(ids=ids, mag=mag.astype(np.float32), rel_err=rel.astype(np.float32), kind=kind,
                         sed_err=sed_err.astype(np.float32), sed_row=sed_row, mult=mult[has].astype(np.float32), ext=ext,
                         f_out=f_out, meta=meta)


def source_eps2(sources: ContamSources, j: int, ext_unc: float | None = None) -> float:
    """Squared fractional model error of source row ``j``: normalisation flux + spectrum + the extended light
    (``extended.uncertainty`` x the fraction of the light outside the segment)."""

    if ext_unc is None:
        ext_unc = float(sources.meta.get("config", {}).get("extended", {}).get("uncertainty", 0.5))
    fo = float(np.nan_to_num(sources.f_out[j])) if sources.ext_params(j) is not None else 0.0
    return float(sources.rel_err[j]) ** 2 + float(sources.sed_err[j]) ** 2 + (ext_unc * fo) ** 2

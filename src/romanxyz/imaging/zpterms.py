"""Per-program/epoch and per-SCA photometric zero-point terms (next round, NEXT_ROUND_TODO items 12 and 14).

The prepared direct exposures carry the AB zero point of their own L2 photometry keywords (``RG_ZP``, per SCA); the
band mosaics combine e-/s with one median zero point per band, and programs / epochs differ by up to ~0.14 mag
(F146 Oct 14/18 vs Oct 30, item 12).  Here the terms are *measured on the overlaps*: the same bright, compact,
unsaturated sources are measured in a fixed aperture in every exposure that covers them, and

    m(source, exposure) = m(source) + dz_epoch(band, epoch) + dz_sca(band, sca) + noise

is solved by alternating weighted means of the three sets of unknowns (Gauss-Seidel least squares) with iterative
outlier clipping (a median-based alternation is degenerate for sources measured in only two exposures).  Per band the SCA terms
average to zero and the reference epoch (``reference``: the epoch with the most measurements unless named) is 0.
``dz`` > 0 means the exposure reads FAINT; the corrected AB zero point of an exposure is ``RG_ZP - dz_epoch - dz_sca``
(:func:`exposure_zeropoint`), which :func:`romanxyz.imaging.mosaic.build_mosaics` uses to put every exposure on the
band's reference zero point before combining (``imaging.mosaic.zp_normalise`` / ``zp_terms``).

Terms table (ECSV): ``band``, ``kind`` (``epoch`` | ``sca`` | ``mosaic``), ``key`` (epoch key, ``SCA01`` .., or a
mosaic name such as ``F158_extra``), ``dz`` [mag], ``dz_err``, ``n`` (measurements), ``n_src``.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from astropy.table import Table

#: Roman exposure file names: r<program 5><plan 2><pass 3><segment 3><observation 3><visit 3>_<exposure>_wfi<SCA>_<filter>
_NAME = re.compile(r"r(\d{5})(\d{2})(\d{3})(\d{3})(\d{3})(\d{3})_(\d+)_wfi(\d{2})_(f\d{3})", re.I)


def exposure_keys(name: str, epoch: str = "pass") -> dict:
    """``{program, epoch, visit, sca, band}`` from a Roman exposure file name (any suffix).

    ``epoch``: ``program`` (one term per program), ``pass`` (program + plan + pass: the separate visits / dates of one
    program, e.g. the three F146 epochs of 1033), or ``observation`` (down to the observation)."""

    m = _NAME.search(Path(str(name)).name)
    if m is None:
        return {"program": "", "epoch": "", "visit": "", "sca": -1, "band": ""}
    prog, plan, pss, seg, obs, vis, _exp, sca, band = m.groups()
    ep = {"program": prog, "pass": f"{prog}_{plan}_{pss}", "observation": f"{prog}_{plan}_{pss}_{seg}_{obs}"}[epoch]
    return {"program": prog, "epoch": ep, "visit": f"{prog}_{plan}_{pss}_{seg}_{obs}_{vis}", "sca": int(sca), "band": band.upper()}


def _wmedian(v, w):
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, 0.5 * c[-1])])


def solve_zp_terms(meas: Table, reference: dict | None = None, n_iter: int = 200, clip: float = 4.0,
                   min_n: int = 5, fit_sca: bool = True) -> Table:
    """Terms from ``meas`` (columns ``source``, ``band``, ``epoch``, ``sca``, ``mag``, ``mag_err``): see the module
    docstring.  ``reference``: ``{band: epoch}`` anchors (default: the band's best-sampled epoch).  Sources measured
    in fewer than 2 exposures carry no information and are dropped; terms with fewer than ``min_n`` measurements are
    reported with NaN ``dz``.  ``fit_sca`` False: epoch terms only (where the epochs' SCA sets barely overlap, the two
    sets are degenerate)."""

    rows = []
    reference = dict(reference or {})
    for band in sorted(set(str(b) for b in meas["band"])):
        t = meas[np.asarray(meas["band"]).astype(str) == band]
        src = np.asarray(t["source"]).astype(str)
        _, sidx, cnt = np.unique(src, return_inverse=True, return_counts=True)
        keep = cnt[sidx] >= 2
        t, sidx = t[keep], sidx[keep]
        if not len(t):
            continue
        _, sidx = np.unique(sidx, return_inverse=True)
        ep = np.asarray(t["epoch"]).astype(str)
        sca = np.asarray(t["sca"], int)
        m = np.asarray(t["mag"], float)
        w = 1.0 / np.maximum(np.asarray(t["mag_err"], float), 0.005) ** 2
        eps, eidx = np.unique(ep, return_inverse=True)
        scas, cidx = np.unique(sca, return_inverse=True)
        ref = reference.get(band)
        ref_k = int(np.flatnonzero(eps == ref)[0]) if ref in eps else int(np.argmax(np.bincount(eidx)))
        de, dc = np.zeros(len(eps)), np.zeros(len(scas))
        ok = np.ones(len(t), bool)
        ns = int(sidx.max()) + 1
        for _ in range(n_iter):
            r = m - de[eidx] - dc[cidx]
            wk = np.where(ok, w, 0.0)
            sw = np.bincount(sidx, wk, ns)
            ms = np.where(sw > 0, np.bincount(sidx, wk * r, ns) / np.where(sw > 0, sw, 1), np.nan)
            res = np.nan_to_num(m - ms[sidx])
            for _inner in range(5):
                se = np.bincount(eidx, wk, len(eps))
                de = np.where(se > 0, np.bincount(eidx, wk * (res - dc[cidx]), len(eps)) / np.where(se > 0, se, 1), 0.0)
                de -= de[ref_k]
                if fit_sca:
                    sc = np.bincount(cidx, wk, len(scas))
                    dc = np.where(sc > 0, np.bincount(cidx, wk * (res - de[eidx]), len(scas)) / np.where(sc > 0, sc, 1), 0.0)
                    dc -= np.average(dc, weights=np.bincount(cidx, minlength=len(scas)))
            full = m - ms[sidx] - de[eidx] - dc[cidx]
            sig = 1.4826 * np.nanmedian(np.abs(full[ok] - np.nanmedian(full[ok])))
            ok = np.isfinite(full) & (np.abs(full) <= clip * np.sqrt(sig ** 2 + 1.0 / w))
        full = m - ms[sidx] - de[eidx] - dc[cidx]
        for kind, keys, idx, val in (("epoch", eps, eidx, de), ("sca", [f"SCA{int(s):02d}" for s in scas], cidx, dc)):
            for k, key in enumerate(keys):
                j = ok & (idx == k)
                n = int(j.sum())
                nsj = len(np.unique(sidx[j]))
                err = (1.4826 * np.median(np.abs(full[j] - np.median(full[j]))) / np.sqrt(max(nsj, 1))) if n > 1 else np.nan
                rows.append((band, kind, str(key), float(val[k]) if n >= min_n else np.nan, float(err), n,
                             int(len(np.unique(sidx[j])))))
        rows.append((band, "reference", str(eps[ref_k]), 0.0, 0.0, int((eidx == ref_k).sum()), 0))
    return Table(rows=rows, names=["band", "kind", "key", "dz", "dz_err", "n", "n_src"],
                 dtype=[str, str, str, float, float, int, int])


def term_lookup(terms: Table | str | None):
    """``{(band, kind, key): dz}`` of a terms table (path or Table); NaN terms are left out."""

    if terms is None or (isinstance(terms, str) and not terms):
        return {}
    t = terms if isinstance(terms, Table) else Table.read(terms, format="ascii.ecsv")
    return {(str(r["band"]).upper(), str(r["kind"]), str(r["key"])): float(r["dz"]) for r in t
            if np.isfinite(r["dz"]) and str(r["kind"]) != "reference"}


def exposure_zeropoint(path_or_name, rg_zp: float, band: str, terms: dict, epoch: str = "pass") -> tuple[float, float]:
    """``(zp, dz)``: the exposure's corrected AB zero point ``RG_ZP - dz_epoch - dz_sca`` and the total term."""

    k = exposure_keys(path_or_name, epoch)
    b = str(band or k["band"]).upper()
    dz = terms.get((b, "epoch", k["epoch"]), 0.0) + terms.get((b, "sca", f"SCA{k['sca']:02d}"), 0.0)
    return float(rg_zp) - dz, dz


def measure_exposures(frames: list, ra, dec, source_ids, r_ap: float = 6.0, sky=(10.0, 15.0), box: int = 18,
                      min_snr: float = 50.0, epoch: str = "pass", edge: float = 20.0, full_read: bool = False) -> Table:
    """Fixed-aperture magnitudes of the given sources in each prepared exposure (``frames``: prepared FITS paths) that
    covers them: ``source``, ``band``, ``epoch``, ``sca``, ``file``, ``mag`` (with the exposure's ``RG_ZP``),
    ``mag_err``.  Only stamps are read (FITS sections through the memory map), so the I/O is a few MB per exposure.
    ``r_ap`` 6 px (0.66"): large enough that the PSF differences between SCAs stay below ~0.01 mag.  ``full_read``: read
    each frame's SCI / ERR once, sequentially (cheaper on a disk than many scattered stamps when sources are dense).
    Column ``rg_zp``: the exposure's own zero point (re-solve with a common zero point to see the per-SCA spread)."""

    import warnings

    from astropy.io import fits
    from astropy.wcs import WCS
    from photutils.aperture import CircularAnnulus, CircularAperture, aperture_photometry

    from ..skyproj import project_to_frame

    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    ids = np.asarray(source_ids).astype(str)
    out = {k: [] for k in ("source", "band", "epoch", "sca", "file", "mag", "mag_err", "rg_zp")}
    for path in frames:
        with fits.open(path, memmap=True) as h:
            hdr = h["SCI"].header
            zp = h[0].header.get("RG_ZP")
            band = str(h[0].header.get("RG_ELEM", "") or "").upper()
            if zp is None:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w = WCS(hdr).celestial
            ny, nx = int(hdr["NAXIS2"]), int(hdr["NAXIS1"])
            x, y = project_to_frame(w, ra, dec, shape=(ny, nx), margin_pix=50.0)
            k = np.flatnonzero(np.isfinite(x) & np.isfinite(y) & (x > edge) & (x < nx - edge) & (y > edge) & (y < ny - edge))
            if not len(k):
                continue
            sci, err = (np.array(h["SCI"].data), np.array(h["ERR"].data)) if full_read else (h["SCI"].data, h["ERR"].data)
            keys = exposure_keys(path, epoch)
            for i in k:
                xi, yi = int(round(x[i])), int(round(y[i]))
                st = np.array(sci[yi - box:yi + box + 1, xi - box:xi + box + 1], float)
                se = np.array(err[yi - box:yi + box + 1, xi - box:xi + box + 1], float)
                if st.shape != (2 * box + 1, 2 * box + 1):
                    continue
                c = (x[i] - xi + box, y[i] - yi + box)
                core = CircularAperture(c, r=r_ap)
                if not np.isfinite(st[core.to_mask("center").to_image(st.shape) > 0]).all():
                    continue                                          # a masked pixel (saturation, artefact) in the aperture
                ann = CircularAnnulus(c, *sky).to_mask("center").to_image(st.shape) > 0
                bg = np.nanmedian(st[ann]) if np.isfinite(st[ann]).sum() > 20 else 0.0
                ph = aperture_photometry(st - bg, core, error=np.where(np.isfinite(se), se, 0.0))
                f, fe = float(ph["aperture_sum"][0]), float(ph["aperture_sum_err"][0])
                if not (f > 0 and fe > 0 and f / fe >= min_snr):
                    continue
                out["source"].append(ids[i])
                out["band"].append(band or keys["band"])
                out["epoch"].append(keys["epoch"])
                out["sca"].append(keys["sca"])
                out["file"].append(Path(path).name)
                out["mag"].append(-2.5 * np.log10(f) + float(zp))
                out["mag_err"].append(1.0857 * fe / f)
                out["rg_zp"].append(float(zp))
    return Table(out)

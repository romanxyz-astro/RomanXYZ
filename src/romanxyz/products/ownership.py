"""Who owns a line, with one roll.

With a single roll (or dithers too small to move a neighbour's line relative to the target), a source displaced
along the dispersion has its trace on top of the target's, and its emission line lands in the target's spectrum at
the wrong wavelength: the target then shows a "line" with no partner lines at the redshift it implies.  SAPPHIRES'
joint ownership fit separates owners through the exposures' different geometry; that needs a second roll.  Here,
for each line:

1. every catalogued source whose order-1 trace passes within ``radius_pix`` of the line's detector pixel (in every
   exposure covering it) is a candidate owner, with the wavelength the line would have in *its* spectrum
   (:func:`frame_trace_index`, :func:`candidate_owners`);
2. a candidate is plausible when the line is photometrically possible for it (line flux <= ``max_band_ratio`` of
   its direct-image band flux) and centred on its trace (``max_offset_pix``);
3. each plausible owner (the target included) is scored by the partner lines its own spectrum shows at the
   redshift the line implies for it, over the usual anchors (:func:`partner_score`);
4. label: ``self`` (no plausible competitor, or the target's partner evidence wins), ``neighbour`` (a competitor's
   partner lines confirm it: score >= ``min_score`` and ``margin`` x the target's), ``ambiguous`` (otherwise).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from ..grism.extract2d import frame_count, frame_hdu, frame_header, frame_indices
from ..grism.spec2d import open_2d
from ..grism.store import exists_1d
from ..post.lines import REST_LINES

#: anchor -> partners checked at the redshift the line implies (REST_LINES names)
PARTNERS = {"Ha": ("OIII5007", "Hb", "SII6716"), "OIII5007": ("Ha", "OIII4959", "Hb"), "OII3727": ("Hb", "OIII5007", "NeIII3869"),
            "Hb": ("OIII5007", "Ha")}


def frame_trace_index(task):
    """``(frame, table)``: every source's order-1 trace in one grism frame as quadratics in the detector row --
    x(row) and wavelength(row) -- over its row range (the traces are nearly straight; residuals << 1 px)."""

    source_list, trace_cfg = task
    from ..grism.trace import build_trace_model

    sl = Table.read(source_list, format="ascii.ecsv")
    sca = int(sl.meta["sca"])
    tm = build_trace_model({**trace_cfg, "wave_range_um": (0.95, 1.95)}).for_frame(source_list)
    rows = []
    for r in sl:
        dxs, dys, w = tm.trace(sca, float(r["x0"]), float(r["y0"]))
        if dxs.size < 5:
            continue
        y = float(r["y0"]) + dys
        rows.append((int(r["ID"]), y.min(), y.max(), *np.polyfit(y, float(r["x0"]) + dxs, 2), *np.polyfit(y, w * 1e4, 2)))
    frame = Path(source_list).name.replace("_sources.ecsv", "_prep.fits")
    return frame, np.array(rows, float).reshape(-1, 9)


def candidate_owners(spec2d_path, center_A: float, index: dict, radius_pix: float = 2.0) -> dict:
    """{source ID: (wavelength A of the line in its spectrum, cross offset px of the line from its trace, n exposures)}
    for the sources whose trace passes within ``radius_pix`` of the line pixel in every exposure covering it (the
    target itself included)."""

    found = {}
    n_exp = 0
    with open_2d(spec2d_path) as h:   # only the headers and WAVE-k tables are read
        for k in range(frame_count(h)):
            wave = frame_hdu(h, "WAVE", k)
            if wave is None:
                break
            fh = frame_header(h, k)
            if fh is None:
                continue
            frame = fh.get("DATAPATH")
            w = np.asarray(wave.data["wavelength"], float) * 1e4
            if frame not in index or not (w.min() < center_A < w.max()):
                continue
            j = int(np.argmin(np.abs(w - center_A)))
            lx, ly = float(wave.data["xs"][j]), float(wave.data["ys"][j])
            a = index[frame]
            on = (a[:, 1] <= ly) & (ly <= a[:, 2])
            x = a[on, 3] * ly**2 + a[on, 4] * ly + a[on, 5]
            lam = a[on, 6] * ly**2 + a[on, 7] * ly + a[on, 8]
            near = np.abs(lx - x) <= radius_pix
            n_exp += 1
            for sid, off, l in zip(a[on, 0][near].astype(int), (lx - x)[near], lam[near]):
                found.setdefault(int(sid), []).append((float(l), float(off)))
    return {sid: (float(np.median([q[0] for q in v])), float(np.median([q[1] for q in v])), len(v))
            for sid, v in found.items() if len(v) == n_exp}


def partner_score(spec1d_path, lam_A: float, snr_min: float = 2.0, lam_range=(10300.0, 18900.0), cap: float = 20.0) -> tuple[float, str, float]:
    """Best ``(score, anchor, z)`` for a line at ``lam_A`` over the anchors: score = summed S/N (each capped at
    ``cap``) of the partner lines detected at S/N >= ``snr_min`` at the redshift the anchor implies."""

    from ..grism.line_search import _snr_at, read_1d_spectrum

    try:
        w, f, e, _, _, cov = read_1d_spectrum(spec1d_path)
    except Exception:  # noqa: BLE001
        return -1, "", np.nan
    best = (0.0, "", np.nan)
    for anchor, partners in PARTNERS.items():
        z = lam_A / REST_LINES[anchor] - 1.0
        if z < 0:
            continue
        n = 0.0
        for p in partners:
            lp = REST_LINES[p] * (1 + z)
            if lam_range[0] < lp < lam_range[1] and abs(lp - lam_A) > 60:
                s = _snr_at(w, f, e, lp, cov=cov)
                n += min(float(s), cap) if np.isfinite(s) and s >= snr_min else 0.0
        if n > best[0]:
            best = (n, anchor, z)
    return best


def _assess(task):
    rows, trees, ext1d, mags, cfg = task
    out = []
    for sid, spec2d, spec1d, lam, line_flux in rows:
        try:
            owners = candidate_owners(spec2d, lam, trees, cfg["radius_pix"])
        except Exception:  # noqa: BLE001
            out.append(("unavailable", -1, np.nan, 0, -1, -1)); continue
        own = owners.get(sid)
        plausible = []
        for c, (lam_c, off_c, _) in owners.items():
            if c == sid or not (cfg["lam_range"][0] < lam_c < cfg["lam_range"][1]) or abs(off_c) > cfg["max_offset_pix"]:
                continue
            m = mags.get(c, np.nan)
            flam = 10 ** (-0.4 * (m + 48.6)) * 2.998e18 / (cfg["pivot_A"]) ** 2 if np.isfinite(m) else np.nan
            if not (np.isfinite(flam) and line_flux <= cfg["max_band_ratio"] * flam * cfg["width_A"]):
                continue
            plausible.append((c, lam_c))
        if not plausible:
            out.append(("self", sid, np.nan, 0, -1, -1)); continue
        s_self = partner_score(spec1d, lam)[0] if own is not None else -1
        best = (-1, None, np.nan)
        for c, lam_c in plausible:
            p = ext1d / spec1d.name.replace(f"_ID{sid}_", f"_ID{c}_")
            n, anchor, z = partner_score(p, lam_c) if exists_1d(p) else (-1, "", np.nan)
            if n > best[0]:
                best = (n, c, z)
        if best[0] >= cfg["min_score"] and best[0] > cfg["margin"] * max(s_self, 0.0):
            out.append(("neighbour", best[1], best[2], len(plausible), s_self, best[0]))
        elif s_self >= cfg["min_score"] and s_self > cfg["margin"] * max(best[0], 0.0):
            out.append(("self", sid, np.nan, len(plausible), s_self, best[0]))
        else:
            out.append(("ambiguous", -1, np.nan, len(plausible), s_self, best[0]))
    return out


def line_ownership(group: Path, emitters: Table, trace_cfg: dict, catalog: Table, n_workers: int = 1, radius_pix: float = 2.0,
                   max_offset_pix: float = 1.5, max_band_ratio: float = 0.8, band: str = "F146",
                   lam_range=(10300.0, 18900.0), min_score: float = 3.0, margin: float = 1.5) -> Table:
    """Adds ``ownership`` (self / neighbour / ambiguous), ``owner_id``, ``owner_z``, ``n_competitors``,
    ``partners_self``, ``partners_owner`` to ``emitters`` (a copy)."""

    from ..parallel import map_workers
    from ..post.lines import ROMAN_BANDS
    from .emitters import spec2d_of

    group = Path(group)
    t = emitters.copy()
    if not len(t):
        return t
    frames = set()
    for r in t:
        with open_2d(spec2d_of(group, r["file"])) as h:
            frames |= {frame_header(h, k).get("DATAPATH") for k in frame_indices(h) if frame_header(h, k) is not None}
    lists = [p for p in sorted((group / "grism/source_lists").glob("*_sources.ecsv"))
             if p.name.replace("_sources.ecsv", "_prep.fits") in frames]
    trees = {f: a for f, a in map_workers(frame_trace_index, [(str(p), trace_cfg) for p in lists], n_workers) if len(a)}
    mags = {int(r["ID"]): float(r["mag_ab"]) for r in catalog}
    pivot_um, width_um = ROMAN_BANDS[band]
    cfg = {"radius_pix": radius_pix, "max_offset_pix": max_offset_pix, "max_band_ratio": max_band_ratio,
           "pivot_A": pivot_um * 1e4, "width_A": width_um * 1e4, "lam_range": lam_range, "min_score": min_score, "margin": margin}
    ext1d = group / "grism/extract1d"
    rows = []
    for r in t:
        lf = float(r["line_band_ratio"]) * 10 ** (-0.4 * (float(r["mag_ab"]) + 48.6)) * 2.998e18 / (pivot_um * 1e4) ** 2 * width_um * 1e4 \
            if "line_band_ratio" in t.colnames else np.inf
        rows.append((int(r["ID"]), spec2d_of(group, r["file"]), ext1d / str(r["file"]), float(r["center_A"]), lf))
    # each worker gets the trees once per chunk of lines
    chunks = [rows[i:i + 60] for i in range(0, len(rows), 60)]
    res = [v for part in map_workers(_assess, [(c, trees, ext1d, mags, cfg) for c in chunks], n_workers) for v in part]
    for k, name in enumerate(("ownership", "owner_id", "owner_z", "n_competitors", "partners_self", "partners_owner")):
        t[name] = [v[k] for v in res]
    return t

#!/usr/bin/env python3
"""Is the base trace model good enough, or worth rebuilding?  A data-free summary of a group's trace self-calibration.

    pixi run python scripts/trace_diagnostics.py <work>/<group>

Reads ``grism/tracecal/trace_offsets.ecsv`` (the fitted per-SCA field correction) and
``trace_offsets_per_source.ecsv`` (the per-star measurements), and prints only amplitude *bins*, yes/no answers
and counts -- no values, coefficients, positions or IDs -- so the output can be shared as it is.

Per SCA, across the detector (pixels):

* ``centre``: the correction at the detector centre;
* ``linear``: variation of its best-fitting plane (shift excluded) -- what an affine / WCS-like error produces;
  ``grad dx`` / ``grad dy``: that plane's change across the full detector along detector x (u) and y (v);
  a rotation shows as d(dx)/dv = -d(dy)/du, a scale error as d(dx)/du = d(dy)/dv;
  the plane is also split into ``rot`` (rotation), ``scale`` (same scale on both axes), ``anam`` (different scale
  along x and along the dispersion, y -- a grism's anamorphic magnification) and ``skew``;
* ``curv``: variation left after removing that plane -- genuine optical-model (distortion) error;
* ``resid``: the largest median residual of the stars about the fit in a 4 x 4 grid of detector cells
  (structure the quadratic misses), from the well-measured stars within max(3 sigma, 1 px) of the fit (the
  fit's own inliers, approximately);
* ``roll``: the largest difference of median residuals between roll groups (rolls within 1 deg grouped, per SCA,
  since detector roll references differ between SCAs) -- a
  roll-dependent part would point at the direct-image WCS rather than the trace model;
* ``expo``: the scatter (robust rms) of the per-exposure median residuals -- per-exposure pointing / WCS jitter.

``roll`` and ``expo`` need the ``frame`` column (tracecal from RomanXYZ 2026-11-07 on); otherwise "n/a".

Model comparison (also needs ``frame``), per SCA and axis, on the inliers: robust rms of the residuals (fine bins)
of the field model refitted as a quadratic (``Q``, as tracecal), a cubic (``C``), and each plus one constant per
exposure (``Q+E``, ``C+E``: pointing / WCS jitter between exposures); and ``rollfit``: the largest difference
across the detector between a quadratic fitted to one roll group alone and the all-roll fit.  Which of these
lowers the scatter decides how the trace calibration should grow with several rolls and overlapping pointings.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table

BINS = (0.5, 1.0, 3.0, 10.0)
LABELS = ("<0.5", "0.5-1", "1-3", "3-10", ">10")
RMS_BINS = (0.2, 0.3, 0.5, 0.75, 1.0, 2.0)
RMS_LABELS = ("<0.2", "0.2-0.3", "0.3-0.5", "0.5-0.75", "0.75-1", "1-2", ">2")
NPIX = 4088.0


def bin_of(v: float) -> str:
    if not np.isfinite(v):
        return "n/a"
    return LABELS[int(np.searchsorted(BINS, abs(v), side="right"))]


def rms_bin(v: float) -> str:
    if not np.isfinite(v):
        return "n/a"
    return RMS_LABELS[int(np.searchsorted(RMS_BINS, abs(v), side="right"))]


def poly_design(u, v, order: int):
    cols = [np.ones_like(u)]
    for n in range(1, order + 1):
        cols += [u ** (n - k) * v ** k for k in range(n + 1)]
    return np.column_stack(cols)


def fit_models(u, v, val, frames, n_clip: int = 3) -> dict:
    """Robust rms of the residuals of Q, C, Q+E, C+E fitted to ``val`` (clipped at 3 sigma, ``n_clip`` passes)."""

    out = {}
    fr_ids = {f: i for i, f in enumerate(sorted(set(frames)))}
    fidx = np.array([fr_ids[f] for f in frames])
    for name, order, per_exp in (("Q", 2, False), ("C", 3, False), ("Q+E", 2, True), ("C+E", 3, True)):
        A = poly_design(u, v, order)
        if per_exp:
            E = np.zeros((u.size, len(fr_ids)))
            E[np.arange(u.size), fidx] = 1.0
            A = np.column_stack([A[:, 1:], E])          # one constant per exposure replaces the global one
        keep = np.ones(u.size, bool)
        res = np.full(u.size, np.nan)
        for _ in range(n_clip + 1):
            if keep.sum() <= A.shape[1] + 5:
                break
            coef, *_ = np.linalg.lstsq(A[keep], val[keep], rcond=None)
            res = val - A @ coef
            sig = robust_rms(res[keep])
            keep = np.abs(res) < max(3 * sig, 0.3)
        out[name] = robust_rms(res[keep]) if keep.sum() > A.shape[1] + 5 else np.nan
    return out


def roll_field_difference(u, v, val, groups_arr, min_n: int = 30) -> float:
    """Largest |quadratic(one roll) - quadratic(all)| over the detector [px]."""

    g = np.linspace(0, 1, 21)
    gu, gv = (a.ravel() for a in np.meshgrid(g, g))
    G = poly_design(gu, gv, 2)
    A = poly_design(u, v, 2)
    call, *_ = np.linalg.lstsq(A, val, rcond=None)
    worst = np.nan
    for gid in set(groups_arr):
        m = groups_arr == gid
        if gid < 0 or m.sum() < min_n:
            continue
        c, *_ = np.linalg.lstsq(A[m], val[m], rcond=None)
        d = float(np.max(np.abs(G @ (c - call))))
        worst = d if not np.isfinite(worst) else max(worst, d)
    return worst


def field(c, u, v):
    c = tuple(c) + (0.0,) * (6 - len(c))
    return c[0] + c[1] * u + c[2] * v + c[3] * u * u + c[4] * u * v + c[5] * v * v


def coeffs(row, axis):
    names = ("c0", "cx", "cy", "cxx", "cxy", "cyy")
    return [float(row[f"{axis}_{n}"]) if f"{axis}_{n}" in row.colnames and np.isfinite(row[f"{axis}_{n}"]) else 0.0
            for n in names]


def decompose(cdx, cdy):
    """Centre values, plane fit and curvature of the fitted field over the detector."""

    g = np.linspace(0.0, 1.0, 41)
    u, v = (a.ravel() for a in np.meshgrid(g, g))
    A = np.c_[np.ones_like(u), u, v]
    out = {}
    grads = {}
    for axis, c in (("dx", cdx), ("dy", cdy)):
        f = field(c, u, v)
        plane, *_ = np.linalg.lstsq(A, f, rcond=None)
        lin = A @ plane
        out[f"centre_{axis}"] = float(field(c, 0.5, 0.5))
        out[f"linear_{axis}"] = float(np.ptp(lin))
        out[f"curv_{axis}"] = float(np.ptp(f - lin))
        grads[axis] = plane[1:]                         # change across the full detector in u and in v [px]
    (a, b), (c, d) = grads["dx"], grads["dy"]
    out.update(dxu=a, dxv=b, dyu=c, dyv=d,
               rot=(c - b) / 2.0, conf=(a + d) / 2.0, anam=(a - d) / 2.0, skew=(b + c) / 2.0)
    out["rotation_like"] = bool(min(abs(b), abs(c)) > 1.0 and abs(b + c) < 0.3 * max(abs(b), abs(c)))
    out["scale_like"] = bool(min(abs(a), abs(d)) > 1.0 and abs(a - d) < 0.3 * max(abs(a), abs(d)))
    return out


def robust_rms(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size >= 3 else np.nan


def roll_groups(rolls: dict, tol: float = 1.0) -> dict:
    """frame -> roll-group index (angles within ``tol`` deg, on the circle)."""

    order = sorted(rolls, key=lambda k: rolls[k] % 360.0)
    groups, ref, gi = {}, None, -1
    for k in order:
        r = rolls[k] % 360.0
        if ref is None or abs((r - ref + 180.0) % 360.0 - 180.0) > tol:
            gi += 1
            ref = r
        groups[k] = gi
    # merge across 0/360
    if gi > 0 and order and abs(((rolls[order[0]] - rolls[order[-1]]) + 180.0) % 360.0 - 180.0) <= tol:
        groups = {k: (0 if g == gi else g) for k, g in groups.items()}
    return groups


def manifest(group_dir: Path):
    man = group_dir.parent / "group_manifests" / f"{group_dir.name}.ecsv"
    return Table.read(man, format="ascii.ecsv") if man.exists() else None


def frame_rolls(man) -> dict:
    """frame -> (sca, roll) from the group manifest."""

    if man is None or not {"roll", "filepath", "sca"} <= set(man.colnames):
        return {}
    return {Path(str(r["filepath"])).stem: (int(r["sca"]), float(r["roll"])) for r in man if np.isfinite(r["roll"])}


def sky_parity(group_dir: Path, man) -> dict:
    """sca -> sign of det(d(E, N)/d(x, y)) of one of its grism frames (mirrored SCAs flip a rotation's sense)."""

    from astropy.io import fits

    from romanxyz.grism.extract2d import sky_orientation

    out = {}
    if man is None:
        return out
    for r in man:
        sca = int(r["sca"])
        if sca in out or str(r["kind"]).lower() != "grism":
            continue
        prep = group_dir / "grism" / "prepared" / (Path(str(r["filepath"])).stem + "_prep.fits")
        if prep.exists():
            j11, j12, j21, j22 = sky_orientation(fits.getheader(prep, "SCI"), NPIX / 2, NPIX / 2)["jacobian"]
            det = j11 * j22 - j12 * j21
            if np.isfinite(det) and det != 0:
                out[sca] = float(np.sign(det))
    return out


def inliers(n_rows, r):
    """Well-measured stars within max(3 sigma, 1 px) of the fit."""

    from romanxyz.grism.tracecal import well_measured

    ok = well_measured(n_rows) & np.isfinite(r)
    if ok.sum() < 3:
        return ok
    med, sig = np.median(r[ok]), robust_rms(r[ok])
    return ok & (np.abs(r - med) < max(3 * sig, 1.0))


def common(values) -> tuple[str, str]:
    """(same sign on all?, bin of the spread) of a per-SCA term."""

    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if v.size < 2:
        return "n/a", "n/a"
    return ("yes" if (np.all(v > 0) or np.all(v < 0)) else "no"), bin_of(float(np.ptp(v)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group_dir", type=Path)
    a = ap.parse_args(argv)
    tc = a.group_dir / "grism" / "tracecal"
    sol = Table.read(tc / "trace_offsets.ecsv", format="ascii.ecsv")
    src = Table.read(tc / "trace_offsets_per_source.ecsv", format="ascii.ecsv")
    man = manifest(a.group_dir)
    has_frame = "frame" in src.colnames
    rolls = frame_rolls(man)
    parity = sky_parity(a.group_dir, man)
    groups, n_roll = {}, 0
    for sca in {v[0] for v in rolls.values()}:            # roll groups per SCA
        g = roll_groups({f: r for f, (s_, r) in rolls.items() if s_ == sca})
        groups.update(g)
        n_roll = max(n_roll, len(set(g.values())))

    print("trace diagnostics (bins in px across the detector; no values)")
    print(f"SCAs {len(sol)}; roll groups per SCA (1 deg) {n_roll or 'n/a'}; per-exposure info {'yes' if has_frame else 'no'}; "
          f"sky parity known for {len(parity)} SCAs, mirrored relative to the majority: "
          f"{min(sum(v > 0 for v in parity.values()), sum(v < 0 for v in parity.values())) if parity else 'n/a'}")
    hdr = ("SCA", "status", "centre dx/dy", "linear dx/dy", "rot", "scale", "anam", "skew", "curv dx/dy", "resid dx/dy",
           "roll dx/dy", "expo dx/dy", "mostly linear")
    print(" | ".join(hdr))
    summary = {"mostly_linear": 0, "curv_gt3": 0, "roll_gt1": 0, "expo_gt1": 0, "resid_gt1": 0}
    terms = {"rot_sky": [], "scale": [], "anam": [], "skew": []}
    models = []
    big = {"rot": 0, "anam": 0}
    for row in sol:
        sca = int(row["sca"])
        cdx, cdy = coeffs(row, "dx"), coeffs(row, "dy")
        d = decompose(cdx, cdy)
        terms["rot_sky"].append(d["rot"] * parity.get(sca, np.nan))
        terms["scale"].append(d["conf"]); terms["anam"].append(d["anam"]); terms["skew"].append(d["skew"])
        s = src[src["sca"] == sca]
        x, y = np.asarray(s["x0"], float), np.asarray(s["y0"], float)
        nrow = np.asarray(s["n_rows"], float)
        rx = np.asarray(s["dx"], float) - field(cdx, x / NPIX, y / NPIX)
        ry = np.asarray(s["dy"], float) - field(cdy, x / NPIX, y / NPIX)
        cell = (np.clip((x / NPIX * 4).astype(int), 0, 3) * 4 + np.clip((y / NPIX * 4).astype(int), 0, 3))
        resid, roll_d, expo_d = [], [np.nan, np.nan], [np.nan, np.nan]
        fr = np.asarray(s["frame"]).astype(str) if has_frame else None
        for i, r in enumerate((rx, ry)):
            ok = inliers(nrow, r)
            meds = [np.median(r[ok & (cell == k)]) for k in range(16) if (ok & (cell == k)).sum() >= 10]
            resid.append(float(np.max(np.abs(meds))) if meds else np.nan)
            if has_frame:
                gid = np.array([groups.get(f, -1) for f in fr])
                gm = [np.median(r[ok & (gid == g)]) for g in set(gid) if g >= 0 and (ok & (gid == g)).sum() >= 10]
                roll_d[i] = float(np.ptp(gm)) if len(gm) >= 2 else np.nan
                em = [np.median(r[ok & (fr == f)]) for f in set(fr) if (ok & (fr == f)).sum() >= 5]
                expo_d[i] = robust_rms(em)
        if has_frame:
            mrow = [f"SCA{sca:02d}"]
            gains = {}
            for axis, r, val in (("dx", rx, np.asarray(s["dx"], float)), ("dy", ry, np.asarray(s["dy"], float))):
                ok = inliers(nrow, r)
                if ok.sum() < 40:
                    mrow += ["n/a"] * 5
                    continue
                m = fit_models(x[ok] / NPIX, y[ok] / NPIX, val[ok], fr[ok])
                gid = np.array([groups.get(f, -1) for f in fr[ok]])
                rd = roll_field_difference(x[ok] / NPIX, y[ok] / NPIX, val[ok], gid)
                mrow += [rms_bin(m["Q"]), rms_bin(m["C"]), rms_bin(m["Q+E"]), rms_bin(m["C+E"]), bin_of(rd)]
                gains[axis] = m, rd
            models.append((mrow, gains))
        lin, curv = max(d["linear_dx"], d["linear_dy"]), max(d["curv_dx"], d["curv_dy"])
        mostly = lin > 0 and curv < 0.25 * lin
        big["rot"] += abs(d["rot"]) >= 0.5 * max(abs(d["conf"]), abs(d["anam"]), abs(d["skew"]))
        big["anam"] += abs(d["anam"]) >= 2.0 * abs(d["skew"])
        summary["mostly_linear"] += bool(mostly)
        summary["curv_gt3"] += curv > 3.0
        summary["resid_gt1"] += np.nanmax(resid) > 1.0 if np.isfinite(resid).any() else 0
        summary["roll_gt1"] += np.nanmax(roll_d) > 1.0 if np.isfinite(roll_d).any() else 0
        summary["expo_gt1"] += np.nanmax(expo_d) > 1.0 if np.isfinite(expo_d).any() else 0
        print(" | ".join([f"SCA{sca:02d}", str(row["status"]),
                          f"{bin_of(d['centre_dx'])}/{bin_of(d['centre_dy'])}",
                          f"{bin_of(d['linear_dx'])}/{bin_of(d['linear_dy'])}",
                          bin_of(d["rot"]), bin_of(d["conf"]), bin_of(d["anam"]), bin_of(d["skew"]),
                          f"{bin_of(d['curv_dx'])}/{bin_of(d['curv_dy'])}",
                          f"{bin_of(resid[0])}/{bin_of(resid[1])}",
                          f"{bin_of(roll_d[0])}/{bin_of(roll_d[1])}", f"{bin_of(expo_d[0])}/{bin_of(expo_d[1])}",
                          "yes" if mostly else "no"]))
    n = len(sol)
    print(f"SCAs mostly linear (curvature < 25% of the linear part): {summary['mostly_linear']} / {n}")
    print(f"SCAs with curvature > 3 px: {summary['curv_gt3']}; with cell residuals (inliers) > 1 px: {summary['resid_gt1']}")
    print(f"SCAs with roll-group differences > 1 px: {summary['roll_gt1'] if has_frame else 'n/a'}; "
          f"with per-exposure scatter > 1 px: {summary['expo_gt1'] if has_frame else 'n/a'}")
    print(f"SCAs where rotation is at least half the largest other linear term: {big['rot']} / {n}; "
          f"where the scale difference is along the detector axes (anam >= 2 skew): {big['anam']} / {n}")
    for name, label in (("rot_sky", "rotation (sense on the sky)"), ("scale", "scale"), ("anam", "anamorphic"), ("skew", "skew")):
        same, spread = common(terms[name])
        print(f"{label}: same sign on every SCA: {same}; spread across SCAs: {spread}")
    if models:
        print()
        print("model comparison: robust rms of inlier residuals [px] per model; rollfit = max |one-roll quadratic - all| [px]")
        print(" | ".join(("SCA", "dx Q", "dx C", "dx Q+E", "dx C+E", "dx rollfit", "dy Q", "dy C", "dy Q+E", "dy C+E", "dy rollfit")))
        cnt = {k: 0 for k in ("E_dx", "E_dy", "C_dx", "C_dy", "R_dx", "R_dy")}
        for mrow, gains in models:
            print(" | ".join(mrow))
            for axis, (m, rd) in gains.items():
                cnt[f"E_{axis}"] += bool(m["Q+E"] < 0.8 * m["Q"])
                cnt[f"C_{axis}"] += bool(m["C"] < 0.8 * m["Q"])
                cnt[f"R_{axis}"] += bool(np.isfinite(rd) and rd > 1.0)
        print(f"SCAs where per-exposure constants lower the rms by > 20%: dx {cnt['E_dx']}, dy {cnt['E_dy']}")
        print(f"SCAs where a cubic lowers the rms by > 20%: dx {cnt['C_dx']}, dy {cnt['C_dy']}")
        print(f"SCAs where a single roll's field differs by > 1 px: dx {cnt['R_dx']}, dy {cnt['R_dy']}")
    if "n_frames_ok" in sol.colnames:          # per-exposure constants (pointing offsets) fitted by tracecal
        print()
        print("per-exposure constants: frames ok / failed (no constant); spread of the constants [px]")
        print(" | ".join(("SCA", "frames ok", "frames failed", "dx spread", "dy spread")))
        for row in sol:
            print(" | ".join((f"SCA{int(row['sca']):02d}", str(int(row["n_frames_ok"])), str(int(row["n_frames_failed"])),
                              rms_bin(row["dx_frame_rms"]), rms_bin(row["dy_frame_rms"]))))
        print(f"frames ok {int(np.sum(sol['n_frames_ok']))}, failed {int(np.sum(sol['n_frames_failed']))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

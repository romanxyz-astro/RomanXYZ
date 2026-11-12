"""Group exposures into reduction units (ported in spirit from SAPPHIRES).

SAPPHIRES groups exposures by sky position.  Roman exposures from one field
share a ``field`` label when the simulation provides one; otherwise exposure
centres are linked friends-of-friends within ``radius_arcmin``.
"""

from __future__ import annotations

import numpy as np
from astropy.table import Table


def assign_groups(manifest: Table, radius_arcmin: float = 30.0, mode: str = "auto") -> Table:
    """Group exposures: by their ``field`` label, or by sky position (friends of friends within ``radius_arcmin``).

    ``mode``: ``single`` (every exposure in one combined group, ``group_001_all``: several visits, rolls and
    bands reduced together), ``label`` (files without a label go by position), ``position`` (always by position), or ``auto``
    (the default): by label, unless that leaves a group with grism exposures but no direct image, or the reverse;
    real L2 labels include the observation and visit, so a direct image and its grism exposures taken in
    different visits would otherwise be separated.
    """

    manifest = manifest.copy()
    if len(manifest) == 0:
        raise ValueError("No rate images found: check input_roots / file_patterns")
    if mode == "single":
        manifest["group_id"] = ["group_001_all"] * len(manifest)
        return manifest
    by_position = mode == "position"
    if mode == "auto":
        kinds = {}
        for f, k in zip(manifest["field"], manifest["kind"]):
            if str(f):
                kinds.setdefault(str(f), set()).add("direct" if str(k) == "direct" else "spectral")
        by_position = any(len(v) < 2 for v in kinds.values()) and len(set().union(*kinds.values())) == 2
    labels = np.array([""] * len(manifest), dtype=object)
    has_field = np.array([bool(str(v)) and not by_position for v in manifest["field"]], dtype=bool)
    labels[has_field] = [str(v) for v in manifest["field"][has_field]]
    rest = np.where(~has_field)[0]
    if rest.size:
        labels[rest] = _fof_labels(np.asarray(manifest["ra_center"])[rest], np.asarray(manifest["dec_center"])[rest], radius_arcmin)
    order = {label: i for i, label in enumerate(sorted(set(labels)))}
    manifest["group_id"] = [f"group_{order[label] + 1:03d}_{label}" for label in labels]
    return manifest


def _fof_labels(ra, dec, radius_arcmin):
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    n = len(ra)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    coord = SkyCoord(ra, dec, unit="deg")
    for i in range(n):
        close = np.where(coord[i].separation(coord) < radius_arcmin * u.arcmin)[0]
        for j in close:
            parent[find(j)] = find(i)
    roots = [find(i) for i in range(n)]
    names = {root: f"sky{k:03d}" for k, root in enumerate(dict.fromkeys(roots))}
    return [names[r] for r in roots]


def summarize_groups(manifest: Table) -> Table:
    rows = []
    for group_id in sorted(set(manifest["group_id"])):
        sub = manifest[manifest["group_id"] == group_id]
        rows.append({
            "group_id": group_id,
            "n_grism": int(np.sum(sub["kind"] == "grism")),
            "n_direct": int(np.sum(sub["kind"] == "direct")),
            "scas": ",".join(str(s) for s in sorted(set(int(v) for v in sub["sca"]))),
            "rolls": ",".join(f"{r:g}" for r in sorted(set(float(v) for v in sub["roll"]))),
            "ra_center": float(np.nanmedian(sub["ra_center"])),
            "dec_center": float(np.nanmedian(sub["dec_center"])),
        })
    return Table(rows=rows)


def write_group_products(manifest: Table, output_root) -> dict:
    from pathlib import Path

    output_root = Path(output_root)
    (output_root / "group_manifests").mkdir(parents=True, exist_ok=True)
    manifest.write(output_root / "manifest_all.ecsv", format="ascii.ecsv", overwrite=True)
    groups = summarize_groups(manifest)
    groups.write(output_root / "groups.ecsv", format="ascii.ecsv", overwrite=True)
    paths = {}
    for group_id in groups["group_id"]:
        path = output_root / "group_manifests" / f"{group_id}.ecsv"
        manifest[manifest["group_id"] == group_id].write(path, format="ascii.ecsv", overwrite=True)
        paths[str(group_id)] = path
    return paths

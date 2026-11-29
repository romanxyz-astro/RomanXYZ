"""Readers for the star/galaxy classification and the spike / photometric-consistency flags of a group, shared by the
quick-look list scripts (select_emitters.py, quicklook_candidates.py, quicklook_highz_structure.py,
quicklook_standardize.py).

* ``<group>/imaging/catalogs/star_class.ecsv``: ``star_class`` (star / uncertain / galaxy / artifact), ``star_prob``
  (heuristic score mapped to 0-1), ``star_reason`` (the evidence), per catalogue source.  ``star`` and ``artifact``
  (a catalogue entry made of a bright star's spike or saturated-pixel fragment) are not usable sources; ``uncertain``
  (stellar-looking but protected by an emission line, a QSO / NIRSpec redshift or the broad_line / cbe lists, or
  unconfirmed) is kept and flagged.
* ``<group>/imaging/catalogs/spike_flags.ecsv``: ``spike_flag`` bits 1/2/4/8 = a bright star's diffraction spike
  predicted to carry >= 20% of the source's mosaic flux in F106/F146/F158/F184, 16 = the F146 second-roll spike set
  (single-exposure catalogue F146 only); ``phot_flag`` bits 1/2/4/8 = catalogue (single-exposure Kron) flux > 3x the
  mosaic flux in that band, 16/32/64/128 = forced mosaic flux of that band > 3x every other band; forced mosaic
  photometry ``f_<band>`` / ``e_<band>`` (uJy, r = 3 px, point-source corrected).

``path`` arguments: ``"auto"`` = the default file if it exists (else None: callers keep their old behaviour),
``"none"`` = off, or an explicit path.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.table import Table

BANDS = ("F106", "F146", "F158", "F184")
SPIKE_BIT = {"F106": 1, "F146": 2, "F158": 4, "F184": 8}
KRON_BIT = {"F106": 1, "F146": 2, "F158": 4, "F184": 8}
SED_BIT = {"F106": 16, "F146": 32, "F158": 64, "F184": 128}
NOT_USABLE = ("star", "artifact")


def _resolve(group: Path, path, name: str):
    if path is None or str(path).lower() == "none":
        return None
    p = Path(group) / "imaging/catalogs" / name if str(path).lower() == "auto" else Path(path)
    if not p.exists():
        if str(path).lower() == "auto":
            return None
        raise SystemExit(f"{p} not found")
    return p


def load_star_class(group: Path, path="auto") -> dict | None:
    """``{ID: (star_class, star_prob, star_reason)}`` or None."""
    p = _resolve(group, path, "star_class.ecsv")
    if p is None:
        return None
    t = Table.read(p, format="ascii.ecsv")
    return {int(i): (str(c), float(pr), str(r)) for i, c, pr, r in zip(t["ID"], t["star_class"], t["star_prob"], t["star_reason"])}


def load_spike_flags(group: Path, path="auto") -> Table | None:
    """The spike / photometric flags; a table written with its bit layout in the metadata (``spike_bit_map``,
    ``kron_bit_map``, ``sed_bit_map``: band sets other than F106/F146/F158/F184) updates SPIKE_BIT / KRON_BIT /
    SED_BIT in place, so callers that use them read that layout."""
    p = _resolve(group, path, "spike_flags.ecsv")
    if p is None:
        return None
    t = Table.read(p, format="ascii.ecsv")
    for key, bits in (("spike_bit_map", SPIKE_BIT), ("kron_bit_map", KRON_BIT), ("sed_bit_map", SED_BIT)):
        m = t.meta.get(key)
        if isinstance(m, dict) and m:
            bits.clear()
            bits.update({str(k): int(v) for k, v in m.items()})
    return t


def add_star_columns(t: Table, sc: dict | None) -> np.ndarray:
    """Add ``star_class``, ``star_prob``, ``star_reason`` to ``t`` (in place); return the not-usable mask
    (star / artifact).  Without a classification: columns ``""`` / NaN and an all-False mask."""
    ids = np.asarray(t["ID"], int)
    if sc is None:
        return np.zeros(len(t), bool)
    v = [sc.get(int(i), ("", np.nan, "")) for i in ids]
    t["star_class"] = [x[0] for x in v]
    t["star_prob"] = np.array([x[1] for x in v], float)
    t["star_reason"] = [x[2] for x in v]
    return np.isin(np.asarray(t["star_class"]), NOT_USABLE)


def flags_for(sf: Table | None, ids) -> Table | None:
    """Rows of the spike-flag table for ``ids`` (missing IDs: zero flags, NaN photometry)."""
    if sf is None:
        return None
    row = {int(i): k for k, i in enumerate(sf["ID"])}
    k = np.array([row.get(int(i), -1) for i in ids], int)
    out = Table({"ID": np.asarray(ids, int)})
    for c in sf.colnames:
        if c == "ID":
            continue
        col = np.asarray(sf[c])
        if col.dtype.kind in "iub":
            out[c] = np.where(k >= 0, col[np.clip(k, 0, None)], 0)
        else:
            out[c] = np.where(k >= 0, np.asarray(col, float)[np.clip(k, 0, None)], np.nan)
    return out


def blue_detections(group: Path, ids, z_min: float = 7.2, nsig: float = 3.0, path="auto"):
    """Bands blueward of Lyman-alpha at z >= ``z_min`` detected at >= ``nsig`` in the external photometry
    (``<group>/external/photz/phot_input.fits``: e.g. HSC g r i z y, NIRCam F090W): a z > 7 source has no flux
    there.  Returns (list of band strings per ID, has-coverage mask) or (None, None) without the table."""
    p = Path(group) / "external/photz/phot_input.fits" if str(path).lower() == "auto" else (None if str(path).lower() == "none" else Path(path))
    if p is None or not p.exists():
        return None, None
    t = Table.read(p)
    row = {int(i): k for k, i in enumerate(t["ID"])}
    lya_um = 0.121567 * (1 + z_min)
    # band red edges (um): everything entirely blueward of Lya at z_min
    bands = [b for b, red in (("HSC_G", 0.56), ("HSC_R", 0.72), ("HSC_I", 0.86), ("HSC_Z", 0.94), ("HSC_Y", 1.07),
                              ("NRC_F090W", 1.01)) if red <= lya_um + 0.04 and f"f_{b}" in t.colnames]
    out, cov = [], []
    for i in ids:
        k = row.get(int(i))
        if k is None:
            out.append(""); cov.append(False); continue
        det, c = [], False
        for b in bands:
            f, e = float(t[f"f_{b}"][k]), float(t[f"e_{b}"][k])
            if np.isfinite(e) and e > 0:
                c = True
                if np.isfinite(f) and f / e >= nsig:
                    det.append(f"{b.split('_')[1]}({f / e:.0f}s)")
        out.append(" ".join(det)); cov.append(c)
    return out, np.array(cov, bool)

"""A small product folder for quick science: only the line-emitter sample.

    romanxyz.products.lite.make_lite(<output_root>/products_<version>/<group>)
    -> <output_root>/products_<version>_emitters/<group>/

The sample is ``catalogs/line_emitter_sample.ecsv`` of the full product folder (the confident emitters and the
[OIII] + Halpha galaxies).  For each: the combined 2-D product (every plane), the 1-D spectrum, the emission-line
stamps and maps, and a direct-image cutout (FITS with WCS); the catalogs restricted to the sample; the VI pages, the
quick-science figures and the quality reference.  Files are hard links when possible (no extra disk here; ``tar``
and ``rsync -H`` keep them as one copy each, ``cp`` makes real copies).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from astropy.table import Table

from .build import _link


def _ids(name: str) -> int:
    return int(name.split("_ID")[1].split("_")[0].split(".")[0])


def direct_cutout(group: Path, ra: float, dec: float, out: Path, half: int = 50) -> bool:
    """``half``-px cutout of the direct image around (``ra``, ``dec``) with its WCS (SCI, ERR, DQ)."""

    from astropy.io import fits
    from astropy.nddata import Cutout2D
    from astropy.wcs import WCS

    for f in sorted((Path(group) / "imaging" / "prepared").glob("*.fits")):
        with fits.open(f, memmap=True, lazy_load_hdus=True) as h:
            w = WCS(h["SCI"].header)
            x, y = w.world_to_pixel_values(ra, dec)
            ny, nx = h["SCI"].data.shape
            if not (0 <= x < nx and 0 <= y < ny):                     # near an edge: a partial cutout, NaN-padded
                continue
            hdus = [fits.PrimaryHDU(header=h[0].header)]
            for ext in ("SCI", "ERR", "DQ"):
                if ext in h:
                    c = Cutout2D(h[ext].data, (float(x), float(y)), 2 * half + 1, wcs=w, mode="partial", fill_value=np.nan if ext != "DQ" else 1)
                    hd = c.wcs.to_header()
                    hd["EXTNAME"] = ext
                    hdus.append(fits.ImageHDU(c.data, header=hd))
            hdus[0].header["SRCFILE"] = (f.name, "direct image the cutout comes from")
            fits.HDUList(hdus).writeto(out, overwrite=True)
            return True
    return False


def _vi_one(task):
    from .vi import vi_page

    group, entry, out, dpi = task
    try:
        return vi_page(group, [entry], out, dpi=dpi) is not None
    except Exception:  # noqa: BLE001
        return False


def make_lite(full_dir, out_dir=None, group_dir=None, cutout_half: int = 50, dpi: int = 300, n_workers: int = 1, log=print) -> Path:
    full = Path(full_dir)
    group = Path(group_dir) if group_dir else full.parent.parent / full.name
    out = Path(out_dir) if out_dir else full.parent.parent / f"{full.parent.name}_emitters" / full.name
    if out.exists():
        shutil.rmtree(out)
    for sub in ("catalogs", "spectra/2d", "spectra/1d", "stamps", "linemaps", "direct", "vi", "science", "quality"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    sample = Table.read(full / "catalogs/line_emitter_sample.ecsv", format="ascii.ecsv")
    ids = set(int(i) for i in sample["ID"])
    # catalogs: restricted to the sample
    for name in ("line_emitter_sample", "confident_emitters", "oiii_halpha_pairs"):
        p = full / "catalogs" / f"{name}.ecsv"
        if p.exists():
            shutil.copy2(p, out / "catalogs" / p.name)
    for name in ("emission_lines", "spec_catalog", "line_candidates"):
        p = full / "catalogs" / f"{name}.ecsv"
        if p.exists():
            t = Table.read(p, format="ascii.ecsv")
            t[[int(i) in ids for i in t["ID"]]].write(out / "catalogs" / p.name, format="ascii.ecsv", overwrite=True)
    spec = Table.read(out / "catalogs/spec_catalog.ecsv", format="ascii.ecsv")
    # spectra, stamps, line maps
    n = {"2d": 0, "1d": 0, "stamps": 0, "linemaps": 0, "direct": 0, "vi": 0}
    for r in spec:
        for kind, col in (("2d", "file_2d"), ("1d", "file_1d")):
            src = full / str(r[col])
            if src.exists():
                _link(src, out / "spectra" / kind / src.name)
                n[kind] += 1
    for sub in ("stamps", "linemaps"):
        for f in (full / sub).glob("*.fits") if (full / sub).exists() else []:
            if _ids(f.name) in ids:
                _link(f, out / sub / f.name)
                n[sub] += 1
    for r in spec:
        if direct_cutout(group, float(r["RA"]), float(r["DEC"]), out / "direct" / f"direct_ID{int(r['ID'])}.fits", cutout_half):
            n["direct"] += 1
    # one VI image per source: its line marked, the common lines at its z labelled, flags in the title
    best = {}
    cand = out / "catalogs/line_candidates.ecsv"
    if cand.exists():
        from ..grism.line_search import best_per_source

        for r in best_per_source(Table.read(cand, format="ascii.ecsv")):
            best.setdefault(int(r["ID"]), r)
    zs = {int(r["ID"]): float(r["z"]) for r in sample}
    own = {}
    ce = out / "catalogs/confident_emitters.ecsv"
    if ce.exists():
        t = Table.read(ce, format="ascii.ecsv")
        if "ownership" in t.colnames:
            own = {int(r["ID"]): (str(r["ownership"]), int(r["n_competitors"])) for r in t}
    tasks = []
    for sid in sorted(ids):
        r = best.get(sid)
        note = f"{r['anchor']} S/N {float(r['snr']):.1f}" if r is not None else ""
        if r is not None and "scattered_light" in r.colnames and bool(r["scattered_light"]):
            note += "; SCATTERED LIGHT at the line"
        o = own.get(sid)
        if o is not None and o[0] == "ambiguous":
            note += f"; owner ambiguous ({o[1]} other trace(s) there)"
        entry = {"ID": sid, "z": zs.get(sid), "center_A": float(r["center_A"]) if r is not None else None, "note": note}
        tasks.append((str(group), entry, str(out / "vi" / f"vi_ID{sid}.png"), dpi))
    from ..parallel import map_workers

    n["vi"] = int(sum(map_workers(_vi_one, tasks, n_workers)))
    # quick-look figures and quality
    for f in (full / "science").glob("*"):
        _link(f, out / "science" / f.name)
    for f in ("quality.txt", "quality.json", "trace_performance.png", "distortion.png", "trace_offsets.ecsv"):
        if (full / "quality" / f).exists():
            _link(full / "quality" / f, out / "quality" / f)
    for name in ("overview.png", "rgb_mosaic.png", "mosaic.png"):
        if (full / "imaging" / name).exists():
            shutil.copy2(full / "imaging" / name, out / name)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    restricted = "RESTRICTED" in (full / "README.md").read_text() if (full / "README.md").exists() else False
    (out / "README.md").write_text(f"""# Lite data product: line emitters ({full.parent.name} / {full.name})
{chr(10) + 'RESTRICTED: derived from restricted data or calibration -- do not share, commit or upload.' + chr(10) if restricted else ''}
| path | contents |
|---|---|
| `catalogs/line_emitter_sample.ecsv` | the {len(ids)} sources: ID, z |
| `catalogs/confident_emitters.ecsv` | confident line emitters: line, z, S/N, flux, FWHM, EW, flags, ownership (self / ambiguous) |
| `catalogs/oiii_halpha_pairs.ecsv` | [OIII]5008 + Halpha galaxies: both line wavelengths, z, S/N of each line |
| `catalogs/emission_lines.ecsv` | every common line measured at each source's z: flux, error, S/N (1e-17 erg/s/cm^2) |
| `catalogs/spec_catalog.ecsv` | direct-image photometry, size, flags, file names |
| `catalogs/line_candidates.ecsv` | line-search candidates of these sources (up to 3 per source; `rank` 1 = best) |
| `spectra/2d/` | combined 2-D spectra, one FITS per source: SPEC2D (with continuum), LINE2D (continuum removed), CONTAM2D, CONTAMERR2D, DECONTAM2D (contamination removed), WHT2D (inverse variance), COV2D, COVX2D, COVL2D; the same per roll (-ROLL<r>) and per exposure (-<i>) with DQ2D and WAVE-i (wavelength, detector position, trace Jacobian); STATS; direct-image cut-outs per band (DIRECT_<band> north up with WCS; ALIGN_<band> / ALIGNROLL_<band> on the strip geometry); exposure metadata on WAVE-i; compact sources (header EXTENDED = F) keep only the coadd and, per exposure, LINE2D/WHT2D/DQ2D/WAVE |
| `spectra/1d/` | 1-D spectra (text): wavelength_um; boxcar and optimal (_opt) flux, error, continuum-removed flux, contamination, covariance |
| `stamps/` | emission-line stamps, native pixels, per exposure |
| `linemaps/` | emission-line maps on the sky |
| `direct/` | direct-image cutouts, {2 * cutout_half + 1} x {2 * cutout_half + 1} px (0.11"/px): SCI, ERR, DQ with WCS |
| `vi/` | one VI image per source (`vi_ID<id>.png`) |
| `science/` | quick-look figures |
| `quality/` | trace and wavelength quality of the run |
| `overview.png`, `rgb_mosaic.png` | whole field |

Units: f_lambda in 1e-17 erg/s/cm^2/A. DQ bit 14 (16384): bright-star halo or ghost.
""")
    log(f"[lite] {len(ids)} sources -> {out}: " + ", ".join(f"{k} {v}" for k, v in n.items()) + f"; {size / 1e9:.2f} GB")
    return out

"""2-D product files: format v1 (one file) and v2 (coadd file + per-exposure sidecar), and one reader for both.

v1 (no ``PRODVER``): ``spec_2d_<...>_comb.fits`` holds the coadds and every exposure's planes as ``<PLANE>-<k>``
extensions (``WAVE-k``, ``DQ2D-k``, ``SPEC2D-k``, ...), a few hundred extensions per source.

v2 (``PRODVER = 2``) splits that file in two:

* ``spec_2d_<...>_comb.fits`` (same name): the v1 primary, coadd planes, ``STATS``, direct cut-outs and ``-ROLL<r>``
  coadds, unchanged, plus

  - ``EXPOSURES``: one row per exposure ``k``: ``col0``, ``ncol``, ``ny`` and ``cards``, the exposure extensions'
    header cards (JSON, ``{plane: [[key, value, comment], ...]}``; the planes the exposure has);
  - ``EXPTRACE``: one row per native trace sample of every exposure (rows ``col0 .. col0 + ncol - 1`` are
    exposure ``k``): ``k``, ``wavelength``, ``xs``, ``ys`` (as ``WAVE-k``) and ``dq_core``, the bitwise OR of
    ``DQ2D-k`` over the central +-``EXPCORE`` rows.

  What the line-search checks need per exposure is here, so they never open the sidecar.
* ``spec_2d_<...>_exp.fits`` (primary card ``SIDECAR``): one image per plane, the exposures concatenated along
  the dispersion (columns ``col0 .. col0 + ncol - 1`` of exposure ``k``), the ``WAVE`` table as a
  (columns, samples) float64 image; lossless GZIP_2 tile compression by default.  ``DECONTAM2D-k`` is not
  stored: it is ``float32(SPEC2D-k - nan_to_num(CONTAM2D-k))``, computed on read.

Open either format with :func:`open_2d`: ``h["SPEC2D-3"]``, ``"LINE2D-0" in h`` and the
:mod:`~romanxyz.grism.extract2d` helpers (``frame_hdu``, ``frame_header``, ``frame_count``) then work as on a v1
file, the exposure extensions built from the sidecar on demand.  :func:`exposure_trace` serves the trace and
``dq_core`` without the sidecar.  The ``prune`` step deletes a v2 sidecar.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
from pathlib import Path

import numpy as np

EXPOSURE_HDU = re.compile(r"^(WAVE|DQ2D|WHT2D|LINE2D|SPEC2D|CONTAM2D|CONTAMERR2D|DECONTAM2D|COV2D|COVX2D|COVL2D)-(\d+)$")
_STRUCTURAL = re.compile(r"^(SIMPLE|XTENSION|BITPIX|NAXIS\d*|PCOUNT|GCOUNT|EXTEND|EXTNAME|TFIELDS|TTYPE\d+|TFORM\d+|"
                         r"TUNIT\d+|TDIM\d+|TNULL\d+|TSCAL\d+|TZERO\d+|TDISP\d+|BSCALE|BZERO)$")
EXPCORE = 3
PRODVER = 2


def sidecar_path(path) -> Path:
    """The v2 sidecar next to a 2-D product: ``..._comb.fits`` -> ``..._exp.fits``."""

    p = Path(path)
    name = p.name[:-len("_comb.fits")] if p.name.endswith("_comb.fits") else p.stem
    return p.with_name(name + "_exp.fits")


GZIP_LEVEL = 1      # sidecar zlib level: 6x faster to write than astropy's fixed 9, 3% larger, same read speed


@contextlib.contextmanager
def _gzip_level(level: int):
    """astropy compresses GZIP tiles with ``gzip.compress`` at its default level 9 and has no option for it."""

    try:
        from astropy.io.fits.hdu.compressed import _codecs
    except ImportError:            # pragma: no cover - other astropy layouts: default level
        yield
        return
    orig = getattr(_codecs, "gzip_compress", None)
    if orig is None:               # pragma: no cover
        yield
        return
    import functools
    import gzip

    _codecs.gzip_compress = functools.partial(gzip.compress, compresslevel=int(level))
    try:
        yield
    finally:
        _codecs.gzip_compress = orig


def write_atomic(hdul, output: Path):
    output = Path(output)
    tmp = output.with_name(output.name + ".tmp")
    hdul.writeto(tmp, overwrite=True)
    os.replace(tmp, output)


# ------------------------------------------------------------------------------------------------------------ writer
def _cards(header) -> list:
    from astropy.io.fits.card import Undefined

    out = []
    for c in header.cards:
        if _STRUCTURAL.match(c.keyword):
            continue
        v = c.value
        if isinstance(v, Undefined):
            v = None
        elif isinstance(v, np.generic):
            v = v.item()
        out.append([c.keyword, v, c.comment])
    return out


def _header(cards):
    from astropy.io import fits

    h = fits.Header()
    for key, value, comment in cards:
        if key in ("COMMENT", "HISTORY", ""):
            h.append((key, value), bottom=True)
        else:
            h.append(fits.Card(key, value, comment), bottom=True)
    return h


def _decontam(spec, contam):
    return np.float32(np.asarray(spec, np.float32) - np.nan_to_num(np.asarray(contam, np.float32)))


def split_v2(hdul, sidecar_name: str, compression: str = "GZIP_2"):
    """``(coadd, sidecar)`` HDULists of a v1 2-D product (``sidecar`` None when it has no exposure planes)."""

    from astropy.io import fits

    front, roll, exp = [], [], {}
    for x in hdul:
        m = EXPOSURE_HDU.match(x.name)
        if m:
            exp.setdefault(int(m.group(2)), {})[m.group(1)] = x
        elif "-ROLL" in x.name:
            roll.append(x)
        else:
            front.append(x)
    prim = fits.PrimaryHDU(header=front[0].header.copy())
    prim.header["PRODVER"] = (PRODVER, "2-D product format: coadd file + sidecar")
    prim.header["EXPCORE"] = (EXPCORE, "dq_core: DQ2D-k OR over central +-rows")
    coadd = [prim, *front[1:]]
    ks = sorted(exp)
    if not ks:
        prim.header["SIDECAR"] = ("", "no per-exposure sidecar")
        return fits.HDUList(coadd + roll), None

    rows, trace, cards_all, arrays = [], {"k": [], "wavelength": [], "xs": [], "ys": [], "dq_core": []}, [], {}
    wave_cols = None
    col0 = 0
    for k in ks:
        e = exp[k]
        wt = e["WAVE"]
        cols = [(c.name, c.format, c.unit or "") for c in wt.columns]
        if wave_cols is None:
            wave_cols = cols
        if cols != wave_cols or any(f != "D" for _, f, _ in cols):
            raise ValueError(f"exposure {k}: WAVE columns {cols} differ from {wave_cols} or are not float64")
        ncol = len(wt.data)
        cards = {}
        ny = 0
        for name, x in e.items():
            cards[name] = _cards(x.header)
            if name in ("WAVE", "DECONTAM2D"):
                continue
            a = np.asarray(x.data)
            if a.ndim != 2 or a.shape[1] != ncol:
                raise ValueError(f"{name}-{k}: shape {a.shape}, expected (ny, {ncol})")
            ny = ny or a.shape[0]
            if a.shape[0] != ny:
                raise ValueError(f"{name}-{k}: {a.shape[0]} rows, other planes {ny}")
            arrays.setdefault(name, []).append((col0, a))
        if "DECONTAM2D" in e:
            d = np.asarray(e["DECONTAM2D"].data)
            if "SPEC2D" in e and "CONTAM2D" in e and np.array_equal(d, _decontam(e["SPEC2D"].data, e["CONTAM2D"].data),
                                                                  equal_nan=True):
                cards["DECONTAM2D"].insert(0, ["_COMPUTED", True, ""])         # rebuilt on read
            else:
                arrays.setdefault("DECONTAM2D", []).append((col0, d))
        w = np.asarray(wt.data["wavelength"], float)
        if "DQ2D" in e:
            dq = np.asarray(e["DQ2D"].data).astype(np.int32)
            mid = dq.shape[0] // 2
            core = np.bitwise_or.reduce(dq[max(mid - EXPCORE, 0):mid + EXPCORE + 1], axis=0)
        else:
            core = np.zeros(ncol, np.int32)
        trace["k"].append(np.full(ncol, k, np.int32))
        trace["wavelength"].append(w)
        for c in ("xs", "ys"):
            trace[c].append(np.asarray(wt.data[c], float) if c in wt.columns.names else np.full(ncol, np.nan))
        trace["dq_core"].append(core)
        rows.append((k, col0, ncol, ny))
        cards_all.append(json.dumps(cards, separators=(",", ":")))
        col0 += ncol

    expo = fits.BinTableHDU.from_columns([
        fits.Column("k", "J", array=np.array([r[0] for r in rows], np.int32)),
        fits.Column("col0", "K", array=np.array([r[1] for r in rows], np.int64)),
        fits.Column("ncol", "J", array=np.array([r[2] for r in rows], np.int32)),
        fits.Column("ny", "J", array=np.array([r[3] for r in rows], np.int32)),
        fits.Column("cards", f"{max(len(c) for c in cards_all)}A", array=np.array(cards_all))], name="EXPOSURES")
    expo.header["COMMENT"] = "one row per exposure k; cards = its extensions' header cards (JSON)"
    tr = fits.BinTableHDU.from_columns([
        fits.Column("k", "J", array=np.concatenate(trace["k"])),
        fits.Column("wavelength", "D", unit="um", array=np.concatenate(trace["wavelength"])),
        fits.Column("xs", "D", array=np.concatenate(trace["xs"])),
        fits.Column("ys", "D", array=np.concatenate(trace["ys"])),
        fits.Column("dq_core", "J", array=np.concatenate(trace["dq_core"]))], name="EXPTRACE")
    tr.header["COMMENT"] = "exposure k's native trace: rows col0 .. col0+ncol-1 (EXPOSURES); dq_core: OR of DQ2D-k over the central +-EXPCORE rows"
    prim.header["SIDECAR"] = (sidecar_name, "per-exposure planes")
    coadd = fits.HDUList([*coadd, expo, tr, *roll])

    side = [fits.PrimaryHDU()]
    side[0].header["PRODVER"] = PRODVER
    side[0].header["NEXP"] = (len(ks), "exposures")
    side[0].header["NCOLTOT"] = (col0, "exposure columns, concatenated")

    def image(arr, name):
        if compression and compression.lower() != "none":
            return fits.CompImageHDU(arr, name=name, compression_type=compression, quantize_level=0.0,
                                     tile_shape=(arr.shape[0], min(arr.shape[1], 8192)))
        return fits.ImageHDU(arr, name=name)

    ny_all = max(r[3] for r in rows)
    for name, parts in arrays.items():
        dt = np.asarray(parts[0][1]).dtype.newbyteorder("=")
        arr = np.full((ny_all, col0), 0 if dt.kind in "iu" else np.nan, dt)
        for c0, a in parts:
            arr[:a.shape[0], c0:c0 + a.shape[1]] = a
        side.append(image(arr, name))
    w = np.empty((len(wave_cols), col0), np.float64)
    for k, c0, ncol, _ in rows:
        wd = exp[k]["WAVE"].data
        for i, (c, _, _) in enumerate(wave_cols):
            w[i, c0:c0 + ncol] = wd[c]
    h = image(w, "WAVE")
    for i, (c, _, u) in enumerate(wave_cols, 1):
        h.header[f"WCOL{i}"] = c
        h.header[f"WUNIT{i}"] = u
    side.append(h)
    return coadd, fits.HDUList(side)


def write_2d_product(hdul, path, version: int = PRODVER, compression: str = "GZIP_2", keep_exposures: bool = True):
    """Write a 2-D product built as v1 (``extract2d``) in format ``version``; the sidecar is written first, so an
    existing coadd file always has a complete sidecar.  Without ``keep_exposures`` the per-exposure planes are not
    written (v2: no sidecar, ``SIDECAR = ''``, the exposure table and traces stay; v1: only WAVE-k and DQ2D-k stay),
    ``NFRAMEHD`` unchanged, so exposure loops still run over the traces and find no planes."""

    path = Path(path)
    side_path = sidecar_path(path)
    if int(version) < 2:
        if not keep_exposures:
            from astropy.io import fits

            hdul = fits.HDUList([x for x in hdul if not ((m := EXPOSURE_HDU.match(x.name)) and m.group(1) not in ("WAVE", "DQ2D"))])
        write_atomic(hdul, path)
        side_path.unlink(missing_ok=True)
        return
    coadd, side = split_v2(hdul, side_path.name, compression)
    if side is not None and not keep_exposures:
        coadd[0].header["SIDECAR"] = ("", "per-exposure planes not kept (frame_planes selection)")
        side = None
    if side is not None:
        with _gzip_level(GZIP_LEVEL):
            write_atomic(side, side_path)
    else:
        side_path.unlink(missing_ok=True)
    write_atomic(coadd, path)


def convert_to_v2(path, compression: str = "GZIP_2") -> bool:
    """Rewrite a v1 2-D product as v2 in place (False if it is v2 already)."""

    from astropy.io import fits

    with fits.open(path, memmap=False) as h:
        if int(h[0].header.get("PRODVER", 1)) >= 2:
            return False
        h.readall()
        write_2d_product(h, path, PRODVER, compression)
    return True


def prune_v2(path) -> int:
    """``prune_exposure_planes`` for v2: delete the sidecar, drop the per-exposure ``ALIGN_<band>`` cubes, mark the
    primary ``PRUNED = T``, ``NFRAMEHD = 0``.  EXPOSURES and EXPTRACE stay (``WAVE-k``: wavelength, xs, ys)."""

    from astropy.io import fits

    path = Path(path)
    with fits.open(path) as h:
        if h[0].header.get("PRUNED", False):
            return 0
        names = [x.name for x in h]
        n = 0
        if "EXPOSURES" in names:
            n = sum(len([p for p in json.loads(c) if p != "WAVE"]) for c in h["EXPOSURES"].data["cards"])
        keep = [x.copy() for x in h if not x.name.startswith("ALIGN_")]
        n += len(h) - len(keep)
        keep[0].header["PRUNED"] = (True, "per-exposure planes removed (no line candidate)")
        keep[0].header["NFRAMEHD"] = 0
        keep[0].header["SIDECAR"] = ""
        tmp = path.with_suffix(".pruning.fits")
        fits.HDUList(keep).writeto(tmp, overwrite=True)
    os.replace(tmp, path)
    sidecar_path(path).unlink(missing_ok=True)
    return n


# ------------------------------------------------------------------------------------------------------------ reader
class _Columns:
    def __init__(self, names, units):
        self.names, self.units = list(names), list(units)


class ExposureHDU:
    """One exposure extension of a v2 product, built from the sidecar on demand: ``.name``, ``.header``, ``.data``
    (copies; a structured array for ``WAVE-k``, with ``.columns.names``).  :meth:`copy` gives the
    astropy HDU (identical to the v1 extension)."""

    def __init__(self, name, data, header_fn, units=None):
        self.name, self.data, self._header_fn = name, data, header_fn
        self.columns = _Columns(data.dtype.names, units) if data.dtype.names else None
        self._hdr = None

    @property
    def header(self):
        if self._hdr is None:
            self._hdr = self._header_fn()
        return self._hdr

    @property
    def shape(self):
        return self.data.shape

    def copy(self):
        from astropy.io import fits

        hdr = self.header.copy()
        if self.columns is not None:
            cols = [fits.Column(n, "D", unit=u, array=np.array(self.data[n], np.float64))
                    for n, u in zip(self.columns.names, self.columns.units)]
            out = fits.BinTableHDU.from_columns(cols, name=self.name)
            for card in hdr.cards:
                out.header.append(card, bottom=True)
            return out
        hdr.insert(0, ("EXTNAME", self.name, "extension name"))
        return fits.ImageHDU(data=np.array(self.data), header=hdr)


class _V2:
    """Exposure access of an open v2 coadd file (attached to its HDUList as ``_rxyz_v2``)."""

    def __init__(self, h):
        self.h = h
        hdr = h[0].header
        self.side_name = str(hdr.get("SIDECAR", "") or "")
        fn = h.filename()
        self.dir = Path(fn).parent if fn else Path(".")
        self.side = None
        self.planes = {}
        self._cards = {}
        self._headers = {}
        self._trace = None
        self._has_side = None
        try:
            e = h["EXPOSURES"].data
            self.rows = {int(k): (int(c), int(n), int(y), i) for i, (k, c, n, y) in
                         enumerate(zip(e["k"], e["col0"], e["ncol"], e["ny"]))}
            self._card_str = e["cards"]
        except KeyError:
            self.rows, self._card_str = {}, []

    def cards(self, k):
        if k not in self._cards:
            self._cards[k] = json.loads(self._card_str[self.rows[k][3]])
        return self._cards[k]

    def trace(self):
        if self._trace is None:
            t = self.h["EXPTRACE"].data
            self._trace = {c: np.asarray(t[c]) for c in ("wavelength", "xs", "ys", "dq_core")}
        return self._trace

    def has_sidecar(self) -> bool:
        if self._has_side is None:
            self._has_side = bool(self.side_name) and (self.dir / self.side_name).exists()
        return self._has_side

    def plane(self, name):
        if name not in self.planes:
            from astropy.io import fits

            if self.side is None:
                if not self.side_name:
                    raise KeyError(name)
                self.side = fits.open(self.dir / self.side_name, memmap=True, lazy_load_hdus=True)
            x = self.side[name]
            self.planes[name] = (np.asarray(x.data), x.header)
        return self.planes[name]

    def has(self, name: str, k: int) -> bool:
        if k not in self.rows:
            return False
        cards = self.cards(k)
        if name not in cards:
            return False
        return name == "WAVE" or self.has_sidecar()

    def header(self, name: str, k: int):
        key = (name, k)
        if key not in self._headers:
            self._headers[key] = _header([c for c in self.cards(k)[name] if c[0] != "_COMPUTED"])
        return self._headers[key]

    def hdu(self, name: str, k: int) -> "ExposureHDU":
        if not self.has(name, k):
            raise KeyError(f"{name}-{k}")
        c0, ncol, ny, _ = self.rows[k]
        s = slice(c0, c0 + ncol)
        if name == "WAVE":
            if self.has_sidecar():
                w, wh = self.plane("WAVE")
                n = w.shape[0]
                names = [wh[f"WCOL{i}"] for i in range(1, n + 1)]
                units = [wh.get(f"WUNIT{i}") or None for i in range(1, n + 1)]
                data = np.rec.fromarrays([w[i, s] for i in range(n)], names=names)
            else:                                   # pruned: the trace columns kept in the coadd file
                t = self.trace()
                names, units = ["wavelength", "xs", "ys"], ["um", None, None]
                data = np.rec.fromarrays([t[c][s] for c in names], names=names)
            return ExposureHDU(f"WAVE-{k}", data, lambda: self.header(name, k), units)
        if name == "DECONTAM2D" and self.cards(k)[name][:1] == [["_COMPUTED", True, ""]]:
            data = _decontam(self.plane("SPEC2D")[0][:ny, s], self.plane("CONTAM2D")[0][:ny, s])
        else:
            data = self.plane(name)[0][:ny, s].copy()
        return ExposureHDU(f"{name}-{k}", data, lambda: self.header(name, k))

    def close(self):
        if self.side is not None:
            self.side.close()
            self.side = None
        self.planes.clear()


def _v2(h):
    """The v2 exposure accessor of an open 2-D product, or None for v1."""

    st = h.__dict__.get("_rxyz_v2")
    if st is None and (make := h.__dict__.get("_rxyz_v2_factory")) is not None:      # a run-store product
        st = h.__dict__["_rxyz_v2"] = make(h)
    if st is None:
        if int(h[0].header.get("PRODVER", 1)) < 2:
            h.__dict__["_rxyz_v2"] = False
            return None
        st = h.__dict__["_rxyz_v2"] = _V2(h)
    return st or None


try:
    from astropy.io import fits as _fits

    class Spec2DList(_fits.HDUList):
        """An HDUList of a v1 or v2 2-D product; on v2, ``<PLANE>-<k>`` names resolve to the sidecar."""

        def __getitem__(self, key):
            if isinstance(key, str):
                m = EXPOSURE_HDU.match(key.upper())
                if m and (st := _v2(self)) is not None:
                    return st.hdu(m.group(1), int(m.group(2)))
            return super().__getitem__(key)

        def __contains__(self, item):
            if isinstance(item, str):
                m = EXPOSURE_HDU.match(item.upper())
                if m and (st := _v2(self)) is not None:
                    return st.has(m.group(1), int(m.group(2)))
            return super().__contains__(item)

        def close(self, *args, **kwargs):
            st = self.__dict__.get("_rxyz_v2")
            if st:
                st.close()
            return super().close(*args, **kwargs)
except ImportError:  # pragma: no cover
    Spec2DList = None


def open_2d(path, **kwargs):
    """Open a 2-D product of either format (memory-mapped, lazily loaded; ``fits.open`` keyword arguments)."""

    if not os.path.exists(path):              # run store (grism.extraction.storage: zarr) of the file's directory
        from .store import source_id_of, store_for_2d

        st, sid = store_for_2d(path), source_id_of(path)
        if st is not None and sid is not None and sid in st:
            return st.open(sid)
    kwargs.setdefault("memmap", True)
    kwargs.setdefault("lazy_load_hdus", True)
    return Spec2DList.fromfile(path, **kwargs)


def front_names(h) -> list[str]:
    """Names of a 2-D product's extensions before the exposure / per-roll part (primary, coadds, STATS, direct
    cut-outs), read in file order.  Use it to test for an optional extension: on a lazily opened file, looking up a
    name that is absent reads every header to the end of the file (hundreds in a v1 product)."""

    names = h.__dict__.get("_rxyz_front")
    if names is None:
        names = []
        i = 0
        while True:
            try:
                x = _fits.HDUList.__getitem__(h, i)
            except IndexError:
                break
            if EXPOSURE_HDU.match(x.name) or x.name in ("EXPOSURES", "EXPTRACE") or "-ROLL" in x.name:
                break
            names.append(x.name)
            i += 1
        h.__dict__["_rxyz_front"] = names
    return names


def exposure_header(h, k: int, plane: str = "WAVE"):
    """Header of exposure extension ``<plane>-<k>`` without reading its data (v2), or None."""

    st = _v2(h)
    if st is not None:
        return st.header(plane, k) if k in st.rows and plane in st.cards(k) else None
    try:
        return h[f"{plane}-{int(k)}"].header
    except (KeyError, IndexError):
        return None


def exposure_trace(h, k: int, half_rows: int = EXPCORE):
    """``{wavelength, xs, ys, dq_core}`` of exposure ``k`` (``dq_core``: OR of DQ2D-k over the central
    +-``half_rows`` rows, None without DQ2D-k), or None.  v2 reads only the coadd file (``half_rows = EXPCORE``)."""

    st = _v2(h)
    if st is not None and k in st.rows and (half_rows == EXPCORE or not st.has("DQ2D", k)):
        c0, ncol, _, _ = st.rows[k]
        t = st.trace()
        s = slice(c0, c0 + ncol)
        return {"wavelength": t["wavelength"][s], "xs": t["xs"][s], "ys": t["ys"][s],
                "dq_core": t["dq_core"][s] if "DQ2D" in st.cards(k) else None}
    try:
        w = h[f"WAVE-{int(k)}"].data
    except (KeyError, IndexError):
        return None
    core = None
    try:
        dq = np.asarray(h[f"DQ2D-{int(k)}"].data).astype(np.int64)
        mid = dq.shape[0] // 2
        core = np.bitwise_or.reduce(dq[max(mid - half_rows, 0):mid + half_rows + 1], axis=0)
    except (KeyError, IndexError):
        pass
    names = w.columns.names
    return {"wavelength": np.asarray(w["wavelength"]), "xs": np.asarray(w["xs"]) if "xs" in names else None,
            "ys": np.asarray(w["ys"]) if "ys" in names else None, "dq_core": core}


def to_v1(path):
    """A v2 product rebuilt as the v1 HDUList (META_FIRST order); for checks and for tools that need one file."""

    from astropy.io import fits

    h = open_2d(path)
    st = _v2(h)
    if st is None:
        return h
    front, roll = [], []
    for x in h:
        if x.name in ("EXPOSURES", "EXPTRACE"):
            continue
        (roll if "-ROLL" in x.name else front).append(x.copy())
    prim = front[0]
    for key in ("PRODVER", "EXPCORE", "SIDECAR"):
        prim.header.remove(key, ignore_missing=True)
    small, rest = [], []
    for k in sorted(st.rows):
        for name in st.cards(k):
            if st.has(name, k):
                (small if name in ("WAVE", "DQ2D") else rest).append(st.hdu(name, k).copy())
    small.sort(key=lambda x: (x.name.split("-")[0] != "WAVE", int(x.name.rsplit("-", 1)[1])))
    out = fits.HDUList([*front, *small, *roll, *rest])
    h.close()
    return out

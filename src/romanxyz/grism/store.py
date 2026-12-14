"""Chunked run stores for the per-source grism products: Zarr for the 2-D products, Parquet for the 1-D spectra.

The per-source FITS layout (``spec_2d_*_comb.fits`` + ``*_exp.fits``, ``spec_1d_*.dat``) costs one or two files per
source and, at survey density, millions of small files on a shared disk.  With ``grism.extraction.storage: zarr``
the run writes instead

* ``extract2d/spec2d.zarr`` -- one Zarr (v3) store per group.  ``blocks/<name>/`` is one block of sources written by
  one worker in one go (no locking: workers never share a block; a block is written under a temporary name and renamed
  when complete).  Each block holds, per part (``c`` = the coadd file of format v2: primary, coadd planes, ``STATS``,
  direct cut-outs, ``EXPOSURES``, ``EXPTRACE``, per-roll coadds; ``e`` = the per-exposure planes, the v2 sidecar,
  optional per source), the images concatenated by dtype (``c_float32``, ``e_float16``, ...) as 1-D arrays, sharded
  into one file per array with ~1 MB inner chunks (zstd + byte shuffle), the tables as FITS bytes (``c_tables``) and a
  JSON index (``meta``).  ``index.parquet`` maps ``ID -> block`` (rebuilt from the blocks' ``ids`` when stale).
* ``extract1d/spec1d.parquet/part-*.parquet`` -- one Parquet file per extract1d chunk (a partitioned dataset): one row
  per source, the spectrum columns as lists, plus the product's comment lines.

Readers do not change: :func:`romanxyz.grism.spec2d.open_2d` and :func:`romanxyz.grism.extract1d.read_1d_spectrum`
take the legacy per-source path and fall back to the store of its directory when the file does not exist
(:func:`exists_2d`, :func:`list_2d`, :func:`list_1d` list both).  :func:`export_objects` writes the legacy per-source
files (format v2 FITS + ``.dat``) for chosen sources -- the public per-object products, the portal's listed sources.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .spec2d import _V2

STORE_2D = "spec2d.zarr"
STORE_1D = "spec1d.parquet"
FORMAT = "romanxyz-spec2d-zarr"
INNER_CHUNK_BYTES = 1 << 20
#: per-exposure float planes that may be stored as float16 (``frame_plane_dtype: float16``); the inverse variance and
#: covariances keep float32 (their dynamic range does not fit float16), as do the WAVE table and DQ
FLOAT16_PLANES = ("SPEC2D", "LINE2D", "CONTAM2D", "CONTAMERR2D", "DECONTAM2D")
F16_MAX = 6.0e4
#: ``frame_plane_dtype: quantized``: these per-exposure planes are stored as int32 multiples of sigma / Q, with sigma =
#: WHT2D^-1/2 of the same pixel (WHT2D stored exactly): every pixel within 0.5 sigma / Q of the float32 value, whatever
#: its brightness (float16 rounds in proportion to the value: 0.2-0.4 sigma on bright SPEC2D / CONTAM2D pixels).
#: Pixels without a weight (or beyond int32) are kept exactly as float32 exceptions.
QUANT_PLANES = ("SPEC2D", "LINE2D", "CONTAM2D", "CONTAMERR2D", "DECONTAM2D")
QUANT_SENTINEL = np.iinfo(np.int32).min
_ID = re.compile(r"_ID(\d+)_")


def _codecs(dtype, typesize: int | None = None):
    """zstd (level 3) with byte shuffle; ``typesize`` 4 for the coadd FITS streams (float32 images, 2880-byte aligned)."""
    from zarr.codecs import BloscCodec

    size = int(typesize or np.dtype(dtype).itemsize)
    return [BloscCodec(cname="zstd", clevel=3, shuffle="shuffle" if size > 1 else "noshuffle", typesize=size)]


def _structural(key: str) -> bool:
    from .spec2d import _STRUCTURAL

    return bool(_STRUCTURAL.match(key))


# ------------------------------------------------------------------------------------------------------------ writer
class BlockWriter:
    """Collects the 2-D products of a worker's sources and writes them as one block (:meth:`flush`)."""

    def __init__(self, store_dir, prefix: str, frame_plane_dtype: str = "float32", max_bytes: float = 512e6,
                 quantize: float = 1000.0, float16_planes=FLOAT16_PLANES):
        self.dir = Path(store_dir)
        self.prefix = str(prefix)
        self.f16 = str(frame_plane_dtype).lower() in ("float16", "f2", "half")
        self.quant = float(quantize) if str(frame_plane_dtype).lower() == "quantized" else 0.0
        self.f16_planes = tuple(float16_planes or ())
        self.max_bytes = float(max_bytes)
        self.n_flush = 0
        self._reset()

    def _reset(self):
        self.meta: dict = {}
        self.arrays: dict[str, list] = {}
        self.sizes: dict[str, int] = {}
        self.ids: list[int] = []
        self.nbytes = 0

    def _put(self, part: str, arr: np.ndarray) -> tuple[str, int]:
        key = f"{part}_{arr.dtype.name}"
        off = self.sizes.get(key, 0)
        flat = np.ascontiguousarray(arr).reshape(-1)
        self.arrays.setdefault(key, []).append(flat)
        self.sizes[key] = off + flat.size
        self.nbytes += flat.nbytes
        return key, off

    def _pack(self, part: str, hdul) -> list[dict]:
        from astropy.io import fits

        out = []
        sigma = None
        if part == "e" and self.quant > 0 and "WHT2D" in [x.name for x in hdul]:
            w = np.asarray(hdul["WHT2D"].data, np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                sigma = np.where(np.isfinite(w) & (w > 0), 1.0 / np.sqrt(w), np.nan)
        for x in hdul:
            if isinstance(x, (fits.BinTableHDU, fits.TableHDU)):
                buf = io.BytesIO()
                fits.HDUList([fits.PrimaryHDU(), x]).writeto(buf)
                key, off = self._put(part, np.frombuffer(buf.getvalue(), np.uint8))
                out.append({"name": x.name, "kind": "table", "arr": key, "off": off, "n": buf.tell()})
                continue
            data = x.data
            cards = [c for c in x.header.cards if not _structural(c.keyword)]
            hdr = fits.Header(cards).tostring()
            ent = {"name": x.name, "kind": "primary" if isinstance(x, fits.PrimaryHDU) else "image", "hdr": hdr}
            if data is not None:
                a = np.asarray(data)
                orig = a.dtype.newbyteorder("=")
                a = a.astype(orig, copy=False)
                if sigma is not None and x.name in QUANT_PLANES and a.dtype.kind == "f" and a.shape == sigma.shape:
                    step = sigma / self.quant
                    with np.errstate(invalid="ignore", over="ignore"):
                        q = np.rint(a / step)
                    bad = ~np.isfinite(q) | (np.abs(q) >= 2 ** 31 - 1)
                    q = np.where(bad, QUANT_SENTINEL, q).astype(np.int32)
                    idx = np.flatnonzero(bad).astype(np.int64)
                    key, off = self._put(part, q)
                    ki, oi = self._put(part, idx)
                    kv, ov = self._put(part, a.reshape(-1)[idx].astype(np.float32))
                    ent.update({"arr": key, "off": off, "shape": list(a.shape), "dtype": orig.str,
                                "quant": self.quant, "exc": [ki, oi, kv, ov, int(idx.size)]})
                    out.append(ent)
                    continue
                if part == "e" and self.f16 and x.name in self.f16_planes and a.dtype.kind == "f":
                    fin = a[np.isfinite(a)]
                    if not fin.size or float(np.abs(fin).max()) < F16_MAX:
                        a = a.astype(np.float16)
                key, off = self._put(part, a)
                ent.update({"arr": key, "off": off, "shape": list(a.shape), "dtype": orig.str})
            out.append(ent)
        return out

    def add(self, source_id, hdul, keep_exposures: bool = True):
        """Add one source's 2-D product (the HDUList extract2d builds, format v1 layout); without ``keep_exposures``
        only the coadd part is kept (the exposure table and traces stay, so the line-search checks still run)."""

        from .spec2d import split_v2

        coadd, side = split_v2(hdul, "", "none")
        if side is None or not keep_exposures:
            coadd[0].header["SIDECAR"] = ("", "no per-exposure planes stored")
        else:
            coadd[0].header["SIDECAR"] = ("(store)", "per-exposure planes in the run store")
        sid = int(source_id)
        buf = io.BytesIO()                   # the coadd part as FITS bytes: readers open it lazily, as a file
        coadd.writeto(buf)
        key, off = self._put("cf", np.frombuffer(buf.getvalue(), np.uint8))
        self.meta[str(sid)] = {"c": {"arr": key, "off": off, "n": buf.tell()},
                               "e": self._pack("e", side) if (side is not None and keep_exposures) else None}
        self.ids.append(sid)
        if self.nbytes >= self.max_bytes:
            self.flush()

    def flush(self) -> str | None:
        """Write the collected sources as one block (temporary name, renamed when complete)."""

        if not self.ids:
            return None
        import zarr
        from zarr.storage import LocalStore

        name = f"{self.prefix}_{self.n_flush:03d}"
        self.n_flush += 1
        blocks = self.dir / "blocks"
        blocks.mkdir(parents=True, exist_ok=True)
        tmp, final = blocks / f".tmp_{name}_{os.getpid()}", blocks / name
        g = zarr.open_group(store=LocalStore(str(tmp)), mode="w", zarr_format=3)
        for key, parts in self.arrays.items():
            a = np.concatenate(parts)
            if a.size == 0:                          # e.g. no quantization exceptions in this block
                continue
            inner = max(1, min(a.size, INNER_CHUNK_BYTES // a.dtype.itemsize))
            shard = -(-a.size // inner) * inner          # one shard (file) per array: a whole number of inner chunks
            z = g.create_array(key, shape=a.shape, dtype=a.dtype, chunks=(inner,), shards=(shard,),
                               compressors=_codecs(a.dtype, 4 if key.startswith("cf_") else None), fill_value=0)
            z[:] = a
        meta = np.frombuffer(json.dumps(self.meta, separators=(",", ":")).encode(), np.uint8)
        z = g.create_array("meta", shape=meta.shape, dtype=meta.dtype, chunks=meta.shape, compressors=_codecs(meta.dtype))
        z[:] = meta
        ids = np.asarray(self.ids, np.int64)
        z = g.create_array("ids", shape=ids.shape, dtype=ids.dtype, chunks=ids.shape, compressors=None)
        z[:] = ids
        if final.exists():
            import shutil

            shutil.rmtree(final)
        os.replace(tmp, final)
        self._reset()
        return name


def init_store(store_dir, target: str):
    """Create (or keep) a 2-D store; ``target`` names the legacy files (``spec_2d_<target>_GRISM_ID<id>_comb.fits``)."""

    import zarr
    from zarr.storage import LocalStore

    store_dir = Path(store_dir)
    if not (store_dir / "zarr.json").exists():
        g = zarr.open_group(store=LocalStore(str(store_dir)), mode="a", zarr_format=3)
        g.attrs.update({"format": FORMAT, "version": 1, "target": str(target), "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
    (store_dir / "blocks").mkdir(parents=True, exist_ok=True)
    return store_dir


def write_index(store_dir) -> int:
    """``index.parquet``: ``ID -> block`` from every complete block (the later block wins for a source written twice)."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    store_dir = Path(store_dir)
    ids, blocks = _scan_blocks(store_dir)
    tmp = store_dir / ".index.parquet.tmp"
    pq.write_table(pa.table({"ID": pa.array(ids, pa.int64()), "block": pa.array(blocks, pa.string())}), tmp)
    os.replace(tmp, store_dir / "index.parquet")
    return len(ids)


def _scan_blocks(store_dir: Path):
    import zarr
    from zarr.storage import LocalStore

    latest: dict[int, str] = {}
    bdir = store_dir / "blocks"
    names = sorted((p.name for p in bdir.iterdir() if p.is_dir() and not p.name.startswith(".")),
                   key=lambda n: ((bdir / n).stat().st_mtime, n)) if bdir.is_dir() else []
    for name in names:
        ids = zarr.open_array(store=LocalStore(str(bdir / name / "ids")), mode="r")[:]
        for i in np.asarray(ids, np.int64):
            latest[int(i)] = name
    order = sorted(latest)
    return order, [latest[i] for i in order]


# ------------------------------------------------------------------------------------------------------------ reader
class Store2D:
    """Read access to a 2-D store (one per process and path: :func:`store_2d`)."""

    def __init__(self, store_dir):
        self.dir = Path(store_dir)
        import zarr
        from zarr.storage import LocalStore

        self.attrs = dict(zarr.open_group(store=LocalStore(str(self.dir)), mode="r").attrs)
        self.target = str(self.attrs.get("target", ""))
        self._index = None
        self._index_mtime = None
        self._blocks: OrderedDict = OrderedDict()

    # index ---------------------------------------------------------------------------------
    def index(self) -> dict[int, str]:
        idx = self.dir / "index.parquet"
        bdir = self.dir / "blocks"
        stale = not idx.exists() or (bdir.is_dir() and bdir.stat().st_mtime > idx.stat().st_mtime)
        key = (idx.stat().st_mtime if idx.exists() else None, bdir.stat().st_mtime if bdir.is_dir() else None)
        if self._index is None or key != self._index_mtime:
            if stale:
                ids, blocks = _scan_blocks(self.dir)
            else:
                import pyarrow.parquet as pq

                t = pq.read_table(idx)
                ids, blocks = t.column("ID").to_pylist(), t.column("block").to_pylist()
            self._index = dict(zip((int(i) for i in ids), blocks))
            self._index_mtime = key
        return self._index

    def ids(self) -> list[int]:
        """The stored sources in block order (readers that walk them in this order decode each block once)."""
        idx = self.index()
        return sorted(idx, key=lambda i: (idx[i], i))

    def path_of(self, source_id) -> Path:
        """The legacy coadd-file path of a source (the name readers and catalogues use)."""

        return self.dir.parent / f"spec_2d_{self.target}_GRISM_ID{int(source_id)}_comb.fits"

    def __contains__(self, source_id) -> bool:
        return int(source_id) in self.index()

    # blocks --------------------------------------------------------------------------------
    def _block(self, name: str):
        if name in self._blocks:
            self._blocks.move_to_end(name)
            return self._blocks[name]
        import zarr
        from zarr.storage import LocalStore

        g = zarr.open_group(store=LocalStore(str(self.dir / "blocks" / name)), mode="r")
        meta = json.loads(bytes(np.asarray(g["meta"][:], np.uint8)).decode())
        blk = {"g": g, "meta": meta, "arrays": {}}
        self._blocks[name] = blk
        while len(self._blocks) > 8:
            self._blocks.popitem(last=False)
        return blk

    def _array(self, blk, key):
        if key not in blk["arrays"]:
            blk["arrays"][key] = blk["g"][key]
        return blk["arrays"][key]

    def _ranges(self, blk, entries) -> dict:
        """One read per array of a source's (contiguous) entries: ``{array: (first offset, values)}``."""

        span: dict = {}

        def add(arr, off, n):
            lo, hi = span.get(arr, (off, off + n))
            span[arr] = (min(lo, off), max(hi, off + n))

        for e in entries:
            if "arr" in e:
                add(e["arr"], e["off"], e["n"] if e["kind"] == "table" else (int(np.prod(e["shape"])) if e["shape"] else 1))
            if e.get("exc") and e["exc"][4]:
                ki, oi, kv, ov, n = e["exc"]
                add(ki, oi, n)
                add(kv, ov, n)
        return {k: (lo, np.asarray(self._array(blk, k)[lo:hi])) for k, (lo, hi) in span.items()}

    def _hdus(self, blk, entries, only=None):
        from astropy.io import fits

        if only is not None:
            need = set(only) | ({"WHT2D"} if any(e.get("quant") for e in entries if e["name"] in only) else set())
            entries = [e for e in entries if e["name"] in need]
        got = self._ranges(blk, entries)

        def values(e, n, arr=None, off=None):
            lo, a = got[arr or e["arr"]]
            o = e["off"] if off is None else off
            return a[o - lo:o - lo + n]

        sigma = None
        for e in entries:
            if e["name"] == "WHT2D" and "arr" in e:
                w = values(e, int(np.prod(e["shape"]))).reshape(e["shape"]).astype(np.float64)
                with np.errstate(divide="ignore", invalid="ignore"):
                    sigma = np.where(np.isfinite(w) & (w > 0), 1.0 / np.sqrt(w), np.nan)

        out = []
        for e in entries:
            if e["kind"] == "table":
                raw = values(e, e["n"])
                with fits.open(io.BytesIO(np.asarray(raw, np.uint8).tobytes())) as h:
                    t = h[1]
                    out.append(fits.BinTableHDU(data=t.data.copy(), header=t.header.copy(), name=e["name"]))
                continue
            hdr = fits.Header.fromstring(e["hdr"])
            data = None
            if "arr" in e:
                n = int(np.prod(e["shape"])) if e["shape"] else 1
                data = values(e, n).reshape(e["shape"])
                if e.get("quant"):                   # int32 multiples of sigma / Q, exceptions exact
                    with np.errstate(invalid="ignore"):
                        data = (data.astype(np.float64) * (sigma / float(e["quant"]))).astype(np.float32)
                    ki, oi, kv, ov, ne = e["exc"]
                    if ne:
                        flat = data.reshape(-1)
                        flat[values(e, ne, ki, oi)] = values(e, ne, kv, ov)
                data = data.astype(np.dtype(e["dtype"]).newbyteorder("="), copy=False)
            if e["kind"] == "primary":
                out.append(fits.PrimaryHDU(data=data, header=hdr))
            else:
                out.append(fits.ImageHDU(data=data, header=hdr, name=e["name"]))
        return out

    def entry(self, source_id):
        name = self.index().get(int(source_id))
        if name is None:
            raise FileNotFoundError(f"ID {source_id} not in {self.dir}")
        blk = self._block(name)
        return blk, blk["meta"][str(int(source_id))]

    def has_exposures(self, source_id) -> bool:
        _, ent = self.entry(source_id)
        return ent.get("e") is not None

    def open(self, source_id):
        """The source's 2-D product as a :class:`~romanxyz.grism.spec2d.Spec2DList` (format v2: exposure planes,
        when stored, served from the store on demand)."""

        from .spec2d import Spec2DList, _V2

        blk, ent = self.entry(source_id)
        c = ent["c"]
        raw = np.asarray(self._array(blk, c["arr"])[c["off"]:c["off"] + c["n"]], np.uint8)
        h = Spec2DList.fromfile(io.BytesIO(raw.tobytes()), lazy_load_hdus=True)
        side = None
        if ent.get("e") is not None:             # the per-exposure planes: read when first asked for
            side = {e["name"]: (lambda name, _b=blk, _e=ent["e"]: next(x for x in self._hdus(_b, _e, only={name}) if x.name == name))
                    for e in ent["e"] if e["kind"] != "primary"}
        h.__dict__["_rxyz_v2_factory"] = lambda hh, _s=side: _V2Store(hh, _s)     # built when first needed
        h.__dict__["_rxyz_path"] = str(self.path_of(source_id))
        return h


class _V2Store(_V2):
    """The v2 exposure accessor with the per-exposure planes from the store (``side``: name -> HDU, or None)."""

    def __init__(self, h, side):
        super().__init__(h)
        self.side_planes = side
        self.side_name = "(store)" if side is not None else ""
        self._has_side = side is not None

    def plane(self, name):
        if name not in self.planes:
            if not self.side_planes or name not in self.side_planes:
                raise KeyError(name)
            x = self.side_planes[name](name)
            self.planes[name] = (np.asarray(x.data), x.header)
        return self.planes[name]


_STORES: dict = {}


def store_2d(store_dir) -> Store2D | None:
    """The (cached) reader of a 2-D store, or None when there is none."""

    store_dir = Path(store_dir)
    key = str(store_dir)
    st = _STORES.get(key)
    if st is None:
        if not (store_dir / "zarr.json").exists():
            return None
        st = _STORES[key] = Store2D(store_dir)
    return st


def source_id_of(path) -> int | None:
    m = _ID.search(Path(path).name)
    return int(m.group(1)) if m else None


def store_for_2d(path) -> Store2D | None:
    return store_2d(Path(path).parent / STORE_2D)


def exists_2d(path) -> bool:
    """A 2-D product exists as a file or in the store of its directory."""

    path = Path(path)
    if path.exists():
        return True
    st = store_for_2d(path)
    sid = source_id_of(path)
    return st is not None and sid is not None and sid in st


def list_2d(extract2d_dir, pattern: str = "spec_2d_*_comb.fits") -> list[Path]:
    """Every 2-D product of a directory (legacy paths): the files sorted by name, then the store's other sources in
    block order."""

    import fnmatch

    d = Path(extract2d_dir)
    files = {p.name: p for p in d.glob(pattern)}
    out = [files[k] for k in sorted(files)]
    st = store_2d(d / STORE_2D)
    if st is not None:
        out += [p for p in (st.path_of(sid) for sid in st.ids()) if p.name not in files and fnmatch.fnmatch(p.name, pattern)]
    return out


# ------------------------------------------------------------------------------------------------------------ 1-D
def write_1d_part(out_dir, part_name: str, tables: dict) -> Path | None:
    """One Parquet file of 1-D spectra (``{legacy .dat name: astropy Table}``): one row per source, a list column per
    spectrum column, ``comments`` (the product's header lines) and ``file`` (the legacy name)."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    if not tables:
        return None
    out_dir = Path(out_dir) / STORE_1D
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(next(iter(tables.values())).colnames)
    cols = {"ID": [], "file": [], "comments": []}
    cols.update({n: [] for n in names})
    for fname, t in tables.items():
        cols["ID"].append(source_id_of(fname) or -1)
        cols["file"].append(fname)
        cols["comments"].append(list(t.meta.get("comments", [])))
        for n in names:
            cols[n].append(np.asarray(t[n], np.float64))
    arrays = {"ID": pa.array(cols["ID"], pa.int64()), "file": pa.array(cols["file"]),
              "comments": pa.array(cols["comments"], pa.list_(pa.string()))}
    for n in names:
        arrays[n] = pa.array(cols[n], pa.list_(pa.float64()))
    table = pa.table(arrays)
    path = out_dir / f"part-{part_name}.parquet"
    tmp = out_dir / f".{path.name}.tmp"
    pq.write_table(table, tmp, compression="zstd", row_group_size=64)
    os.replace(tmp, path)
    return path


class Store1D:
    def __init__(self, ds_dir):
        self.dir = Path(ds_dir)
        self._map = None
        self._key = None
        self._parts: OrderedDict = OrderedDict()

    def _scan(self):
        key = self.dir.stat().st_mtime
        if self._map is None or key != self._key:
            import pyarrow.parquet as pq

            m = {}
            for p in sorted(self.dir.glob("part-*.parquet"), key=lambda q: (q.stat().st_mtime, q.name)):
                for i, f in enumerate(pq.read_table(p, columns=["file"]).column("file").to_pylist()):
                    m[f] = (p, i)
            self._map, self._key = m, key
        return self._map

    def names(self) -> list[str]:
        """Stored spectra in part / row order."""
        m = self._scan()
        return sorted(m, key=lambda n: (str(m[n][0]), m[n][1]))

    def __contains__(self, name) -> bool:
        return str(name) in self._scan()

    def read(self, name: str):
        from astropy.table import Table

        loc = self._scan().get(str(name))
        if loc is None:
            raise FileNotFoundError(name)
        p, i = loc
        if p not in self._parts:
            import pyarrow.parquet as pq

            self._parts[p] = pq.read_table(p)
            while len(self._parts) > 2:
                self._parts.popitem(last=False)
        else:
            self._parts.move_to_end(p)
        t = self._parts[p]
        cols = [c for c in t.column_names if c not in ("ID", "file", "comments")]
        out = Table({c: np.asarray(t.column(c)[i].as_py(), float) for c in cols})
        out.meta["comments"] = t.column("comments")[i].as_py()
        return out


_STORES_1D: dict = {}


def store_1d(directory) -> Store1D | None:
    d = Path(directory) / STORE_1D
    st = _STORES_1D.get(str(d))
    if st is None:
        if not d.is_dir():
            return None
        st = _STORES_1D[str(d)] = Store1D(d)
    return st


def exists_1d(path) -> bool:
    path = Path(path)
    if path.exists():
        return True
    st = store_1d(path.parent)
    return st is not None and path.name in st


def list_1d(extract1d_dir, pattern: str = "spec_1d_*.dat") -> list[Path]:
    import fnmatch

    d = Path(extract1d_dir)
    files = {p.name: p for p in d.glob(pattern)}
    out = [files[k] for k in sorted(files)]
    st = store_1d(d)
    if st is not None:                       # files first, then the dataset's spectra in part order
        out += [d / n for n in st.names() if n not in files and fnmatch.fnmatch(n, pattern)]
    return out


# ------------------------------------------------------------------------------------------------------------ export
def export_objects(group_dir, ids=None, out_dir=None, compression: str = "GZIP_2", overwrite: bool = False,
                   version: int = 2) -> dict:
    """Write the legacy per-object files from the run stores: ``spec_2d_*_comb.fits`` and ``spec_1d_*.dat``, into
    ``out_dir`` (default: the run's own extract2d / extract1d folders, where readers then find them first).
    ``version`` 2: the coadd file + ``_exp.fits`` sidecar when the exposures were kept; 1: one file with every
    ``<PLANE>-<k>`` (what RomanXYZ_portal reads; without kept exposures only ``WAVE-k``, the trace).  ``ids``: the
    sources (default all; e.g. the portal's listed sources).  float16-stored planes are written as float32.
    Returns counts."""

    from astropy.io import ascii, fits

    from .spec2d import _v2, PRODVER, sidecar_path, write_atomic

    g = Path(group_dir)
    d2, d1 = g / "grism" / "extract2d", g / "grism" / "extract1d"
    o2 = Path(out_dir) / "extract2d" if out_dir else d2
    o1 = Path(out_dir) / "extract1d" if out_dir else d1
    o2.mkdir(parents=True, exist_ok=True)
    o1.mkdir(parents=True, exist_ok=True)
    s2, s1 = store_2d(d2 / STORE_2D), store_1d(d1)
    want = None if ids is None else {int(i) for i in ids}
    n2 = n1 = 0
    if s2 is not None:
        for sid in s2.ids():
            if want is not None and sid not in want:
                continue
            out = o2 / s2.path_of(sid).name
            if out.exists() and not overwrite:
                continue
            if int(version) < 2:
                write_atomic(_to_v1_from(s2.open(sid)), out)
                n2 += 1
                continue
            h = s2.open(sid)
            st = _v2(h)
            coadd = fits.HDUList(list(h))
            side_name = sidecar_path(out).name
            if st._has_side:
                side = fits.HDUList([fits.PrimaryHDU()])
                side[0].header["PRODVER"] = PRODVER
                side[0].header["NEXP"] = (len(st.rows), "exposures")
                for name in [n for n in st.side_planes if n != "PRIMARY"]:
                    arr, hdr = st.plane(name)
                    arr = np.asarray(arr)
                    if arr.dtype == np.float16:
                        arr = arr.astype(np.float32)
                    x = fits.CompImageHDU(arr, name=name, compression_type=compression, quantize_level=0.0,
                                          tile_shape=(arr.shape[0], min(arr.shape[1], 8192))) \
                        if compression and compression.lower() != "none" else fits.ImageHDU(arr, name=name)
                    for c in hdr.cards:
                        if not _structural(c.keyword) and c.keyword not in x.header:
                            x.header.append(c)
                    side.append(x)
                write_atomic(side, sidecar_path(out))
                coadd[0].header["SIDECAR"] = (side_name, "per-exposure planes")
            else:
                coadd[0].header["SIDECAR"] = ("", "no per-exposure sidecar")
            write_atomic(coadd, out)
            n2 += 1
    if s1 is not None:
        for name in s1.names():
            sid = source_id_of(name)
            if want is not None and sid not in want:
                continue
            out = o1 / name
            if out.exists() and not overwrite:
                continue
            ascii.write(s1.read(name), out, format="commented_header", overwrite=True)
            n1 += 1
    return {"spec2d": n2, "spec1d": n1}


# ------------------------------------------------------------------------------------------------------------ staging
def stage_for_line_search(extract2d_dir, extract1d_dir, stage_root) -> tuple[Path, Path]:
    """Copy what the line search reads to a fast disk (``line_search_quality.stage_dir``), one sequential pass instead
    of many workers' random reads on a shared disk: the 1-D spectra (Parquet dataset or ``.dat`` files) and the 2-D
    coadd parts (the store without its per-exposure arrays ``e_*``, or the ``*_comb.fits`` files without sidecars).
    Returns the staged ``(extract2d, extract1d)`` folders (remove ``stage_root`` afterwards)."""

    import shutil

    stage_root = Path(stage_root)
    d2, d1 = stage_root / "extract2d", stage_root / "extract1d"
    for d in (d2, d1):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    src1, src2 = Path(extract1d_dir), Path(extract2d_dir)
    if (src1 / STORE_1D).is_dir():
        shutil.copytree(src1 / STORE_1D, d1 / STORE_1D)
    for p in sorted(src1.glob("spec_1d_*.dat")):
        shutil.copyfile(p, d1 / p.name)
    if (src2 / STORE_2D).is_dir():
        shutil.copytree(src2 / STORE_2D, d2 / STORE_2D, ignore=lambda d, names: [n for n in names if n.startswith("e_")])
    for p in sorted(src2.glob("spec_2d_*_comb.fits")):
        shutil.copyfile(p, d2 / p.name)
    return d2, d1


def _to_v1_from(h):
    """``spec2d.to_v1`` of an already open (store) product."""

    from astropy.io import fits

    from .spec2d import _v2

    st = _v2(h)
    front, roll = [], []
    for x in h:
        if x.name in ("EXPOSURES", "EXPTRACE"):
            continue
        (roll if "-ROLL" in x.name else front).append(x.copy())
    for key in ("PRODVER", "EXPCORE", "SIDECAR"):
        front[0].header.remove(key, ignore_missing=True)
    small, rest = [], []
    for k in sorted(st.rows):
        for name in st.cards(k):
            if st.has(name, k):
                (small if name in ("WAVE", "DQ2D") else rest).append(st.hdu(name, k).copy())
    small.sort(key=lambda x: (x.name.split("-")[0] != "WAVE", int(x.name.rsplit("-", 1)[1])))
    return fits.HDUList([*front, *small, *roll, *rest])


def compact(store_dir) -> dict:
    """Drop superseded sources (re-extracted into a later block, e.g. by the frame-planes step): a block with no
    live source is deleted, one with some is rewritten with its live sources only (raw copies, no re-encoding of the
    values).  Returns counts; rewrites ``index.parquet``."""

    import shutil

    import zarr
    from zarr.storage import LocalStore

    store_dir = Path(store_dir)
    ids, blocks = _scan_blocks(store_dir)
    live = dict(zip(ids, blocks))
    bdir = store_dir / "blocks"
    n_del = n_rew = 0
    for name in sorted(p.name for p in bdir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        g = zarr.open_group(store=LocalStore(str(bdir / name)), mode="r")
        bids = [int(i) for i in np.asarray(g["ids"][:])]
        keep = [i for i in bids if live.get(i) == name]
        if len(keep) == len(bids):
            continue
        if not keep:
            shutil.rmtree(bdir / name)
            n_del += 1
            continue
        meta = json.loads(bytes(np.asarray(g["meta"][:], np.uint8)).decode())
        data = {k: np.asarray(g[k][:]) for k in g.array_keys() if k not in ("meta", "ids")}
        w = BlockWriter(store_dir, f"{name}_c", max_bytes=float("inf"))
        for sid in keep:
            ent = json.loads(json.dumps(meta[str(sid)]))

            def move(arr, off, n):
                return w._put(arr.rsplit("_", 1)[0], data[arr][off:off + n])

            c = ent["c"]
            c["arr"], c["off"] = move(c["arr"], c["off"], c["n"])
            for e in ent.get("e") or []:
                if "arr" in e:
                    n = e["n"] if e["kind"] == "table" else (int(np.prod(e["shape"])) if e["shape"] else 1)
                    e["arr"], e["off"] = move(e["arr"], e["off"], n)
                if e.get("exc") and e["exc"][4]:
                    ki, oi, kv, ov, n = e["exc"]
                    e["exc"][0], e["exc"][1] = move(ki, oi, n)
                    e["exc"][2], e["exc"][3] = move(kv, ov, n)
            w.meta[str(sid)] = ent
            w.ids.append(sid)
        w.flush()                      # the rewritten block, then the old one goes (a reader sees one of them)
        shutil.rmtree(bdir / name)
        n_rew += 1
    n = write_index(store_dir)
    return {"blocks_deleted": n_del, "blocks_rewritten": n_rew, "sources": n}

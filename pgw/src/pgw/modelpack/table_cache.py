"""Derived public weight tables on disk, memory-mapped and shared by every client process (opt-in by directory).

The fused schedules' public tables (:class:`pgw.modelpack.fused2_weights.Fused2Weights`,
:class:`pgw.engine.fused_parallel.HybridWeights`: int8 folds of the pack's linears with migration multipliers) are
derived from the verified pack by the gateway *and* by every mask-factory process. Each process used to hold its own
private copy of every int8 matrix (about 7 GB at 7B) plus the derivation's float64 temporaries. Here, as llama.cpp
does with its weights:

* the first process derives the tables and writes every tensor to ``tables.bin`` **as soon as it is made**
  (:func:`kept`, a hook the derivations call on each finished linear), so the derivation never holds all of them
  in its own memory;
* every process (the deriving one included) then maps ``tables.bin`` read-only (``np.memmap`` copy-on-write: a write
  could only touch private pages, never the file), so the int8 matrices live once in the page cache, shared, and are
  clean file pages the kernel can drop and re-read instead of private memory.

The tables are the derivation's exact tensors (bytes written and read back unchanged), so everything computed from
them is bit-identical. A directory holds one entry per derivation key (pack fingerprint, variant fingerprint, bits,
head, the derivation code's SHA-256, ...); ``tables.json`` is written last (atomic rename) and records the key, the
structure, and the SHA-256 of ``tables.bin``, which every load checks (a changed or truncated file is derived again).
An ``flock`` serialises the first derivation between processes: the others wait and then map it.

``sigma`` (spectral-norm bounds; only the gateway's quantization reads them) is not part of the key: an entry made
with them serves a caller that does not want them (they are set to 0, exactly what that derivation gives), and a
caller that wants them derives again when the entry has none (or from another source).
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import fcntl
import hashlib
import json
import logging
import os
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pgw.core.errors import ConfigError

__all__ = ["TableSpill", "cached_tables", "kept", "source_digest"]

log = logging.getLogger(__name__)

FORMAT = "pgw-tables-v1"
DATA_FILE = "tables.bin"
META_FILE = "tables.json"
LOCK_FILE = ".lock"
_ALIGN = 64

_NP: dict[torch.dtype, Any] = {torch.int8: np.int8, torch.int16: np.int16, torch.int32: np.int32,
                               torch.int64: np.int64, torch.float32: np.float32, torch.float64: np.float64,
                               torch.bool: np.bool_, torch.uint8: np.uint8}
_NAMES = {k: str(np.dtype(v)) for k, v in _NP.items()}
_FROM_NAME = {v: k for k, v in _NAMES.items()}

_SPILL: contextvars.ContextVar[TableSpill | None] = contextvars.ContextVar("pgw_table_spill", default=None)


class TableSpill:
    """Append-only tensor file: :meth:`put` writes a tensor's bytes and returns a read-only mapped view of them."""

    def __init__(self, path: Path):
        self.path = path
        self._f = open(path, "w+b")
        self.size = 0
        self.entries: dict[int, dict[str, Any]] = {}  # id(view) -> descriptor
        self._keep: list[torch.Tensor] = []

    def put(self, t: torch.Tensor) -> torch.Tensor:
        if not isinstance(t, torch.Tensor) or t.dtype not in _NP or t.device.type != "cpu":
            return t
        if id(t) in self.entries:  # already spilled
            return t
        t = t.detach().contiguous()
        arr = t.numpy()
        off = -(-self.size // _ALIGN) * _ALIGN
        self._f.seek(off)
        self._f.write(arr.tobytes(order="C"))
        self.size = off + arr.nbytes
        self._f.flush()
        view = _view(self.path, off, arr.dtype, tuple(t.shape)) if arr.nbytes else t.clone()
        self.entries[id(view)] = {"offset": off, "dtype": _NAMES[t.dtype], "shape": list(t.shape)}
        self._keep.append(view)
        return view

    def descriptor(self, t: torch.Tensor) -> dict[str, Any]:
        d = self.entries.get(id(t))
        if d is None:
            v = self.put(t)
            d = self.entries[id(v)]
        return d

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._f.flush()
            os.fsync(self._f.fileno())
        self._f.close()


def _view(path: Path, off: int, dtype: Any, shape: tuple[int, ...]) -> torch.Tensor:
    n = int(np.prod(shape)) if shape else 1
    if n == 0:
        return torch.from_numpy(np.zeros(shape, dtype=dtype))
    mm = np.memmap(path, dtype=dtype, mode="c", offset=off, shape=shape)
    return torch.from_numpy(mm)


def kept(obj: Any) -> Any:
    """Inside :func:`cached_tables`' derivation: move a finished linear's tensors (an ``F2Linear`` or any dataclass,
    or a tensor) to the table file and return the mapped version; outside: ``obj`` unchanged."""
    sp = _SPILL.get()
    if sp is None:
        return obj
    if isinstance(obj, torch.Tensor):
        return sp.put(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        upd = {f.name: sp.put(getattr(obj, f.name)) for f in dataclasses.fields(obj)
               if isinstance(getattr(obj, f.name), torch.Tensor)}
        return dataclasses.replace(obj, **upd) if upd else obj
    return obj


# ---- structure encoding ------------------------------------------------------------------------------------
def _dc_types() -> dict[str, type]:
    from pgw.modelpack.fused2_weights import F2Linear

    return {"F2Linear": F2Linear}


def _encode(x: Any, sp: TableSpill) -> Any:
    if isinstance(x, torch.Tensor):
        return {"__t__": sp.descriptor(x)}
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        name = type(x).__name__
        if name not in _dc_types():
            raise ConfigError(f"table cache: cannot store a {name}")
        return {"__dc__": name, "f": {f.name: _encode(getattr(x, f.name), sp) for f in dataclasses.fields(x)}}
    if isinstance(x, dict):
        if all(isinstance(k, str) for k in x):
            return {"__d__": {k: _encode(v, sp) for k, v in x.items()}}
        if all(isinstance(k, int) and not isinstance(k, bool) for k in x):
            return {"__di__": [[k, _encode(v, sp)] for k, v in x.items()]}
        raise ConfigError("table cache: dict keys must be all str or all int")
    if isinstance(x, tuple):
        return {"__tu__": [_encode(v, sp) for v in x]}
    if isinstance(x, list):
        return [_encode(v, sp) for v in x]
    if x is None or isinstance(x, (bool, int, float, str)):
        if isinstance(x, float) and not np.isfinite(x):
            return {"__f__": repr(x)}
        return x
    raise ConfigError(f"table cache: cannot store a {type(x).__name__}")


def _decode(x: Any, path: Path) -> Any:
    if isinstance(x, list):
        return [_decode(v, path) for v in x]
    if not isinstance(x, dict):
        return x
    if "__t__" in x:
        d = x["__t__"]
        return _view(path, int(d["offset"]), np.dtype(d["dtype"]), tuple(int(s) for s in d["shape"]))
    if "__dc__" in x:
        cls = _dc_types()[x["__dc__"]]
        return cls(**{k: _decode(v, path) for k, v in x["f"].items()})
    if "__d__" in x:
        return {k: _decode(v, path) for k, v in x["__d__"].items()}
    if "__di__" in x:
        return {int(k): _decode(v, path) for k, v in x["__di__"]}
    if "__tu__" in x:
        return tuple(_decode(v, path) for v in x["__tu__"])
    if "__f__" in x:
        return float(x["__f__"])
    raise ConfigError("table cache: malformed structure")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def source_digest(*modules: Any) -> str:
    """SHA-256 over the source files of ``modules`` (the derivation code: another release derives again)."""
    h = hashlib.sha256()
    for m in modules:
        f = getattr(m, "__file__", None)
        if f:
            h.update(Path(f).read_bytes())
    return h.hexdigest()


def _zero_sigma(obj: Any) -> None:
    """Set every ``sigma`` / ``sigma_in`` of the object's linears to 0 (what a ``sigma=False`` derivation gives)."""
    from pgw.modelpack.fused2_weights import F2Linear

    def fix(x: Any) -> Any:
        if isinstance(x, F2Linear):
            return dataclasses.replace(x, sigma=0.0, sigma_in=0.0)
        if isinstance(x, list):
            return [fix(v) for v in x]
        if isinstance(x, dict):
            return {k: fix(v) for k, v in x.items()}
        return x

    for k, v in list(vars(obj).items()):
        vars(obj)[k] = fix(v)


@contextlib.contextmanager
def _locked(path: Path, timeout_s: float = 3600.0) -> Iterator[None]:
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        t0 = time.monotonic()
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() - t0 > timeout_s:
                    raise ConfigError(f"timed out waiting for the table cache lock {path}") from None
                time.sleep(0.2)
        yield
    finally:
        os.close(fd)


def _load(entry: Path, key: Mapping[str, Any], cls: type, sigma: bool | str, *, verify: bool = True) -> Any | None:
    meta_p, data_p = entry / META_FILE, entry / DATA_FILE
    try:
        meta = json.loads(meta_p.read_text())
    except (OSError, ValueError):
        return None
    if meta.get("format") != FORMAT or meta.get("key") != dict(key) or meta.get("class") != cls.__name__:
        return None
    have = meta.get("sigma", False)
    if sigma and have != sigma:
        return None
    try:
        if data_p.stat().st_size != int(meta["size"]) or (verify and _sha256_file(data_p) != meta["sha256"]):
            log.warning("table cache %s: tables.bin does not match its record; deriving again", entry.name)
            return None
    except OSError:
        return None
    obj: Any = object.__new__(cls)
    for k, v in meta["attrs"].items():
        setattr(obj, k, _decode(v, data_p))
    if not sigma and have:
        _zero_sigma(obj)
    return obj


def cached_tables(cache_dir: str | os.PathLike[str] | None, key: Mapping[str, Any], cls: type,
                  build: Callable[[], Any], *, sigma: bool | str = False,
                  skip_attrs: tuple[str, ...] = ()) -> Any:
    """The tables ``build()`` derives, memory-mapped from ``cache_dir`` (derived and written there first if absent).

    Args:
        key: JSON-serializable derivation key (everything the tables depend on, except ``sigma``).
        cls: The tables' class (an object restored without calling ``__init__``; its attributes come from the file).
        sigma: ``False`` (the caller does not read the spectral-norm bounds: any entry serves, its bounds set to 0) or
            a string naming the source of the bounds (an entry must have been made with the same source).
        skip_attrs: Attributes not stored (restored as ``None``; the caller sets them).

    ``cache_dir=None``: ``build()`` as before (nothing on disk).
    """
    if cache_dir is None:
        return build()
    k = {str(a): b for a, b in key.items()}
    digest = hashlib.sha256(json.dumps(k, sort_keys=True).encode()).hexdigest()[:24]
    entry = Path(cache_dir) / f"{cls.__name__.lower()}-{digest}"
    entry.mkdir(parents=True, exist_ok=True, mode=0o700)
    with _locked(entry / LOCK_FILE):
        got = _load(entry, k, cls, sigma)
        if got is not None:
            for a in skip_attrs:
                setattr(got, a, None)
            log.info("derived tables %s: mapped from the cache", entry.name)
            return got
        tmp = entry / (DATA_FILE + ".tmp")
        t0 = time.monotonic()
        try:
            (entry / META_FILE).unlink(missing_ok=True)  # the record goes first: never a record of other bytes
            sp = TableSpill(tmp)
        except OSError as exc:
            log.warning("table cache %s unusable (%s); deriving in memory", entry, type(exc).__name__)
            return build()
        tok = _SPILL.set(sp)
        try:
            obj = build()
            attrs = {a: _encode(v, sp) for a, v in vars(obj).items() if a not in skip_attrs}
        except OSError as exc:  # e.g. a full disk: derive in memory, as without the cache
            sp.close()
            tmp.unlink(missing_ok=True)
            _SPILL.reset(tok)
            log.warning("table cache %s: cannot write the tables (%s); deriving in memory", entry,
                        type(exc).__name__)
            return build()
        except BaseException:
            sp.close()
            tmp.unlink(missing_ok=True)
            _SPILL.reset(tok)
            raise
        _SPILL.reset(tok)
        sp.close()
        del obj
        tmp_size = tmp.stat().st_size
        meta = {"format": FORMAT, "class": cls.__name__, "key": k, "sigma": sigma, "attrs": attrs,
                "size": tmp_size, "sha256": _sha256_file(tmp)}
        os.replace(tmp, entry / DATA_FILE)
        mt = entry / (META_FILE + ".tmp")
        mt.write_text(json.dumps(meta))
        with open(mt, "rb") as f:
            os.fsync(f.fileno())
        os.replace(mt, entry / META_FILE)
        log.info("derived tables %s: derived in %.1f s and written (%.0f MB)", entry.name, time.monotonic() - t0,
                 int(tmp_size) / 2**20)
        got = _load(entry, k, cls, sigma, verify=False)  # just hashed above
        if got is None:  # pragma: no cover - the file was just written
            raise ConfigError(f"table cache {entry}: cannot read back the tables just written")
        for a in skip_attrs:
            setattr(got, a, None)
        return got

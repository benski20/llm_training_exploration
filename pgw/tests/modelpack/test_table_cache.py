"""Memory-light derivation of the fused tables: row-blocked folds and the shared, memory-mapped table cache.

Both must leave every derived tensor and number bit-identical (the lane fingerprint, masks and answers depend on
them): blocked against whole-matrix derivations (the block size changed to one row or a few elements), and a table
mapped from the cache against the in-memory derivation; a ``sigma=False`` caller served from a ``sigma=True`` entry
gets exactly the ``sigma=False`` tables; a changed table file is derived again.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from pgw.modelpack import fused2_weights as fw
from pgw.modelpack import table_cache


def _digest(x: Any) -> Any:
    if isinstance(x, torch.Tensor):
        t = x.detach().contiguous()
        raw = t.view(torch.uint8).numpy().tobytes() if t.numel() else b""
        return f"{t.dtype}{list(t.shape)}:{hashlib.sha256(raw).hexdigest()}"
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: _digest(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {str(k): _digest(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_digest(v) for v in x]
    if isinstance(x, float):
        return x.hex()
    return x if x is None or isinstance(x, (int, str, bool)) else type(x).__name__


def _mapped_file(t: torch.Tensor) -> str | None:
    """Name of the file whose mapping holds ``t``'s data (None: anonymous memory)."""
    ptr = int(t.data_ptr())
    for ln in Path("/proc/self/maps").read_text().splitlines():
        parts = ln.split(maxsplit=5)
        lo, hi = (int(x, 16) for x in parts[0].split("-"))
        if lo <= ptr < hi:
            return Path(parts[5]).name if len(parts) == 6 and parts[5].startswith("/") else None
    return None


def tables_digest(w: Any) -> str:
    d = {k: _digest(v) for k, v in sorted(vars(w).items()) if k not in ("surrogate", "variant")}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


@pytest.fixture(scope="module")
def surrogates(tiny_pack: Any) -> dict[str, Any]:
    from pgw.core.types import LinearKind
    from pgw.engine.fused_parallel import _float_linear
    from pgw.modelpack.parallel_surrogate import LayerSurrogate, ParallelSurrogate

    p = tiny_pack
    L, d, inter = int(p.arch.num_layers), int(p.arch.hidden_size), int(p.arch.intermediate_size)
    g = torch.Generator().manual_seed(5)
    wd, _ = _float_linear(p, L - 1, LinearKind.DOWN)
    stale = ParallelSurrogate(L, [L - 1], {L - 1: LayerSurrogate(None, None, (wd * 1.01).float(), stale=True)},
                              form="TD", base_fingerprint=str(p.fingerprint))
    gu = torch.randn(2 * inter, d, generator=g) * 0.05
    plain = ParallelSurrogate(L, [L - 1], {L - 1: LayerSurrogate(gu, torch.randn(2 * inter, generator=g) * 0.01)},
                              form="G", base_fingerprint=str(p.fingerprint))
    return {"stale": stale, "gate_up": plain}


def _hybrid(pack: Any, s: Any, sigma: bool = True, **kw: Any) -> Any:
    from pgw.modelpack.variant import hybrid_weights

    return hybrid_weights(pack, s, head=True, bits=8, sigma=sigma, **kw)


def _base(pack: Any, sigma: bool = True, **kw: Any) -> Any:
    mult = fw.migration_multipliers(pack, 8, head=True)
    return fw.derive_fused2_weights(pack, multipliers=mult, sigma=sigma, head=True, **kw)


@pytest.mark.parametrize("block", [1, 7, 64 * 3])
def test_blocked_derivation_is_bit_identical(tiny_pack: Any, surrogates: dict[str, Any], block: int,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """Row blocks of one row, of a fraction of a row and of several rows give the whole-matrix tables."""
    ref = {"base": tables_digest(_base(tiny_pack))} | {k: tables_digest(_hybrid(tiny_pack, s))
                                                      for k, s in surrogates.items()}
    monkeypatch.setattr(fw, "_BLOCK_ELEMS", block)
    got = {"base": tables_digest(_base(tiny_pack))} | {k: tables_digest(_hybrid(tiny_pack, s))
                                                      for k, s in surrogates.items()}
    assert got == ref


def test_quantize_rows_blocked_matches_quantize_weight_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from pgw.core.ring import quantize_weight_rows

    w = torch.randn(37, 23, dtype=torch.float64) * torch.logspace(-3, 2, 23, dtype=torch.float64)
    w[5] = 0.0
    a8, asw = quantize_weight_rows(w)
    monkeypatch.setattr(fw, "_BLOCK_ELEMS", 50)
    b8, bsw = fw.quantize_rows_blocked(w)
    assert torch.equal(a8, b8) and torch.equal(asw, bsw)
    h = w.to(torch.bfloat16)  # a bfloat16 source widens per block exactly as through float32
    c8, csw = fw.quantize_rows_blocked(h)
    d8, dsw = quantize_weight_rows(h.to(torch.float32))
    assert torch.equal(c8, d8) and torch.equal(csw, dsw)


def test_cached_tables_are_mapped_and_bit_identical(tiny_pack: Any, surrogates: dict[str, Any],
                                                    tmp_path: Path) -> None:
    cache = tmp_path / "tables"
    for name, s in surrogates.items():
        ref = tables_digest(_hybrid(tiny_pack, s))
        first = _hybrid(tiny_pack, s, cache_dir=cache)  # derived, written, mapped back
        again = _hybrid(tiny_pack, s, cache_dir=cache)  # mapped
        assert tables_digest(first) == tables_digest(again) == ref, name
        assert first.surrogate is s
        # the int8 matrices are views of the table file (np.memmap), not private copies
        assert _mapped_file(again.first[0].w8) == table_cache.DATA_FILE
        assert _mapped_file(again.head.w8) == table_cache.DATA_FILE
        # a factory (sigma=False) served from the gateway's entry gets exactly the sigma=False tables
        assert tables_digest(_hybrid(tiny_pack, s, sigma=False, cache_dir=cache)) == \
            tables_digest(_hybrid(tiny_pack, s, sigma=False))
    ref = tables_digest(_base(tiny_pack))
    assert tables_digest(_base(tiny_pack, cache_dir=cache)) == ref
    assert tables_digest(_base(tiny_pack, cache_dir=cache)) == ref
    assert tables_digest(_base(tiny_pack, sigma=False, cache_dir=cache)) == tables_digest(_base(tiny_pack, False))


def test_sigma_entry_needed_for_a_sigma_caller(tiny_pack: Any, surrogates: dict[str, Any], tmp_path: Path) -> None:
    s = surrogates["stale"]
    _hybrid(tiny_pack, s, sigma=False, cache_dir=tmp_path)  # entry without bounds
    w = _hybrid(tiny_pack, s, sigma=True, cache_dir=tmp_path)  # derives again, with them
    assert tables_digest(w) == tables_digest(_hybrid(tiny_pack, s))
    assert any(lin.sigma > 0 for lin in w.first)


def test_changed_table_file_is_derived_again(tiny_pack: Any, surrogates: dict[str, Any], tmp_path: Path) -> None:
    s = surrogates["stale"]
    ref = tables_digest(_hybrid(tiny_pack, s))
    _hybrid(tiny_pack, s, cache_dir=tmp_path)
    (entry,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    data = entry / table_cache.DATA_FILE
    raw = bytearray(data.read_bytes())
    raw[100] ^= 1
    data.write_bytes(bytes(raw))
    assert tables_digest(_hybrid(tiny_pack, s, cache_dir=tmp_path)) == ref
    meta = json.loads((entry / table_cache.META_FILE).read_text())
    assert meta["sha256"] == hashlib.sha256(data.read_bytes()).hexdigest()


def test_no_cache_dir_is_the_old_path(tiny_pack: Any, surrogates: dict[str, Any]) -> None:
    w = _hybrid(tiny_pack, surrogates["stale"], cache_dir=None)
    assert _mapped_file(w.first[0].w8) is None


def test_unwritable_cache_falls_back_to_memory(tiny_pack: Any, surrogates: dict[str, Any], tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """A full disk while writing the tables: derived in memory instead (the same tables), nothing recorded."""
    s = surrogates["stale"]
    ref = tables_digest(_hybrid(tiny_pack, s))

    def full(self: Any, t: Any) -> Any:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(table_cache.TableSpill, "put", full)
    assert tables_digest(_hybrid(tiny_pack, s, cache_dir=tmp_path)) == ref
    assert not list(tmp_path.glob(f"*/{table_cache.META_FILE}")) and not list(tmp_path.glob("*/*.tmp"))

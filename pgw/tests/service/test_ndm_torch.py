"""The torch provider of the no-download masks experiment (:mod:`pgw.service.ndm_torch`, the GPU code path, here
on CPU torch) against the Rust kernels (``rust/pgw-ndm``): every reply bit for bit, for mask requests and for
check-value requests on the transposed matrix, with every arithmetic bound asserted on the data
(``check=True``); the operand strategies; and the client accepting what it gets.

Skipped when the library is not built (``PGW_NDM_LIB``, or ``rust/pgw-ndm/target/release/libpgw_ndm.so``).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pgw.core.errors import ConfigError
from tests.service.test_ndm_kernels import Client, Mats, _lib_path

pytestmark = pytest.mark.skipif(_lib_path() is None, reason="libpgw_ndm.so is not built")


@pytest.fixture(scope="module")
def lib() -> Any:
    from pgw.service.ndm_provider import NdmLib

    path = _lib_path()
    assert path is not None
    return NdmLib(path)


def _pair(lib: Any, ws: dict[str, np.ndarray], d: int = 64, **kw: Any) -> tuple[Any, Any]:
    """The Rust provider and the torch provider (bounds asserted) for the same matrices."""
    from pgw.service.ndm_provider import NdmProvider
    from pgw.service.ndm_torch import TorchNdmProvider

    kernels = {"check": True, **kw.pop("kernels", {})}
    mats = Mats(ws)
    return (NdmProvider(lib, mats, d=d, threads=2, cache_bytes=0),  # type: ignore[arg-type]
            TorchNdmProvider(lib, mats, d=d, device="cpu", kernels=kernels, **kw))  # type: ignore[arg-type]


def _with_transposed(w: np.ndarray) -> dict[str, np.ndarray]:
    return {"a": w, "t/a": np.ascontiguousarray(w.T)}


def _request(rng: np.random.Generator, prov: Any, mid: str, slots: int) -> bytes:
    """Uniform bodies: what the provider sees of a request."""
    return rng.integers(0, 256, size=prov.pads(mid)[3] * slots * 7, dtype=np.uint8).tobytes()


@pytest.mark.parametrize("d,m,n,kernels", [
    (64, 256, 192, {}),
    (64, 300, 100, {}),  # neither a multiple of the pack nor of the rank
    (64, 300, 100, {"limb_bits": 5}),
    (64, 300, 100, {"float64": True, "limb_bits": 28}),
    (256, 64, 32, {}),
    (16, 1024, 512, {}),
    (32, 200, 2600, {}),  # wide: several stretches of columns
])
def test_replies_equal_the_rust_kernels_bit_for_bit(lib: Any, d: int, m: int, n: int, kernels: dict[str, Any]) -> None:
    rng = np.random.default_rng(d + m)
    w = rng.integers(-128, 128, size=(m, n), dtype=np.int8)
    w[0, :] = -128  # the largest magnitude there is, a whole row of it
    rust, tor = _pair(lib, _with_transposed(w), d, kernels=kernels, work_bytes=(600 << 10) * 2 * (8192 // d))
    assert tor.rows_step == 2 * (8192 // d)  # several steps per matrix
    cl = Client(lib, d)
    key_wire = cl.group(os.urandom(32))  # a real reply key: residues up to the 30-bit primes
    cl.ex.pgw_ndm_group_end()
    beta, key = rust.unpack_key(key_wire), tor.unpack_key(key_wire)
    for mid, slots in (("a", d), ("a", 3), ("t/a", min(d, 21))):
        bodies = _request(rng, rust, mid, slots)
        want, _ = rust.masks(mid, beta, bodies, slots)
        got, stats = tor.masks(mid, key, bodies, slots)
        assert got == want, (mid, slots)
        assert stats["rows"] == rust.pads(mid)[2] and stats["operand_s"] > 0
    if n > 2048:
        assert len(tor._plans["a"]) > 1
    assert tor.unpack_key(key_wire[:-1]) is None


def test_the_operand_equals_the_rust_operand(lib: Any) -> None:
    import torch

    from pgw.service.ndm_torch import Kernels

    d, m, n = 64, 256, 192
    rng = np.random.default_rng(7)
    w = rng.integers(-128, 128, size=(m, n), dtype=np.int8)
    a_ring = lib.ring_rows("fp-test", "x", n // 64)
    want = lib.operand(w, a_ring, d, 2).reshape(m // 128, 4, 64, 8192)
    k = Kernels(d, "cpu", check=True)
    wt = torch.from_numpy(w)
    g = k.matmul56(wt, k.plan(wt, n), k.ring_right(torch.from_numpy(a_ring.view(np.int64)).view(-1, 4096)), 4096)
    got = k.operand(g).numpy()
    assert got.dtype == np.int32 and np.array_equal(got.view(np.uint32), want)


def test_stretches_keep_every_float_sum_exact_for_the_worst_weights(lib: Any) -> None:
    import torch

    from pgw.service.ndm_torch import Kernels

    k = Kernels(64, "cpu", check=True)
    assert k.limbs == 7 and k.l1_limit == 1 << 17
    w = torch.full((4, 3000), -128, dtype=torch.int8)
    w[1] = 127
    w[2, ::2] = 0
    plan = k.plan(w, 3008)
    assert plan == [(0, 1024), (1024, 2048), (2048, 3008)]  # 1024 columns of |w| = 128 reach 2^17 exactly
    b = torch.from_numpy(np.random.default_rng(1).integers(0, 1 << 56, size=(3008, 5), dtype=np.int64))
    b[:, 0] = (1 << 56) - 1
    b[:, 1] = 1 << 55
    got = k.matmul56(w, plan, k.body_right(b), 5)  # check=True: asserts range, integrality and int64 equality
    want = (w.to(torch.int64) @ b[:3000]) & ((1 << 56) - 1)  # int64 wraps: exact modulo 2^64
    assert torch.equal(got, want)
    with pytest.raises(ConfigError):
        Kernels(64, "cpu", limb_bits=12)  # float32 cannot carry 12-bit digits over one block of columns


def test_a_real_layer_shape(lib: Any) -> None:
    # Qwen2.5-0.5B's mlp.down_proj (896 x 4864) and its transposed matrix (check values): one 64-slot group
    rng = np.random.default_rng(11)
    w = np.clip(np.rint(rng.normal(0, 30, size=(896, 4864))), -128, 127).astype(np.int8)
    rust, tor = _pair(lib, _with_transposed(w), kernels={"check": False})
    cl = Client(lib, 64)
    key_wire = cl.group(os.urandom(32))
    cl.ex.pgw_ndm_group_end()
    beta, key = rust.unpack_key(key_wire), tor.unpack_key(key_wire)
    for mid, slots in (("a", 64), ("t/a", 21)):
        bodies = _request(rng, rust, mid, slots)
        assert tor.masks(mid, key, bodies, slots)[0] == rust.masks(mid, beta, bodies, slots)[0], mid


def test_the_client_accepts_masks_and_check_values_and_refuses_other_weights(lib: Any) -> None:
    rng = np.random.default_rng(5)
    w = rng.integers(-127, 128, size=(300, 100), dtype=np.int8)
    rust, tor = _pair(lib, _with_transposed(w))
    cl = Client(lib, 64)
    f, t = cl.matrix("a", 300, 100, rust.hint("a")), cl.matrix("t/a", 100, 300, rust.hint("t/a"))
    assert cl.ex.pgw_ndm_pair(f, t) == 0
    key = tor.unpack_key(cl.group(os.urandom(32)))
    assert cl.finish(t, tor.masks("t/a", key, cl.request(t, 7), 21)[0]) == 0
    u, uw = cl.take(t)
    assert np.array_equal(uw.astype(np.int64), (u.astype(np.int64) @ w.astype(np.int64)) & 0xFFFFFFFF)
    cl.ex.pgw_ndm_group_end()
    key = tor.unpack_key(cl.group(os.urandom(32)))
    assert cl.finish(f, tor.masks("a", key, cl.request(f, 50), 64)[0]) == 0
    r, wr = cl.take(f)
    assert np.array_equal(wr.astype(np.int64), (r.astype(np.int64) @ w.astype(np.int64).T) & 0xFFFFFFFF)
    cl.ex.pgw_ndm_group_end()
    # the same provider code with one weight changed by one: refused by the client, as with the Rust kernels
    other = w.copy()
    other[7, 3] ^= 1
    _rust2, liar = _pair(lib, _with_transposed(other))
    key = liar.unpack_key(cl.group(os.urandom(32)))
    assert cl.finish(f, liar.masks("a", key, cl.request(f, 4), 18)[0]) == -7


def test_strategies_give_the_same_replies(lib: Any, tmp_path: Path) -> None:
    from pgw.service.ndm_torch import OperandStore, TorchNdmProvider

    rng = np.random.default_rng(9)
    ws = _with_transposed(rng.integers(-128, 128, size=(500, 130), dtype=np.int8))
    ws["b"] = rng.integers(-128, 128, size=(256, 64), dtype=np.int8)
    rust, tor = _pair(lib, ws, work_bytes=(600 << 10) * 256)
    cl = Client(lib, 64)
    wires = [cl.group(os.urandom(32)) for _ in range(3)]
    cl.ex.pgw_ndm_group_end()
    reqs = {mid: [(i, _request(rng, rust, mid, s), s) for i, s in enumerate(slots)]
            for mid, slots in (("a", (64, 17, 64)), ("b", (64, 64, 5)), ("t/a", (21, 21, 21)))}
    want = {mid: [rust.masks(mid, rust.unpack_key(wires[i]), bd, s)[0] for i, bd, s in rs] for mid, rs in reqs.items()}

    def replies(p: Any) -> dict[str, list[bytes]]:
        keys = [p.unpack_key(wr) for wr in wires]
        return {mid: [p.masks(mid, keys[i], bd, s)[0] for i, bd, s in rs] for mid, rs in reqs.items()}

    assert replies(tor) == want  # recompute
    # several groups in one batch: one pass over the operand, the same replies
    keys = [tor.unpack_key(wr) for wr in wires]
    for mid, rs in reqs.items():
        assert [r for r, _ in tor.masks_batch(mid, [(keys[i], bd, s) for i, bd, s in rs])] == want[mid]

    def make(**kw: Any) -> Any:
        return TorchNdmProvider(lib, Mats(ws), device="cpu", work_bytes=(600 << 10) * 256,  # type: ignore[arg-type]
                                kernels={"check": True}, **kw)

    # disk: written once on first use, content-hashed, then read (also by a later process)
    disk = make(strategy="disk", store_dir=tmp_path / "ops")
    assert replies(disk) == want
    st = disk.store
    assert st is not None and set(st.files) == {"a", "b", "t/a"}
    for mid, e in st.files.items():
        raw = (tmp_path / "ops" / e["file"]).read_bytes()
        assert len(raw) == disk.pads(mid)[2] * 65536 and hashlib.sha256(raw).hexdigest() == e["sha256"]
        assert e["file"].endswith(e["sha256"][:12] + ".op") and st.verify(mid)
    op = lib.operand(disk._padded_rows(ws["b"], 0, 256, 64), lib.ring_rows("fp-test", "b", 1), 64, 2)
    assert (tmp_path / "ops" / st.files["b"]["file"]).read_bytes() == op.tobytes()  # the Rust kernels' operand
    again = make(strategy="disk", store_dir=tmp_path / "ops")
    stats = again.prepare(["a", "b", "t/a"])
    assert "operand_s" not in stats and stats["read_s"] > 0  # nothing is computed again
    assert replies(again) == want
    # a damaged file is noticed by its hash; a store of another model is refused
    f = tmp_path / "ops" / st.files["b"]["file"]
    raw = bytearray(f.read_bytes())
    raw[1000] ^= 1
    f.write_bytes(bytes(raw))
    assert not st.verify("b") and st.verify("a")
    with pytest.raises(ConfigError):
        OperandStore(tmp_path / "ops", "another-model", 64)
    with pytest.raises(ConfigError):
        make(strategy="disk")
    # a size limit: what does not fit is recomputed
    small = make(strategy="disk", store_dir=tmp_path / "small", store_bytes=300 * 65536)
    assert replies(small) == want
    assert small.store is not None and set(small.store.files) == {"b"}

    # mix: forward operands pinned in device memory up to the budget, the rest from disk; check values never pinned
    mix = make(strategy="mix", vram_bytes=512 * 65536, store_dir=tmp_path / "mix")
    assert replies(mix) == want
    assert mix.cached_rows() == 512 and {k[0] for k in mix._pinned} == {"a"}
    assert mix.store is not None and set(mix.store.files) == {"b", "t/a"}
    assert replies(mix) == want  # from the pins and the files
    nodisk = make(strategy="mix", vram_bytes=256 * 65536)
    assert replies(nodisk) == want and nodisk.cached_rows() == 256


def test_make_provider_defaults_to_the_rust_kernels(lib: Any, tmp_path: Path) -> None:
    from pgw.service.ndm_provider import NdmProvider, make_provider
    from pgw.service.ndm_torch import TorchNdmProvider

    mats = Mats({"a": np.zeros((128, 64), dtype=np.int8)})
    assert type(make_provider(lib, mats)) is NdmProvider  # type: ignore[arg-type]
    assert type(make_provider(lib, mats, device="cpu")) is NdmProvider  # type: ignore[arg-type]
    p = make_provider(lib, mats, device="torch-cpu", strategy="disk", store_dir=tmp_path)  # type: ignore[arg-type]
    assert isinstance(p, TorchNdmProvider) and p.k.device.type == "cpu"
    assert p.store is not None and p.store.root == tmp_path / "fp-test-d64"
    with pytest.raises(ConfigError):
        make_provider(lib, mats, device="gpu")  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        make_provider(lib, mats, device="torch-cpu", strategy="memory")  # type: ignore[arg-type]

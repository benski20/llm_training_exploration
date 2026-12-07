"""The Rust kernels of the no-download masks experiment (``rust/pgw-ndm``) against the numpy prototype
(``experiments/no-download-masks/nd_masks.py``), stage by stage and bit for bit, and the client's refusals.

Skipped when the library is not built (``PGW_NDM_LIB``, or ``rust/pgw-ndm/target/release/libpgw_ndm.so``).
"""

from __future__ import annotations

import ctypes as C
import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _lib_path() -> str | None:
    cands = [os.environ.get("PGW_NDM_LIB", ""), str(ROOT / "rust/pgw-ndm/target/release/libpgw_ndm.so")]
    return next((c for c in cands if c and Path(c).exists()), None)


pytestmark = pytest.mark.skipif(_lib_path() is None, reason="libpgw_ndm.so is not built")


@pytest.fixture(scope="module")
def nd() -> Any:
    sys.path.insert(0, str(ROOT / "experiments" / "no-download-masks"))
    import nd_masks

    return nd_masks


@pytest.fixture(scope="module")
def lib() -> Any:
    from pgw.service.ndm_provider import NdmLib

    path = _lib_path()
    assert path is not None
    return NdmLib(path)


class Mats:
    fingerprint = "fp-test"

    def __init__(self, ws: dict[str, np.ndarray]):
        self.ws = ws

    def shape(self, mid: str) -> tuple[int, int]:
        m, n = self.ws[mid].shape
        return int(m), int(n)

    def get(self, mid: str) -> np.ndarray:
        return self.ws[mid]


class Client:
    """The client's C ABI (``pgw_ndm_*``)."""

    def __init__(self, lib: Any, d: int, checks: int = 14, fp: bytes = b"fp-test"):
        ex = self.ex = lib.ex
        ex.pgw_ndm_matrix.argtypes = [C.c_char_p, C.c_size_t, C.c_uint32, C.c_uint32, C.c_char_p, C.c_size_t, C.c_char_p]
        ex.pgw_ndm_out_ptr.restype = C.c_void_p
        ex.pgw_ndm_out_len.restype = C.c_size_t
        ex.pgw_ndm_finish.argtypes = [C.c_uint32, C.c_char_p, C.c_size_t]
        ex.pgw_ndm_take.argtypes = [C.c_uint32, C.c_void_p, C.c_void_p]
        ex.pgw_ndm_lookup_prepare.argtypes = [C.c_void_p, C.c_size_t]
        ex.pgw_ndm_lookup_finish.argtypes = [C.c_char_p, C.c_size_t, C.c_void_p, C.c_size_t]
        assert ex.pgw_ndm_init(fp, len(fp), d, checks) == 0
        self.shapes: dict[int, tuple[int, int]] = {}

    def out(self) -> bytes:
        return C.string_at(self.ex.pgw_ndm_out_ptr(), self.ex.pgw_ndm_out_len())

    def matrix(self, mid: str, m: int, n: int, hint: bytes, sha: bytes | None = None) -> int:
        h = int(self.ex.pgw_ndm_matrix(mid.encode(), len(mid.encode()), m, n, hint, len(hint),
                                       sha or hashlib.sha256(hint).digest()))
        if h >= 0:
            self.shapes[h] = (m, n)
        return h

    def group(self, seed: bytes) -> bytes:
        buf = C.create_string_buffer(seed, 32)
        assert self.ex.pgw_ndm_group_begin(buf) == 0
        assert buf.raw == bytes(32)  # the seed is wiped
        return self.out()

    def request(self, h: int, rows: int) -> bytes:
        rc = self.ex.pgw_ndm_request(h, rows)
        assert rc == 0, rc
        return self.out()

    def request_short(self, h: int, rows: int) -> bytes:
        rc = self.ex.pgw_ndm_request_short(h, rows)
        assert rc == 0, rc
        return self.out()

    def finish(self, h: int, reply: bytes) -> int:
        return int(self.ex.pgw_ndm_finish(h, reply, len(reply)))

    def take(self, h: int) -> tuple[np.ndarray, np.ndarray]:
        rows = int(self.ex.pgw_ndm_done_rows(h))
        m, n = self.shapes[h]
        r, wr = np.empty((rows, n), np.uint32), np.empty((rows, m), np.uint32)
        assert self.ex.pgw_ndm_take(h, r.ctypes.data, wr.ctypes.data) == rows
        return r, wr


def _pack_bits(vals: np.ndarray, bits: int) -> bytes:
    acc, have, out = 0, 0, bytearray()
    for v in vals.reshape(-1):
        acc |= int(v) << have
        have += bits
        while have >= 8:
            out.append(acc & 255)
            acc >>= 8
            have -= 8
    return bytes(out)


@pytest.mark.parametrize("d,m,n,real", [(64, 256, 192, 5), (256, 64, 32, 40), (16, 1024, 512, 2)])
def test_every_stage_equals_the_numpy_prototype(nd: Any, lib: Any, d: int, m: int, n: int, real: int) -> None:
    from pgw.service.ndm_provider import NdmProvider

    lay, cs, lid = nd.Layout(d), 14, "0.qkv"
    w = np.random.default_rng(d).integers(-127, 128, size=(m, n), dtype=np.int8)
    prov = NdmProvider(lib, Mats({lid: w}), d=d, threads=2)  # type: ignore[arg-type]
    a_seed, ks_seed = nd.public_seeds("fp-test")
    a_ring, k_hat = nd.ring_rows(a_seed, n, lid, lay), nd.ks_a(ks_seed, lay)
    assert np.array_equal(lib.ring_rows("fp-test", lid, n // lay.rank).reshape(-1, 4096), a_ring)
    hs = nd.switched_operand(w, a_ring, lay)
    hint = nd.build_hint(hs, k_hat, lay)
    mine = prov.hint(lid)
    assert mine == hint.tobytes()  # the publisher's hint

    seed = bytes(range(32))
    key = nd.group_keygen(k_hat, lay, seed)
    cl = Client(lib, d, cs)
    flipped = bytearray(mine)
    flipped[5] ^= 1
    assert cl.matrix("x", m, n, bytes(flipped), hashlib.sha256(mine).digest()) == -8  # not the pinned hint
    h = cl.matrix(lid, m, n, mine)
    assert h == 0
    key_wire = cl.group(seed)
    if d != 16:  # (the pure-Python packer is slow for 256 components)
        assert key_wire == b"".join(_pack_bits(key.beta_hat[i], b) for i, b in enumerate((24, 24, 30, 30)))
    beta = prov.unpack_key(key_wire)
    assert beta is not None

    bodies = cl.request(h, real)
    r = nd.uniform_u32((real, n), seed, "ndm-r/" + lid)
    alpha = nd.uniform_u32((cs, real), seed, "ndm-alpha/" + lid)
    comb = (alpha.astype(np.uint64) @ r.astype(np.uint64)) & nd.M32
    b = nd.client_encrypt(np.concatenate([r, comb.astype(np.int64)]), a_ring, key, lid, lay)
    assert b.astype("<u8").view(np.uint8).reshape(-1, 8)[:, :7].tobytes() == bodies  # the upload

    reply, stats = prov.masks(lid, beta, bodies, real + cs)
    c0r = nd.provider_reply(nd.provider_gemm(w, b), hs, key.beta_hat, lay)
    assert lib.pack_reply(c0r) == reply  # the provider's reply
    assert stats["rows"] == m

    assert cl.finish(h, reply) == 0
    rr, wr = cl.take(h)
    masks = nd.client_decrypt(c0r, hint, key, lay)
    assert np.array_equal(rr.astype(np.int64), r)
    assert np.array_equal(wr.astype(np.int64), masks[:real])
    assert np.array_equal(wr.astype(np.int64), (r @ w.astype(np.int64).T) & 0xFFFFFFFF)


def _setup(lib: Any, shapes: dict[str, tuple[int, int]], d: int = 64) -> tuple[Any, Client, dict[str, int], Any]:
    from pgw.service.ndm_provider import NdmProvider

    rng = np.random.default_rng(1)
    ws = {k: rng.integers(-127, 128, size=s, dtype=np.int8) for k, s in shapes.items()}
    ws.update({"t/" + k: np.ascontiguousarray(v.T) for k, v in list(ws.items())})
    prov = NdmProvider(lib, Mats(ws), d=d, threads=2)  # type: ignore[arg-type]
    cl = Client(lib, d)
    hs = {k: cl.matrix(k, *ws[k].shape, prov.hint(k)) for k in ws}
    for k in shapes:
        assert cl.ex.pgw_ndm_pair(hs[k], hs["t/" + k]) == 0
    return prov, cl, hs, ws


def test_padding_check_values_and_cross_check(lib: Any) -> None:
    prov, cl, hs, ws = _setup(lib, {"a": (300, 100)})  # neither a multiple of the pack nor of the rank
    w = ws["a"].astype(np.int64)
    beta = prov.unpack_key(cl.group(os.urandom(32)))
    # check values first: u (7 x m) and u W (7 x n) from the transposed matrix
    t = hs["t/a"]
    assert cl.finish(t, prov.masks("t/a", beta, cl.request(t, 7), 21)[0]) == 0
    u, uw = cl.take(t)
    assert u.shape == (7, 300) and np.array_equal(uw.astype(np.int64), (u.astype(np.int64) @ w) & 0xFFFFFFFF)
    cl.ex.pgw_ndm_group_end()
    # masks, cross-checked against them
    beta = prov.unpack_key(cl.group(os.urandom(32)))
    assert cl.finish(hs["a"], prov.masks("a", beta, cl.request(hs["a"], 50), 64)[0]) == 0
    r, wr = cl.take(hs["a"])
    assert np.array_equal(wr.astype(np.int64), (r.astype(np.int64) @ w.T) & 0xFFFFFFFF)
    assert cl.ex.pgw_ndm_request(hs["a"], 3) == -9  # one request per matrix and group: a mask is not made twice


@pytest.mark.parametrize("case", ["shift", "weights", "wrong_key", "truncated"])
def test_a_tampered_mask_reply_is_refused_and_poisons_the_client(lib: Any, case: str) -> None:
    prov, cl, hs, ws = _setup(lib, {"a": (256, 128)})
    key_wire = cl.group(os.urandom(32))
    beta = prov.unpack_key(key_wire)
    bodies = cl.request(hs["a"], 6)
    reply, _ = prov.masks("a", beta, bodies, 20)
    if case == "shift":  # one mask entry moved by exactly one unit (F1 of the pks-v3 review)
        raw = bytearray(reply)
        raw[0] = (raw[0] + 16) & 255
        reply = bytes(raw)
    elif case == "weights":  # a provider that uses other weights, consistently
        other = ws["a"].copy()
        other[7, 3] ^= 1
        from pgw.service.ndm_provider import NdmProvider

        reply, _ = NdmProvider(lib, Mats({"a": other}), threads=2).masks("a", beta, bodies, 20)  # type: ignore[arg-type]
    elif case == "wrong_key":
        other_key = bytearray(key_wire)
        other_key[100] ^= 4
        reply, _ = prov.masks("a", prov.unpack_key(bytes(other_key)), bodies, 20)
    else:
        reply = reply[:-1]
    rc = cl.finish(hs["a"], reply)
    assert rc == (-3 if case == "truncated" else -7)
    if case != "truncated":
        assert cl.ex.pgw_ndm_done_rows(hs["a"]) == 0  # nothing was released
        buf = C.create_string_buffer(os.urandom(32), 32)
        assert cl.ex.pgw_ndm_group_begin(buf) == -5  # poisoned: no further work


@pytest.mark.parametrize("d,m,n,real", [(64, 300, 100, 20), (32, 256, 128, 9), (16, 512, 300, 2)])
def test_short_bodies_give_the_same_exact_masks_with_3_bytes_per_value(lib: Any, d: int, m: int, n: int,
                                                                       real: int) -> None:
    # Research note 12.3: a mask row is minus the high 32 bits of its own pad, so only the low 3 bytes of its
    # body go out. The provider expands them and computes as always; hint, reply, check slots are unchanged.
    from pgw.service.ndm_provider import expand_short_bodies, short_bodies_len

    prov, cl, hs, ws = _setup(lib, {"a": (m, n)}, d=d)
    w = ws["a"].astype(np.int64)
    n_pad = prov.pads("a")[3]
    beta = prov.unpack_key(cl.group(os.urandom(32)))
    short = cl.request_short(hs["a"], real)
    assert len(short) == short_bodies_len(n_pad, real, real + 14) == n_pad * (real * 3 + 14 * 7)
    bodies = expand_short_bodies(short, n_pad, real, real + 14)
    b = np.frombuffer(bodies, np.uint8).reshape(n_pad, real + 14, 7)
    assert not b[:, :real, 3:].any()  # the high 32 bits of every mask row's body are zero
    assert b[:, real:, 3:].any()  # the check slots carry whole bodies
    assert cl.ex.pgw_ndm_request(hs["a"], real) == -3  # a request for this matrix is pending: no second one
    assert cl.finish(hs["a"], prov.masks("a", beta, bodies, real + 14)[0]) == 0
    r, wr = cl.take(hs["a"])
    assert np.array_equal(wr.astype(np.int64), (r.astype(np.int64) @ w.T) & 0xFFFFFFFF)
    # the rows are the high bits of ring-LWE pads: every bit position is set about half the time
    bits = np.unpackbits(r.view(np.uint8)).reshape(-1, 32).mean(axis=0) if r.size >= 512 else np.full(32, 0.5)
    assert np.all(np.abs(bits - 0.5) < 6 * 0.5 / np.sqrt(max(512, r.size)))
    # check values in the same form (the transposed matrix), then cross-checked masks under a new key
    cl.ex.pgw_ndm_group_end()
    beta = prov.unpack_key(cl.group(os.urandom(32)))
    t = hs["t/a"]
    m_pad_t = prov.pads("t/a")[3]
    if 7 + 14 <= d:
        got = prov.masks("t/a", beta, expand_short_bodies(cl.request_short(t, 7), m_pad_t, 7, 21), 21)[0]
        assert cl.finish(t, got) == 0
        u, uw = cl.take(t)
        assert np.array_equal(uw.astype(np.int64), (u.astype(np.int64) @ w) & 0xFFFFFFFF)
        short = cl.request_short(hs["a"], real)
        assert cl.finish(hs["a"], prov.masks("a", beta, expand_short_bodies(short, n_pad, real, real + 14),
                                             real + 14)[0]) == 0
    with pytest.raises(ValueError):
        expand_short_bodies(short[:-1], n_pad, real, real + 14)
    with pytest.raises(ValueError):
        expand_short_bodies(short, n_pad, real + 15, real + 14)


@pytest.mark.parametrize("case", ["shift", "weights", "high_bits", "as_whole"])
def test_a_tampered_reply_to_short_bodies_is_refused(lib: Any, case: str) -> None:
    from pgw.service.ndm_provider import NdmProvider, expand_short_bodies

    prov, cl, hs, ws = _setup(lib, {"a": (256, 128)})
    beta = prov.unpack_key(cl.group(os.urandom(32)))
    short = cl.request_short(hs["a"], 6)
    bodies = expand_short_bodies(short, 128, 6, 20)
    if case == "shift":  # one mask entry moved by exactly one unit
        raw = bytearray(prov.masks("a", beta, bodies, 20)[0])
        raw[0] = (raw[0] + 16) & 255
        reply = bytes(raw)
    elif case == "weights":  # other weights, consistently: noise against the pinned hint
        other = ws["a"].copy()
        other[7, 3] ^= 1
        reply, _ = NdmProvider(lib, Mats({"a": other}), threads=2).masks("a", beta, bodies, 20)  # type: ignore[arg-type]
    elif case == "high_bits":  # a provider that puts something into the high bits the client did not send
        raw = bytearray(bodies)
        raw[5 * 20 * 7 + 2 * 7 + 4] = 1  # feature 5, slot 2: adds 2^8 to that mask entry's plaintext
        reply, _ = prov.masks("a", beta, bytes(raw), 20)
    else:  # the short wire read as if it were whole bodies of fewer slots
        cut = (len(short) // (128 * 7)) * 128 * 7
        reply, _ = prov.masks("a", beta, short[:cut], cut // (128 * 7))
    rc = cl.finish(hs["a"], reply)
    assert rc == (-3 if case == "as_whole" else -7)
    assert cl.ex.pgw_ndm_done_rows(hs["a"]) == 0  # nothing was released
    if case != "as_whole":
        buf = C.create_string_buffer(os.urandom(32), 32)
        assert cl.ex.pgw_ndm_group_begin(buf) == -5  # poisoned: no further work


def test_wrong_check_values_are_caught_by_the_cross_check(lib: Any) -> None:
    # Check values made honestly on OTHER weights pass their own check slots (with that provider's hint a client
    # would be fooled); against masks from the pinned matrix the cross-check refuses them.
    from pgw.service.ndm_provider import NdmProvider

    prov, _cl, _hs, ws = _setup(lib, {"a": (256, 128)})
    other = ws["a"].copy()
    other[0, 0] ^= 1
    liar = NdmProvider(lib, Mats({"t/a": np.ascontiguousarray(other.T)}), threads=2)  # type: ignore[arg-type]
    cl2 = Client(lib, 64)
    a = cl2.matrix("a", 256, 128, prov.hint("a"))
    t = cl2.matrix("t/a", 128, 256, liar.hint("t/a"))  # a wrong pinned hint is a wrong model: here on purpose
    assert cl2.ex.pgw_ndm_pair(a, t) == 0
    beta = liar.unpack_key(cl2.group(os.urandom(32)))
    assert cl2.finish(t, liar.masks("t/a", beta, cl2.request(t, 7), 21)[0]) == 0
    cl2.take(t)
    assert cl2.finish(a, prov.masks("a", beta, cl2.request(a, 4), 18)[0]) == -7


def test_embedding_lookup_hides_nothing_it_should_show_and_checks_its_reply(lib: Any) -> None:
    from pgw.service.ndm_provider import NdmProvider, embed_layout, embed_matrix

    vocab, hidden = 1000, 24
    bits = np.random.default_rng(3).integers(0, 1 << 16, size=(vocab, hidden), dtype=np.uint16)
    per, m, n = embed_layout(vocab, hidden)
    e8 = embed_matrix(bits, per)
    assert e8.shape == (m, n)
    ws = {"embed": e8, "t/embed": np.ascontiguousarray(e8.T)}
    prov = NdmProvider(lib, Mats(ws), threads=2)  # type: ignore[arg-type]

    def fresh() -> tuple[Client, int]:
        cl = Client(lib, 64)
        f, t = cl.matrix("embed", m, n, prov.hint("embed")), cl.matrix("t/embed", n, m, prov.hint("t/embed"))
        assert cl.ex.pgw_ndm_pair(f, t) == 0 and cl.ex.pgw_ndm_lookup_init(f, vocab, hidden, per) == 0
        beta = prov.unpack_key(cl.group(os.urandom(32)))
        assert cl.finish(t, prov.masks("t/embed", beta, cl.request(t, 7), 21)[0]) == 0
        assert cl.ex.pgw_ndm_lookup_keep(t) == 7
        assert cl.finish(f, prov.masks("embed", beta, cl.request(f, 12), 26)[0]) == 0
        assert cl.ex.pgw_ndm_lookup_keep(f) == 12
        cl.ex.pgw_ndm_group_end()
        return cl, f

    def lookup(cl: Client, ids: list[int], tamper: Any = None) -> tuple[int, np.ndarray, bytes]:
        arr = np.asarray(ids, dtype=np.uint32)
        assert cl.ex.pgw_ndm_lookup_prepare(arr.ctypes.data, len(ids)) == 0
        x = cl.out()
        y = prov.apply("embed", x, len(ids))
        if tamper is not None:
            y = tamper(y)
        dst = np.zeros((len(ids), hidden), dtype=np.uint16)
        rc = int(cl.ex.pgw_ndm_lookup_finish(y, len(y), dst.ctypes.data, dst.size))
        return rc, dst, x

    cl, _ = fresh()
    ids = [0, 999, 500, 7, 7]
    rc, rows, x1 = lookup(cl, ids)
    assert rc == 0 and np.array_equal(rows, bits[ids])
    assert cl.ex.pgw_ndm_lookup_left() == 7
    rc, rows, x2 = lookup(cl, [7])  # the same id again: another mask row, an unrelated masked vector
    assert rc == 0 and np.array_equal(rows[0], bits[7])
    a, b = np.frombuffer(x1, "<u4").reshape(5, -1), np.frombuffer(x2, "<u4").reshape(1, -1)
    assert not np.array_equal(a[3], a[4]) and not np.array_equal(a[3], b[0])
    arr = np.asarray([1] * 7, dtype=np.uint32)
    assert cl.ex.pgw_ndm_lookup_prepare(arr.ctypes.data, 7) == -4  # 6 rows left: never a mask twice

    def flip(y: bytes) -> bytes:
        raw = bytearray(y)
        raw[40] ^= 1
        return bytes(raw)

    cl, _ = fresh()
    rc, rows, _ = lookup(cl, [3], flip)
    assert rc == -1 and not rows.any()  # ring check: refused, nothing written
    arr = np.asarray([1], dtype=np.uint32)
    assert cl.ex.pgw_ndm_lookup_prepare(arr.ctypes.data, 1) == -5

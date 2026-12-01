"""The plain mask factory's segment path besides the product: the one-pass check-vector kernel
(``pgw_pks.vecmat_exact32``, AMX), the reuse of ``W r`` buffers across chunks and segments, and the helpers that
keep torch's thread pool out of the path. Everything must give the same segment as before."""

from __future__ import annotations

import sys

import numpy as np
import pytest
import torch

from pgw.core import BackendUnavailableError, IntegrityError, RingParams, ShapeError
from pgw.factory import MaskGenerator, generator, kernels
from pgw.factory.generator import _OutBuffers, _take_rows, _wipe
from pgw.factory.kernels import RingKernel, exact_vecmat, exact_vecmat_ok, native_ringmm_ok, prime_vecmat, ring_vecmat

from .conftest import FakeMaskStore, FakePack, reference_segment

pgw_pks = pytest.importorskip("pgw_pks")

K32 = RingParams.from_name("K32A12C27")
HAS_INTO = hasattr(pgw_pks, "ringmm_wrap32_into")
HAS_EXACT = hasattr(pgw_pks, "vecmat_exact32") and pgw_pks.vecmat_exact32_available()
needs_into = pytest.mark.skipif(not HAS_INTO, reason="pgw_pks without ringmm_wrap32_into (an older build)")
needs_exact = pytest.mark.skipif(not HAS_EXACT, reason="no AMX check-vector kernel on this CPU / build")
ALL_ISAS = ("scalar", "avx2", "avxvnni", "avx512vnni", "amx")
ISAS = sorted({pgw_pks.ringmm_isa(i) for i in ALL_ISAS}, key=ALL_ISAS.index) if hasattr(pgw_pks, "ringmm_isa") else []


@pytest.fixture(autouse=True)
def _fresh_probes() -> None:
    native_ringmm_ok.cache_clear()
    kernels._exact_vecmat_probe.cache_clear()


def _weight(gen: np.random.Generator, m: int, n: int) -> np.ndarray:
    w = gen.integers(-128, 128, (m, n), dtype=np.int64).astype(np.int8)
    w.flat[::7] = -128
    w.flat[3::11] = 127
    return w


# ---- the one-pass check-vector kernel -------------------------------------------------------------------------
@needs_exact
@pytest.mark.parametrize(("c", "m", "n"), [(1, 1, 1), (2, 63, 65), (3, 64, 64), (4, 129, 200), (5, 1000, 77),
                                             (9, 333, 1500), (16, 70, 31)])
def test_exact_vecmat_matches_integer_reference(c: int, m: int, n: int) -> None:
    """Exact integers for any uint32 vectors: odd shapes, more than four vectors (several passes), all-ones bytes,
    16-bit limbs and a zero vector (byte rows that are skipped); one and several threads."""
    gen = np.random.default_rng(c * 1000 + m + n)
    w = _weight(gen, m, n)
    x = gen.integers(0, 1 << 32, (c, m), dtype=np.uint64).astype(np.uint32)
    x[0] = 0xFFFFFFFF
    if c > 2:
        x[1] &= 0xFFFF
        x[2] = 0
    want = x.astype(object) @ w.astype(object)
    for threads in (1, 4):
        torch.set_num_threads(threads)
        got = exact_vecmat(x, torch.from_numpy(w))
        assert got.dtype == np.int64 and got.shape == (c, n)
        assert (got.astype(object) == want).all()


@needs_exact
def test_exact_vecmat_no_wrap_over_many_rows_and_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    """More weight rows than one flush of the int32 sums (512 steps of 64 rows), all bytes 255 against -128 / 127,
    and several column stripes: the exact value everywhere."""
    m, n = 64 * 512 + 190, 150
    x = np.full((2, m), 0xFFFFFFFF, dtype=np.uint32)
    for wv in (-128, 127):
        w = torch.full((m, n), wv, dtype=torch.int8)
        for stripe_kb in ("1", "512"):
            monkeypatch.setenv("PGW_VECMAT_STRIPE_KB", stripe_kb)
            assert (exact_vecmat(x, w) == 0xFFFFFFFF * wv * m).all()


@needs_exact
def test_exact_vecmat_gives_the_separate_kernels_values() -> None:
    """``u W8 mod p`` and ``u W8 mod 2^K`` taken from the exact sums equal :func:`prime_vecmat` / :func:`ring_vecmat`."""
    from pgw.core.freivalds import P31

    g = torch.Generator().manual_seed(5)
    for m, n in [(5, 7), (333, 130), (1500, 449)]:
        w = torch.randint(-128, 128, (m, n), dtype=torch.int8, generator=g)
        u = torch.randint(0, 1 << 32, (3, m), dtype=torch.int64, generator=g)
        up = torch.randint(0, P31, (2, m), dtype=torch.int64, generator=g)
        up[0] = P31 - 1
        sums = exact_vecmat(np.concatenate([u.numpy(), up.numpy()]).astype(np.uint32), w)
        for ring in (RingParams(32, 8), RingParams(24, 8)):
            assert np.array_equal(sums[:3] & ring.mask, ring_vecmat(u & ring.mask, w, ring).numpy())
        assert np.array_equal(np.mod(sums[3:], P31), prime_vecmat(up, w).numpy())


@needs_exact
def test_exact_vecmat_arguments_and_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    w = torch.zeros((4, 3), dtype=torch.int8)
    with pytest.raises(ShapeError):
        exact_vecmat(np.zeros((1, 5), dtype=np.uint32), w)
    with pytest.raises(ShapeError):
        exact_vecmat(np.zeros((1, 4), dtype=np.int64), w)
    with pytest.raises(ShapeError):
        exact_vecmat(np.zeros((1, 4), dtype=np.uint32), w.to(torch.int16))
    assert exact_vecmat_ok()
    for var in ("PGW_VECMAT_AMX", "PGW_VECMAT_NATIVE", "PGW_NATIVE"):
        monkeypatch.setenv(var, "0")
        assert not exact_vecmat_ok()
        with pytest.raises(BackendUnavailableError):
            exact_vecmat(np.zeros((1, 4), dtype=np.uint32), w)
        monkeypatch.delenv(var)
    assert exact_vecmat_ok()


@needs_exact
@pytest.mark.parametrize("bad", ["extreme", "random", "raises", "unavailable"])
def test_exact_vecmat_probe_rejects_a_wrong_kernel(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    real = pgw_pks.vecmat_exact32

    def fake(x: np.ndarray, w: np.ndarray, threads: int = 1) -> np.ndarray:
        if bad == "raises":
            raise RuntimeError("boom")
        out = real(x, w, threads)
        extreme = bool((x == 0xFFFFFFFF).all())
        if (bad == "extreme" and extreme) or (bad == "random" and not extreme and out.size > 1):
            out[-1, -1] += 1
        return out

    monkeypatch.setattr(pgw_pks, "vecmat_exact32", fake)
    if bad == "unavailable":
        monkeypatch.setattr(pgw_pks, "vecmat_exact32_available", lambda: False)
    assert not exact_vecmat_ok()
    # the generator then takes the separate check kernels and still makes the right segment
    monkeypatch.setenv("PGW_FACTORY_FUSED_CHECKS", "0")
    pack = FakePack(layers=1, seed=3)
    gen = MaskGenerator(pack, K32, device="cpu", backend="cpu_native")
    seed = bytes(range(32))
    ref = reference_segment(pack, K32, seed, 6, 2)
    for item in gen.generate(seed, 6, checks=2, chunk_slots=6):
        assert torch.equal(item.wr, ref[item.id.key][0]) and torch.equal(item.uw, ref[item.id.key][1])
    assert gen.last_stats.extra["checks"] == "separate"


def _collect(monkeypatch: pytest.MonkeyPatch, pack: FakePack, mode: str, check_field: str | None, self_check_rows: int,
             checks: int, backend: str = "cpu_native") -> tuple[list[torch.Tensor], str]:
    monkeypatch.setenv("PGW_FACTORY_FUSED_CHECKS", "1" if mode == "fused" else "0")
    monkeypatch.setenv("PGW_VECMAT_AMX", "0" if mode == "separate" else "1")
    gen = MaskGenerator(pack, K32, device="cpu", backend=backend, check_field=check_field,
                        self_check_rows=self_check_rows)
    out: list[torch.Tensor] = []
    for item in gen.generate(bytes(range(1, 33)), 13, checks=checks, chunk_slots=5):
        out.append(item.wr.clone())
        out.append(item.uw.clone() if item.uw is not None else torch.zeros(0))
    return out, str(gen.last_stats.extra["checks"])


@needs_exact
@pytest.mark.parametrize("check_field", [None, "p31"])
@pytest.mark.parametrize("self_check_rows", [8, -1, 0])
@pytest.mark.parametrize("backend", ["cpu_native", "cpu_f64"])
def test_generator_one_pass_checks_identical(monkeypatch: pytest.MonkeyPatch, check_field: str | None,
                                             self_check_rows: int, backend: str) -> None:
    """The check vectors from the one-pass kernel give the same segment (every ``W r`` chunk and ``u W8``) as the
    separate check kernels and as the pass fused into the product; the one-pass kernel is the default, is really
    used once per linear, and serves any CPU product backend."""
    pack = FakePack(layers=2, seed=6)
    calls: list[int] = []
    real = generator.exact_vecmat

    def counted(x: np.ndarray, w8: torch.Tensor) -> np.ndarray:
        calls.append(int(x.shape[0]))
        return real(x, w8)

    monkeypatch.setattr(generator, "exact_vecmat", counted)
    for checks in ([1, 2] if check_field else [0, 2, 3]):
        calls.clear()
        a, how = _collect(monkeypatch, pack, "one-pass", check_field, self_check_rows, checks, backend)
        nothing = checks == 0 and self_check_rows == 0
        assert how == ("separate" if nothing else "one-pass")
        assert len(calls) == (0 if nothing else len(pack.linear_specs())), (checks, calls)
        b, how_b = _collect(monkeypatch, pack, "separate", check_field, self_check_rows, checks, backend)
        assert how_b == "separate" and len(calls) == (0 if nothing else len(pack.linear_specs()))
        assert len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b, strict=True)), checks
        if backend == "cpu_native" and pgw_pks.ringmm_isa("auto") == "amx":
            c, how_c = _collect(monkeypatch, pack, "fused", check_field, self_check_rows, checks)
            assert how_c == ("separate" if nothing else "fused")
            assert all(torch.equal(x, y) for x, y in zip(a, c, strict=True)), checks


@needs_exact
def test_generator_default_check_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defaults: with the native AMX product kernel the check rows ride in its pass; any other CPU backend on an
    AMX host takes the one-pass kernel; the switches go back one step each."""
    monkeypatch.delenv("PGW_FACTORY_FUSED_CHECKS", raising=False)
    monkeypatch.delenv("PGW_VECMAT_AMX", raising=False)
    pack = FakePack(layers=1, seed=2)

    def how(backend: str) -> str:
        gen = MaskGenerator(pack, K32, device="cpu", backend=backend, check_field="p31")
        list(gen.generate(bytes(range(32)), 4, checks=1))
        return str(gen.last_stats.extra["checks"])

    amx = pgw_pks.ringmm_isa("auto") == "amx"
    assert how("cpu_native") == ("fused" if amx else "one-pass")
    assert how("cpu_f64") == "one-pass"
    monkeypatch.setenv("PGW_FACTORY_FUSED_CHECKS", "0")
    assert how("cpu_native") == "one-pass"
    monkeypatch.setenv("PGW_VECMAT_AMX", "0")
    assert how("cpu_native") == "separate"
    monkeypatch.setenv("PGW_RINGMM_ISA", "avx2")  # the fused pass needs the AMX path of the product
    monkeypatch.delenv("PGW_FACTORY_FUSED_CHECKS")
    monkeypatch.delenv("PGW_VECMAT_AMX")
    assert how("cpu_native") == "one-pass"


@needs_exact
@pytest.mark.parametrize("check_field", [None, "p31"])
@pytest.mark.parametrize("what", ["wr", "sums"])
def test_generator_one_pass_self_check_still_catches_faults(monkeypatch: pytest.MonkeyPatch, check_field: str | None,
                                                            what: str) -> None:
    """A wrong product, or a wrong ``v W8`` / ``u W8`` from the one-pass kernel, fails the output self-check exactly
    as with the separate kernels (the check compares ``W r . v`` with ``r . (v W8)`` on the finished chunk)."""
    if what == "wr":
        real_mm = RingKernel.matmul

        def faulty_mm(self: RingKernel, r: torch.Tensor, params: RingParams, out: torch.Tensor | None = None) -> object:
            wr = real_mm(self, r, params, out)
            wr[:, 1] ^= 1
            return wr

        monkeypatch.setattr(RingKernel, "matmul", faulty_mm)
    else:
        real = generator.exact_vecmat

        def faulty(x: np.ndarray, w8: torch.Tensor) -> np.ndarray:
            sums = real(x, w8)
            sums[-1, 0] += 1
            return sums

        monkeypatch.setattr(generator, "exact_vecmat", faulty)
    monkeypatch.setenv("PGW_FACTORY_FUSED_CHECKS", "0")
    gen = MaskGenerator(FakePack(layers=1, seed=7), K32, device="cpu", backend="cpu_native", check_field=check_field,
                        self_check_rows=-1)
    with pytest.raises(IntegrityError):
        list(gen.generate(bytes(range(32)), 9, checks=gen.checks_for(), chunk_slots=9))


# ---- W r written into the caller's buffer, and the buffer pool ---------------------------------------------------
@needs_into
@pytest.mark.parametrize("isa", ISAS)
@pytest.mark.parametrize(("b", "m", "n"), [(1, 1, 1), (17, 13, 33), (19, 203, 515), (40, 390, 1029)])
def test_ringmm_into_overwrites_every_element(isa: str, b: int, m: int, n: int) -> None:
    gen = np.random.default_rng(b + m + n)
    w = _weight(gen, m, n)
    r = gen.integers(0, 1 << 32, (b, n), dtype=np.int64)
    for k in (32, 27):
        want = pgw_pks.ringmm_wrap32(r, w, k, 3, isa)
        out = np.full((b, m), -0x0123456789ABCDEF, dtype=np.int64)  # stale contents must not survive
        assert pgw_pks.ringmm_wrap32_into(r, w, k, out, 3, isa) is None
        assert np.array_equal(out, want)
    with pytest.raises(ValueError, match="out must be"):
        pgw_pks.ringmm_wrap32_into(r, w, 32, np.zeros((b, m + 1), dtype=np.int64), 1, isa)
    if m > 1:
        with pytest.raises(ValueError, match="contiguous"):
            pgw_pks.ringmm_wrap32_into(r, w, 32, np.zeros((b, 2 * m), dtype=np.int64)[:, ::2], 1, isa)
    ro = np.zeros((b, m), dtype=np.int64)
    ro.setflags(write=False)
    with pytest.raises((ValueError, TypeError)):
        pgw_pks.ringmm_wrap32_into(r, w, 32, ro, 1, isa)


@needs_into
def test_ring_kernel_out_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    g = torch.Generator().manual_seed(4)
    w = torch.randint(-128, 128, (70, 300), dtype=torch.int8, generator=g)
    r = torch.randint(0, 1 << 32, (33, 300), dtype=torch.int64, generator=g)
    ring = RingParams(32, 8)
    kern = RingKernel(w, "cpu_native")
    assert kern.supports_out(ring) and not kern.supports_out(RingParams.from_name("K40A12"))
    assert not RingKernel(w, "cpu_f64").supports_out(ring)
    want = kern.matmul(r, ring)
    buf = torch.full((33, 70), -1, dtype=torch.int64)
    got = kern.matmul(r, ring, out=buf)
    assert got is buf and torch.equal(buf, want)
    for bad in (torch.zeros((33, 71), dtype=torch.int64), torch.zeros((33, 70), dtype=torch.int32),
                torch.zeros((33, 140), dtype=torch.int64)[:, ::2]):
        with pytest.raises(ShapeError):
            kern.matmul(r, ring, out=bad)
    with pytest.raises(BackendUnavailableError):
        RingKernel(w, "cpu_f64").matmul(r, ring, out=buf)
    if pgw_pks.ringmm_isa("auto") == "amx":
        monkeypatch.setenv("PGW_FACTORY_FUSED_CHECKS", "1")
        limbs = np.arange(2 * 70, dtype=np.int32).reshape(2, 70)
        wr0, sums0 = kern.matmul_checks(r, ring, limbs)
        buf.fill_(-1)
        wr1, sums1 = kern.matmul_checks(r, ring, limbs, out=buf)
        assert wr1 is buf and torch.equal(wr0, buf) and torch.equal(wr0, want) and np.array_equal(sums0, sums1)


def test_out_buffers_pool_limits() -> None:
    pool = _OutBuffers(max_bytes=8 * 100)
    assert pool.take(2, 5) is None and pool.fresh == 1
    a = torch.zeros((2, 5), dtype=torch.int64)
    assert pool.give(a) and pool.held_bytes == 80
    assert not pool.give(torch.zeros((2, 5), dtype=torch.int32))  # not a W r buffer
    assert not pool.give(torch.zeros((2, 10), dtype=torch.int64)[:, ::2])  # not contiguous
    assert not pool.give(torch.zeros((0, 5), dtype=torch.int64))
    assert not pool.give(torch.zeros((20, 5), dtype=torch.int64))  # over the byte budget
    assert pool.take(5, 2) is None
    assert pool.take(2, 5) is a and pool.reused == 1 and pool.held_bytes == 0
    small = _OutBuffers(max_bytes=1 << 20)
    kept = [small.give(torch.zeros((1, 3), dtype=torch.int64)) for _ in range(_OutBuffers.PER_SHAPE + 2)]
    assert kept == [True] * _OutBuffers.PER_SHAPE + [False, False]
    small.clear()
    assert small.held_bytes == 0 and small.take(1, 3) is None


@needs_into
@pytest.mark.parametrize("pipeline", [True, False])
def test_generator_reuses_output_buffers_across_segments(monkeypatch: pytest.MonkeyPatch, pipeline: bool) -> None:
    """After the first segment no product allocates its result (every ``W r`` goes into a pooled, zeroed buffer),
    the buffers go back zeroed, and every segment is still the reference segment."""
    monkeypatch.delenv("PGW_FACTORY_OUT_POOL_MB", raising=False)
    pack = FakePack(layers=2, seed=9)
    gen = MaskGenerator(pack, K32, device="cpu", backend="cpu_native", pipeline=pipeline)
    pool = gen._out_pool
    assert pool is not None
    store = FakeMaskStore()
    taken: list[bool] = []
    real = RingKernel.matmul

    def spy(self: RingKernel, r: torch.Tensor, params: RingParams, out: torch.Tensor | None = None) -> object:
        taken.append(out is not None)
        if out is not None:
            assert not bool(out.any())  # handed out zeroed
            out.fill_(-7)  # whatever is in it must be overwritten
        return real(self, r, params, out)

    monkeypatch.setattr(RingKernel, "matmul", spy)
    seeds = [bytes([i]) * 32 for i in (1, 2, 3)]
    for i, seed in enumerate(seeds):
        taken.clear()
        seg = store.segments[gen.generate_into_store(store, 11, checks=2, chunk_slots=4, seed=seed)]
        ref = reference_segment(pack, K32, seed, 11, 2)
        for key, (wr, uw) in ref.items():
            assert torch.equal(torch.cat(seg.wr[key]), wr) and torch.equal(seg.uw[key], uw)
        if i == 0:
            assert not all(taken)  # the pool starts empty
        else:
            assert all(taken), taken  # steady state: no product allocates its result
    assert pool.reused > 0 and pool.held_bytes > 0
    with pool._lock:
        assert all(not bool(t.any()) for held in pool._free.values() for t in held)  # kept zeroed


@needs_into
def test_generator_output_pool_can_be_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PGW_FACTORY_OUT_POOL_MB", "0")
    pack = FakePack(layers=1, seed=9)
    gen = MaskGenerator(pack, K32, device="cpu", backend="cpu_native")
    assert gen._out_pool is None
    store = FakeMaskStore()
    seed = bytes([5]) * 32
    seg = store.segments[gen.generate_into_store(store, 7, checks=2, seed=seed)]
    for key, (wr, uw) in reference_segment(pack, K32, seed, 7, 2).items():
        assert torch.equal(torch.cat(seg.wr[key]), wr) and torch.equal(seg.uw[key], uw)
    monkeypatch.setenv("PGW_FACTORY_OUT_POOL_MB", "many")
    with pytest.raises(Exception, match="PGW_FACTORY_OUT_POOL_MB"):
        MaskGenerator(pack, K32, device="cpu", backend="cpu_native")
    monkeypatch.delenv("PGW_FACTORY_OUT_POOL_MB")
    assert MaskGenerator(pack, K32, device="cpu", backend="cpu_f64")._out_pool is None  # the native kernel only


@needs_into
def test_failed_segment_leaves_no_products_in_the_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """A writer error aborts the segment: buffers that come back to the pool are zeroed, and a product that raised
    leaves its buffer zeroed and out of the pool."""
    pack = FakePack(layers=2, seed=4)
    gen = MaskGenerator(pack, K32, device="cpu", backend="cpu_native")
    store = FakeMaskStore()
    gen.generate_into_store(store, 9, checks=2, chunk_slots=3, seed=bytes([1]) * 32)
    store.fail_after = 3
    with pytest.raises(OSError, match="disk full"):
        gen.generate_into_store(store, 9, checks=2, chunk_slots=3, seed=bytes([2]) * 32)
    pool = gen._out_pool
    assert pool is not None
    with pool._lock:
        assert all(not bool(t.any()) for held in pool._free.values() for t in held)
    store.fail_after = None
    seen: list[torch.Tensor] = []
    real = RingKernel.matmul

    def boom(self: RingKernel, r: torch.Tensor, params: RingParams, out: torch.Tensor | None = None) -> object:
        if out is not None and not seen:
            real(self, r, params, out)
            seen.append(out)
            raise RuntimeError("kernel fault")
        return real(self, r, params, out)

    monkeypatch.setattr(RingKernel, "matmul", boom)
    with pytest.raises(RuntimeError, match="kernel fault"):
        gen.generate_into_store(store, 9, checks=2, chunk_slots=3, seed=bytes([3]) * 32)
    assert seen and not bool(seen[0].any())
    with pool._lock:
        assert all(t is not seen[0] for held in pool._free.values() for t in held)


# ---- helpers that stay off torch's thread pool ---------------------------------------------------------------------
def test_wipe_and_take_rows_match_torch() -> None:
    g = torch.Generator().manual_seed(1)
    t = torch.randint(0, 1 << 40, (9, 6), dtype=torch.int64, generator=g)
    idx = torch.tensor([7, 0, 3])
    rows = _take_rows(t, idx)
    assert torch.equal(rows, t.index_select(0, idx))
    rows.fill_(0)
    assert bool(t[7].any())  # a copy, as index_select gives
    for victim in (t.clone(), t.clone()[:, ::2], t.clone().to(torch.int32), torch.ones(0, 3)):
        _wipe(victim)
        assert not bool(victim.any())
    view_base = t.clone()
    _wipe(view_base[2:4])
    assert not bool(view_base[2:4].any()) and bool(view_base[0].any())


def test_early_writeback_hint_changes_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: object) -> None:
    """``PGW_MASKSTORE_EARLY_WRITEBACK=1``: the factory asks the kernel to start writing each linear's chunks; the
    committed segment holds the same masks, and the hint is off by default and after the writer closed."""
    from pathlib import Path

    from pgw.maskstore import FileKeyProvider, MaskStore, segment_io

    root = Path(str(tmp_path))
    pack = FakePack(layers=1, seed=8)
    seed = bytes([9]) * 32
    ref = reference_segment(pack, K32, seed, 6, 2)
    for i, on in enumerate((False, True)):
        monkeypatch.setattr(segment_io, "EARLY_WRITEBACK", on)
        store = MaskStore.open(root / f"store{i}", FileKeyProvider(root / f"kek{i}", create=True))
        hints: list[bool] = []
        real = segment_io.RawSegmentWriter.start_writeback

        def spy(self: segment_io.RawSegmentWriter, real: object = real, hints: list[bool] = hints) -> bool:
            hints.append(bool(real(self)))  # type: ignore[operator]
            return hints[-1]

        monkeypatch.setattr(segment_io.RawSegmentWriter, "start_writeback", spy)
        try:
            gen = MaskGenerator(pack, K32, device="cpu")
            gen.generate_into_store(store, 6, checks=2, seed=seed)
            assert len(hints) == len(pack.linear_specs())  # once per linear chunk
            assert not on or all(hints) or sys.platform != "linux"
            assert on or not any(hints)
            with store.reserve(pack.fingerprint, K32, 6) as res:
                for spec in pack.linear_specs():
                    _, wr = res.take(spec.id, 6)
                    assert torch.equal(wr, ref[spec.id.key][0])
        finally:
            monkeypatch.setattr(segment_io.RawSegmentWriter, "start_writeback", real)
            store.close()


def test_generator_logs_its_check_path_and_pool(monkeypatch: pytest.MonkeyPatch,
                                                caplog: pytest.LogCaptureFixture) -> None:
    """The factory's start-up log says how the check vectors are computed and how much it may keep for reuse, and
    the choice of backend says why: what the live log needs to show that the fast path is in use."""
    import logging

    monkeypatch.delenv("PGW_FACTORY_FUSED_CHECKS", raising=False)
    monkeypatch.delenv("PGW_VECMAT_AMX", raising=False)
    monkeypatch.delenv("PGW_FACTORY_OUT_POOL_MB", raising=False)
    pack = FakePack(layers=1, seed=2)
    with caplog.at_level(logging.INFO):
        gen = MaskGenerator(pack, K32, device="cpu", backend="auto", check_field="p31")
    lines = [rec.getMessage() for rec in caplog.records]
    want = kernels.check_path(gen.backend, K32)
    assert gen.check_path == want and want in ("fused", "one-pass", "separate")
    assert any(f"check vectors: {want}" in ln and "kept for reuse" in ln for ln in lines), lines
    if HAS_INTO and gen.backend == "cpu_native":
        assert any("up to 1024 MB" in ln for ln in lines)
    if pgw_pks.ringmm_isa("auto") == "amx":
        assert gen.backend == "cpu_native" and (want == "fused") == HAS_EXACT
        assert any("chosen for the whole segment" in ln for ln in lines)
    list(gen.generate(bytes(range(32)), 4, checks=1))
    assert gen.last_stats.extra["checks"] == want  # the log line told the truth
    monkeypatch.setenv("PGW_FACTORY_FUSED_CHECKS", "0")
    monkeypatch.setenv("PGW_VECMAT_AMX", "0")
    assert kernels.check_path("cpu_native", K32) == "separate"

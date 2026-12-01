"""The ``cpu_native`` plain-mask backend (``pgw_pks.ringmm_wrap32``): bit-exact ``W8 r mod 2^K`` on every ISA the CPU
has, against arbitrary-precision references, on random, extreme (``r`` all ones / ``2^31``, ``w`` all ``-128`` /
``127``) and odd-shaped operands; its start-up probe and backend selection; and end to end in the factory with both
check fields (ring and p31)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pgw.core import RING_K40_A12, BackendUnavailableError, RingParams, ringmm_reference
from pgw.factory import MaskGenerator, kernels
from pgw.factory.kernels import RingKernel, native_ringmm_ok, resolve_backend
from pgw.factory.mask_service import startup_check

from .conftest import FakePack

pgw_pks = pytest.importorskip("pgw_pks")
if not hasattr(pgw_pks, "ringmm_wrap32"):  # pragma: no cover - an older build
    pytest.skip("pgw_pks without ringmm_wrap32", allow_module_level=True)

CPU = torch.device("cpu")
K32 = RingParams.from_name("K32A12C27")
ALL_ISAS = ("scalar", "avx2", "avxvnni", "avx512vnni", "amx")
#: the ISAs this CPU runs (``ringmm_isa`` caps a name at the CPU's best; keep the distinct ones)
ISAS = sorted({pgw_pks.ringmm_isa(i) for i in ALL_ISAS}, key=ALL_ISAS.index)
# odd shapes: rows not a multiple of 8/16, weight rows leaving every tile remainder and crossing the 192-row
# accumulator block, inner dimensions odd and crossing the 512-wide k blocks
SHAPES = [(1, 1, 1), (3, 7, 5), (8, 16, 16), (17, 13, 33), (19, 203, 515), (40, 390, 1029), (33, 29, 4099)]


@pytest.fixture(autouse=True)
def _fresh_probe() -> None:
    native_ringmm_ok.cache_clear()


def _exact(r: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    return np.asarray(ringmm_reference(r, w, k))


def _weight(gen: np.random.Generator, m: int, n: int) -> np.ndarray:
    w = gen.integers(-128, 128, (m, n), dtype=np.int64).astype(np.int8)
    w.flat[::7] = -128
    w.flat[3::11] = 127
    return w


@pytest.mark.parametrize(("b", "m", "n"), SHAPES)
@pytest.mark.parametrize("k", [32, 27, 8])
def test_every_isa_random_exact(b: int, m: int, n: int, k: int) -> None:
    gen = np.random.default_rng(b * 1_000_003 + m * 1009 + n + k)
    w = _weight(gen, m, n)
    r = gen.integers(0, 1 << k, (b, n), dtype=np.int64)
    r.flat[::5] = (1 << k) - 1
    want = _exact(r, w, k)
    for isa in ISAS:
        for threads in (1, 3):
            got = pgw_pks.ringmm_wrap32(r, w, k, threads, isa)
            assert got.dtype == np.int64 and got.shape == (b, m)
            assert np.array_equal(got, want), (isa, threads)


@pytest.mark.parametrize("rv", [(1 << 32) - 1, 1 << 31, (1 << 31) - 1, (1 << 16) - 1, 1 << 15, (1 << 15) - 1, 0])
@pytest.mark.parametrize("wv", [-128, 127])
def test_every_isa_extreme_exact(rv: int, wv: int) -> None:
    b, m, n = 21, 37, 2051
    r = np.full((b, n), rv, dtype=np.int64)
    w = np.full((m, n), wv, dtype=np.int8)
    want = (rv * wv * n) % (1 << 32)
    for isa in ISAS:
        got = pgw_pks.ringmm_wrap32(r, w, 32, 2, isa)
        assert bool((got == want).all()), isa


def test_mixed_extremes_and_noncanonical_input() -> None:
    gen = np.random.default_rng(3)
    b, m, n = 18, 45, 777
    r = gen.choice(np.array([0, (1 << 32) - 1, 1 << 31, (1 << 31) - 1, 1 << 15], dtype=np.int64), (b, n))
    w = gen.choice(np.array([-128, 127, -127, 0], dtype=np.int64), (m, n)).astype(np.int8)
    want = _exact(r, w, 32)
    neg = r - (1 << 32)  # the same ring elements mod 2^32, as negative int64
    for isa in ISAS:
        assert np.array_equal(pgw_pks.ringmm_wrap32(r, w, 32, 4, isa), want), isa
        assert np.array_equal(pgw_pks.ringmm_wrap32(neg, w, 32, 1, isa), want), isa


#: block sizes of the AMX path (steps of 64 inner positions, row blocks of r per L1 group, weight rows per
#: accumulator block, rows of r per pass over the weight): tiny, uneven and larger than the operands
AMX_BLOCKINGS = [("1", "1", "32", "16"), ("3", "2", "64", "48"), ("2", "5", "32", "1000"), ("100", "3", "96", "32")]


@pytest.mark.skipif("amx" not in ISAS, reason="no AMX on this CPU")
@pytest.mark.parametrize("blocking", AMX_BLOCKINGS)
def test_amx_any_blocking_is_exact(monkeypatch: pytest.MonkeyPatch, blocking: tuple[str, str, str, str]) -> None:
    """The AMX path gives the same integers whatever its cache blocking: every dimension split unevenly (several
    passes over the rows of r, partial last tiles in rows, weight rows and inner positions), 1 and several threads."""
    for name, v in zip(("KS", "SG", "JC", "SC"), blocking, strict=True):
        monkeypatch.setenv(f"PGW_RINGMM_AMX_{name}", v)
    gen = np.random.default_rng(31)
    for b, m, n in [(1, 1, 1), (16, 32, 64), (17, 33, 65), (50, 70, 200), (33, 97, 449), (130, 31, 127)]:
        r = gen.integers(0, 1 << 32, (b, n), dtype=np.int64)
        r.flat[::5] = (1 << 32) - 1
        r.flat[1::9] = 0x80808080
        w = _weight(gen, m, n)
        for k in (32, 27):
            want = _exact(r, w, k)
            for threads in (1, 3):
                assert np.array_equal(pgw_pks.ringmm_wrap32(r, w, k, threads, "amx"), want), (b, m, n, k, threads)


@pytest.mark.skipif("amx" not in ISAS, reason="no AMX on this CPU")
def test_amx_default_blocking_many_rows_and_unaligned_weight() -> None:
    """Default blocking at shapes that exercise it: more rows of r than one pass takes (530 > 512 with a 2 MiB
    L2), several accumulator and inner blocks, and a weight whose rows are not cache-line aligned (a view one
    byte into a buffer, an inner dimension that is not a multiple of 64: the kernel packs it, the result is the
    same)."""
    gen = np.random.default_rng(32)
    b, m, n = 530, 2100, 1100
    r = gen.integers(0, 1 << 32, (b, n), dtype=np.int64)
    buf = np.zeros(m * n + 1, dtype=np.int8)
    w = buf[1:].reshape(m, n)
    w[:] = _weight(gen, m, n)
    assert w.ctypes.data % 64 != np.ascontiguousarray(_weight(gen, 1, 64)).ctypes.data % 64 or w.ctypes.data % 64
    want = np.asarray(pgw_pks.ringmm_wrap32(r, w, 32, 4, "avx2"))
    idx = gen.integers(0, b, 12)
    assert np.array_equal(want[idx], _exact(r[idx], w, 32))  # the comparison kernel against exact integers
    for threads in (1, 4):
        assert np.array_equal(pgw_pks.ringmm_wrap32(r, w, 32, threads, "amx"), want), threads
    assert np.array_equal(pgw_pks.ringmm_wrap32(r, w, 27, 2, "amx"), want & ((1 << 27) - 1))


def test_gate_times_a_wide_product(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """The native-versus-int8 gate times a production-sized pass (128 rows of r, a weight that leaves L2) and its
    log line says what it measured: shape, threads, the native kernel's instruction set and both rates."""
    import logging

    from pgw.core.ringmm import cpu_int8_available

    rows, m, n = kernels._GATE_SHAPE
    assert rows == 128 and m * n >= (32 << 20) and n >= 4096
    if not cpu_int8_available():
        pytest.skip("CPU torch._int_mm is not available here")
    monkeypatch.setattr(kernels, "_GATE_SHAPE", (16, 96, 128))  # the same code on a small product
    kernels._native_beats_int8.cache_clear()
    try:
        with caplog.at_level(logging.INFO, logger="pgw.factory.kernels"):
            assert kernels._native_beats_int8() in (True, False)
        line = next(rec.getMessage() for rec in caplog.records if "plain-mask K32 product" in rec.getMessage())
        assert "16 rows, 96 x 128 weight" in line and "GMAC/s" in line and "threads" in line
        # timed at the factory's thread count when the process was given one, and torch's count is put back
        before = torch.get_num_threads()
        monkeypatch.setenv("PGW_FACTORY_CPU_THREADS", "3")
        kernels._native_beats_int8.cache_clear()
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="pgw.factory.kernels"):
            kernels._native_beats_int8()
        assert any("3 threads" in rec.getMessage() for rec in caplog.records)
        assert torch.get_num_threads() == before
        assert f"isa {pgw_pks.ringmm_isa('auto')}" in line
    finally:
        kernels._native_beats_int8.cache_clear()


def test_environment_forces_the_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """``PGW_FACTORY_BACKEND`` replaces what ``auto`` resolves to on a CPU (not an explicit choice, not a wider ring
    than the native kernel takes); an unknown or unavailable name is an error, not a silent fallback."""
    from pgw.core import ConfigError

    monkeypatch.setattr(kernels, "cpu_int8_fast", lambda: False)
    monkeypatch.setenv(kernels.ENV_FACTORY_BACKEND, "cpu_f64")
    assert resolve_backend(CPU, "auto", k=32) == "cpu_f64"
    assert resolve_backend(CPU, "cpu_native") == "cpu_native"
    monkeypatch.setenv(kernels.ENV_FACTORY_BACKEND, "cpu_native")
    assert resolve_backend(CPU, "auto", k=32) == "cpu_native"
    assert resolve_backend(CPU, "auto", k=40) == "cpu_f64"
    monkeypatch.setenv(kernels.ENV_FACTORY_BACKEND, "auto")
    assert resolve_backend(CPU, "auto", k=32) == "cpu_native"
    monkeypatch.setenv(kernels.ENV_FACTORY_BACKEND, "gpu9")
    with pytest.raises(ConfigError):
        resolve_backend(CPU, "auto")
    monkeypatch.setenv(kernels.ENV_FACTORY_BACKEND, "cuda_int8")
    with pytest.raises(BackendUnavailableError):
        resolve_backend(CPU, "auto")
    monkeypatch.setenv(kernels.ENV_FACTORY_BACKEND, "cpu_native")
    monkeypatch.setenv("PGW_RINGMM_NATIVE", "0")
    native_ringmm_ok.cache_clear()
    with pytest.raises(BackendUnavailableError):
        resolve_backend(CPU, "auto")


def test_bad_arguments() -> None:
    r = np.zeros((2, 5), dtype=np.int64)
    w = np.zeros((3, 5), dtype=np.int8)
    with pytest.raises(ValueError):
        pgw_pks.ringmm_wrap32(r, np.zeros((3, 4), dtype=np.int8), 32)
    with pytest.raises(ValueError):
        pgw_pks.ringmm_wrap32(r, w, 33)
    with pytest.raises(ValueError):
        pgw_pks.ringmm_wrap32(r, w, 32, 1, "sse9")
    assert pgw_pks.ringmm_wrap32(np.zeros((0, 5), dtype=np.int64), w, 32).shape == (0, 3)
    assert not pgw_pks.ringmm_wrap32(np.zeros((2, 0), dtype=np.int64), np.zeros((3, 0), dtype=np.int8), 32).any()


def test_probe_passes_and_backend_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    assert native_ringmm_ok()
    assert resolve_backend(CPU, "cpu_native") == "cpu_native"
    monkeypatch.setattr(kernels, "cpu_int8_fast", lambda: False)  # a CPU without AMX
    assert resolve_backend(CPU, "auto") == "cpu_native"
    assert resolve_backend(CPU, "auto", k=32) == "cpu_native"
    assert resolve_backend(CPU, "auto", k=40) == "cpu_f64"  # wider rings: float64 (the native kernel is mod 2^32)
    monkeypatch.setattr(kernels, "cpu_int8_fast", lambda: True)  # an exact, fast torch._int_mm
    monkeypatch.setattr(kernels, "_native_isa", lambda: "avx512vnni")  # no AMX in the native kernel: the faster one
    monkeypatch.setattr(kernels, "_native_beats_int8", lambda: True)
    assert resolve_backend(CPU, "auto", k=32) == "cpu_native"
    assert resolve_backend(CPU, "auto", k=40) == "cpu_int8"
    monkeypatch.setattr(kernels, "_native_beats_int8", lambda: False)
    assert resolve_backend(CPU, "auto", k=32) == "cpu_int8"
    # the native AMX kernel wins the whole segment (check vectors in its pass) whatever a product probe would say,
    # and no product is timed
    monkeypatch.setattr(kernels, "_native_isa", lambda: "amx")

    def no_probe() -> bool:
        raise AssertionError("the product probe must not run when the native AMX kernel is available")

    monkeypatch.setattr(kernels, "_native_beats_int8", no_probe)
    assert resolve_backend(CPU, "auto", k=32) == "cpu_native"
    assert resolve_backend(CPU, "auto") == "cpu_native"
    assert resolve_backend(CPU, "auto", k=40) == "cpu_int8"  # wider rings never take the native kernel
    monkeypatch.setenv(kernels.ENV_FACTORY_BACKEND, "cpu_int8")  # still forceable
    assert resolve_backend(CPU, "auto", k=32) == "cpu_int8"
    monkeypatch.delenv(kernels.ENV_FACTORY_BACKEND)
    monkeypatch.setattr(kernels, "cpu_int8_fast", lambda: False)
    monkeypatch.setenv("PGW_RINGMM_NATIVE", "0")
    native_ringmm_ok.cache_clear()
    assert not native_ringmm_ok()
    assert resolve_backend(CPU, "auto") == "cpu_f64"
    with pytest.raises(BackendUnavailableError):
        resolve_backend(CPU, "cpu_native")


@pytest.mark.parametrize("bad", ["extreme", "random", "threads", "raises"])
def test_probe_rejects_an_inexact_kernel(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    real = pgw_pks.ringmm_wrap32

    def broken(r: np.ndarray, w: np.ndarray, k: int, threads: int = 1, isa: str = "auto") -> np.ndarray:
        out = real(r, w, k, threads, isa)
        if bad == "raises":
            raise RuntimeError("boom")
        if bad == "extreme" and int(w.flat[0]) == -128 and w.shape[0] == 13:
            out[0, 0] ^= 1  # a saturating kernel would get these wrong
        if bad == "random" and w.shape == (203, 1029) and k == 27:
            out[-1, -1] = (int(out[-1, -1]) + 1) % (1 << k)
        if bad == "threads" and threads == 1 and w.shape[0] == 400:
            out[3, 7] ^= 2
        return out

    class Fake:
        ringmm_isa = staticmethod(pgw_pks.ringmm_isa)
        ringmm_wrap32 = staticmethod(broken)

    monkeypatch.setattr(kernels, "_native_ringmm", lambda: Fake)
    assert not native_ringmm_ok()


@pytest.mark.parametrize(("b", "m", "n"), [(5, 9, 11), (33, 70, 300)])
@pytest.mark.parametrize("ring", [K32, RingParams(32, 8), RingParams(24, 8)])
def test_ring_kernel_native_exact(b: int, m: int, n: int, ring: RingParams) -> None:
    g = torch.Generator().manual_seed(b + m + n)
    w = torch.randint(-128, 128, (m, n), dtype=torch.int8, generator=g)
    w[0] = -128
    x = torch.randint(0, 1 << ring.k, (b, n), dtype=torch.int64, generator=g)
    x[0] = (1 << ring.k) - 1
    got = RingKernel(w, "cpu_native").matmul(x, ring)
    assert got.dtype == torch.int64 and got.shape == (b, m)
    assert got.numpy().tolist() == ringmm_reference(x, w, ring.k).tolist()
    assert torch.equal(got, RingKernel(w, "cpu_f64").matmul(x, ring))
    # a non-contiguous r (a column slice) gives the same result
    wide = torch.cat([x, x], dim=1)[:, :n]
    assert torch.equal(RingKernel(w, "cpu_native").matmul(wide, ring), got)


def test_ring_kernel_native_wide_ring_falls_back() -> None:
    g = torch.Generator().manual_seed(9)
    w = torch.randint(-128, 128, (12, 30), dtype=torch.int8, generator=g)
    x = torch.randint(0, 1 << 40, (7, 30), dtype=torch.int64, generator=g)
    got = RingKernel(w, "cpu_native").matmul(x, RING_K40_A12)
    assert got.numpy().tolist() == ringmm_reference(x, w, 40).tolist()


@pytest.mark.parametrize("check_field", [None, "p31"])
def test_generator_native_matches_f64(check_field: str | None) -> None:
    pack = FakePack(layers=2, seed=4)
    seed = bytes(range(32))

    def collect(backend: str) -> dict[str, list[torch.Tensor]]:
        gen = MaskGenerator(pack, K32, device="cpu", backend=backend, check_field=check_field)
        assert gen.backend == backend
        out: dict[str, list[torch.Tensor]] = {}
        for item in gen.generate(seed, 13, checks=gen.checks_for(), chunk_slots=5):
            out.setdefault(item.id.key, []).append(item.wr.clone())
            out.setdefault(item.id.key + "/uw", []).append(item.uw.clone() if item.uw is not None else torch.zeros(0))
        return out

    a, b = collect("cpu_native"), collect("cpu_f64")
    assert a.keys() == b.keys()
    for key in a:
        assert all(torch.equal(x, y) for x, y in zip(a[key], b[key], strict=True)), key


@pytest.mark.skipif("amx" not in ISAS, reason="no AMX on this CPU")
def test_matmul_checks_equals_the_separate_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """``RingKernel.matmul_checks``: the product is the plain product, and the sums give the same ``u W8`` as the
    check kernels: ring vectors modulo 2^32, prime-field vectors (two exact limbs) modulo p. Odd shapes, more rows
    of the weight than one 128-row partial sum covers, 1 and 4 threads."""
    from pgw.core.freivalds import P31
    from pgw.factory.kernels import prime_vecmat, ring_vecmat

    g = torch.Generator().manual_seed(3)
    tiny = RingKernel(torch.zeros((2, 2), dtype=torch.int8), "cpu_native")
    monkeypatch.setenv("PGW_FACTORY_FUSED_CHECKS", "0")
    assert not tiny.supports_checks(RingParams(32, 8))
    monkeypatch.delenv("PGW_FACTORY_FUSED_CHECKS")
    assert tiny.supports_checks(RingParams(32, 8)) == hasattr(pgw_pks, "vecmat_exact32")  # the default
    monkeypatch.setenv("PGW_FACTORY_FUSED_CHECKS", "1")
    ring = RingParams(32, 8)
    for b, m, n in [(3, 5, 7), (20, 333, 130), (17, 1500, 449)]:
        w = torch.randint(-128, 128, (m, n), dtype=torch.int8, generator=g)
        w[::3] = -128
        w[1::5] = 127
        r = torch.randint(0, 1 << 32, (b, n), dtype=torch.int64, generator=g)
        u = torch.randint(0, 1 << 32, (3, m), dtype=torch.int64, generator=g)
        u[0] = (1 << 32) - 1
        up = torch.randint(0, P31, (2, m), dtype=torch.int64, generator=g)
        up[0] = P31 - 1
        limbs = np.concatenate([u.numpy().astype(np.uint32).view(np.int32),
                                (up.numpy() & 0xFFFF).astype(np.int32), (up.numpy() >> 16).astype(np.int32)])
        kern = RingKernel(w, "cpu_native")
        assert kern.supports_checks(ring) and not kern.supports_checks(RING_K40_A12)
        assert not RingKernel(w, "cpu_f64").supports_checks(ring)
        for threads in (1, 4):
            torch.set_num_threads(threads)
            wr, sums = kern.matmul_checks(r, ring, limbs)
            assert torch.equal(wr, kern.matmul(r, ring))
            assert sums.dtype == np.int64 and sums.shape == (7, n)
            assert np.array_equal(sums[:3] & 0xFFFFFFFF, ring_vecmat(u, w, ring).numpy())
            got_p = np.mod(np.mod(sums[3:5], P31) + np.mod(sums[5:7], P31) * 65536, P31)
            assert np.array_equal(got_p, prime_vecmat(up, w).numpy())
            exact = up.numpy().astype(object) @ w.numpy().astype(object)  # the limbs' sums are exact integers
            assert (sums[3:5].astype(object) + sums[5:7].astype(object) * 65536 == exact).all()
    with pytest.raises(Exception, match="check rows"):
        kern.matmul_checks(r, ring, np.zeros((17, m), dtype=np.int32))


@pytest.mark.skipif("amx" not in ISAS, reason="no AMX on this CPU")
@pytest.mark.parametrize("check_field", [None, "p31"])
@pytest.mark.parametrize("self_check_rows", [8, -1, 0])
def test_generator_fused_checks_identical(monkeypatch: pytest.MonkeyPatch, check_field: str | None,
                                          self_check_rows: int) -> None:
    """The check vectors computed in the product's pass give the same segment (every ``W r`` chunk and ``u W8``) as
    the separate check kernels; the fused call is really used, once per linear."""
    pack = FakePack(layers=2, seed=6)
    seed = bytes(range(1, 33))
    calls: list[int] = []
    real = RingKernel.matmul_checks

    def counted(self: RingKernel, r: torch.Tensor, params: RingParams, limbs: np.ndarray,
                out: torch.Tensor | None = None) -> object:
        calls.append(int(limbs.shape[0]))
        return real(self, r, params, limbs, out)

    monkeypatch.setattr(RingKernel, "matmul_checks", counted)

    def collect(fused: str, checks: int) -> list[torch.Tensor]:
        monkeypatch.setenv("PGW_FACTORY_FUSED_CHECKS", fused)
        gen = MaskGenerator(pack, K32, device="cpu", backend="cpu_native", check_field=check_field,
                            self_check_rows=self_check_rows)
        out: list[torch.Tensor] = []
        for item in gen.generate(seed, 13, checks=checks, chunk_slots=5):
            out.append(item.wr.clone())
            out.append(item.uw.clone() if item.uw is not None else torch.zeros(0))
        return out

    for checks in ([1, 2] if check_field else [0, 2, 3]):
        calls.clear()
        a = collect("1", checks)
        want_calls = 0 if (checks == 0 and self_check_rows == 0) else len(pack.linear_specs())
        assert len(calls) == want_calls, (checks, calls)
        b = collect("0", checks)
        assert len(calls) == want_calls  # the separate path made none
        assert len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b, strict=True)), checks


@pytest.mark.skipif("amx" not in ISAS, reason="no AMX on this CPU")
@pytest.mark.parametrize("check_field", [None, "p31"])
@pytest.mark.parametrize("what", ["wr", "sums"])
def test_generator_fused_self_check_still_catches_faults(monkeypatch: pytest.MonkeyPatch, check_field: str | None,
                                                         what: str) -> None:
    """A wrong product, or a wrong ``v W8`` / ``u W8`` from the fused pass, fails the output self-check exactly as
    on the separate path (the check compares ``W r . v`` with ``r . (v W8)`` after the kernel returned)."""
    from pgw.core import IntegrityError

    real = RingKernel.matmul_checks

    def faulty(self: RingKernel, r: torch.Tensor, params: RingParams, limbs: np.ndarray,
               out: torch.Tensor | None = None) -> object:
        wr, sums = real(self, r, params, limbs, out)
        if what == "wr":
            wr[:, 1] ^= 1
        else:
            sums[-1, 0] += 1
        return wr, sums

    monkeypatch.setattr(RingKernel, "matmul_checks", faulty)
    monkeypatch.setenv("PGW_FACTORY_FUSED_CHECKS", "1")
    gen = MaskGenerator(FakePack(layers=1, seed=7), K32, device="cpu", backend="cpu_native", check_field=check_field,
                        self_check_rows=-1)
    with pytest.raises(IntegrityError):
        list(gen.generate(bytes(range(32)), 9, checks=gen.checks_for(), chunk_slots=9))


@pytest.mark.parametrize("check_field", [None, "p31"])
def test_startup_check_native(check_field: str | None) -> None:
    gen = MaskGenerator(FakePack(layers=1, seed=8), K32, device="cpu", backend="cpu_native", check_field=check_field)
    rep = startup_check(gen, rows=3, linears=0)
    assert rep.ok and rep.backend == "cpu_native" and not rep.mismatches


def test_cli_backend_choices_match_kernels() -> None:
    from pgw.factory.cli import _BACKENDS

    assert tuple(_BACKENDS) == kernels.FACTORY_BACKENDS

"""The fused schedule's first-use hint setup after 2026-12-01 (RunPod run 3: still running after 28 minutes).

* provider: ``H`` in row ranges of up to a whole computed block (``max_rows``), the wire form straight from the
  device planes, ``A`` and the weight kept per linear: the same bytes as before;
* client: blocks decoded on the fetch threads, the check next to the key switch, the next linear prepared ahead,
  and ``auto`` (the provider's ``H`` or this machine's own GEMM, whichever the timings favour): the same store,
  file for file, as the old pipeline and as a local build; a wrong ``H`` is still refused and nothing is stored.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pgw.core.errors import IntegrityError, ProtocolError
from pgw.hemask import pks
from pgw.provision import client as pc
from pgw.provision.hintcheck import encode_h56
from pgw.service import provision as sp
from pgw.service.provision import ProvisionService, a_rows, planes_h56

FP = "ab" * 32
SEEDS = (b"\x01" * 32, b"\x02" * 32)
MAC = b"k" * 32
#: three linears; the last one spans two of the provider's 2,048-row blocks
SPECS = {"0.a": (96, 64), "0.b": (64, 32), "1.c": (2112, 48)}


@pytest.fixture(scope="module")
def weights() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(5)
    return {k: rng.integers(-127, 128, size=mn, dtype=np.int8) for k, mn in SPECS.items()}


class _Session:
    """The provisioning session over an in-process :class:`ProvisionService` (CPU); counts requests by kind."""

    def __init__(self, weights: dict[str, np.ndarray], *, old_provider: bool = False, tamper: str | None = None):
        f2 = SimpleNamespace(linear_dims={k: tuple(w.shape) for k, w in weights.items()},
                             weight=lambda key: weights[key])
        self.svc = ProvisionService(SimpleNamespace(models=lambda: []), fused2=lambda: {FP: f2}, h_device="cpu")
        self.old_provider, self.tamper = old_provider, tamper
        self.calls: dict[str, int] = {"chunk": 0, "rows": 0}

    def request(self, method: str, path: str, json: Any = None) -> Any:
        if method == "DELETE":
            return None
        job = self.svc.create_job("t", FP, bytes.fromhex(json["a_seed"]), masked_head=False,
                                  linears=json["linears"])
        if self.old_provider:
            job.pop("max_rows")
        return SimpleNamespace(json=lambda: job)

    def get_bytes(self, path: str, **q: Any) -> bytes:
        jid = path.split("/")[2]
        if "rows" in q:
            self.calls["rows"] += 1
            data = self.svc.h_rows("t", jid, str(q["linear"]), int(q["row0"]), int(q["rows"]))
        else:
            self.calls["chunk"] += 1
            data = self.svc.h_chunk("t", jid, str(q["linear"]), int(q["chunk"]))
        if self.tamper == q["linear"] and (int(q.get("row0", 0)) > 0 or int(q.get("chunk", 0)) > 0):
            data = bytes([data[0] ^ 1]) + data[1:]  # one bit of one entry of H, in a later block
        return data


def _files(root: Path) -> dict[str, str]:
    d = next(root.glob("*-n8192"))
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(d.glob("*.npy"))}


def _meta(root: Path) -> dict[str, Any]:
    out: dict[str, Any] = json.loads((next(root.glob("*-n8192")) / "meta.json").read_text())
    return out


def test_planes_h56_is_the_old_wire_form() -> None:
    from pgw.hemask.fastmm import planes_to_u64

    planes = np.random.default_rng(1).integers(-128, 128, size=(64, 8, 96), dtype=np.int8)
    planes[0] = -128
    planes[1] = 127
    want = encode_h56(planes_to_u64(planes) & np.uint64((1 << 56) - 1))
    assert planes_h56(planes) == want
    with pytest.raises(Exception, match="planes"):
        planes_h56(planes[:, :7])


def test_a_rows_threaded_equals_the_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("pgw.core.cpus.available_cpus", lambda: 3)
    for n in (16, 48, 1040):
        want = pks.a_mlwe_rows(pks.public_ring_rows(SEEDS[0], n, "x"))
        assert np.array_equal(a_rows(SEEDS[0], n, "x"), want)
    monkeypatch.setenv("PGW_PROVISION_A_NATIVE", "0")
    assert np.array_equal(a_rows(SEEDS[0], 1040, "x"), pks.a_mlwe_rows(pks.public_ring_rows(SEEDS[0], 1040, "x")))


def test_row_ranges_equal_chunks_and_are_bounded(weights: dict[str, np.ndarray]) -> None:
    s = _Session(weights)
    job = s.svc.create_job("t", FP, SEEDS[0], masked_head=False, linears=None)
    assert job["max_rows"] == 2048 and job["rows_per_chunk"] == 256  # older clients keep using chunks
    jid = job["job"]
    whole = b"".join(s.svc.h_chunk("t", jid, "1.c", i) for i in range(-(-2112 // 256)))
    assert len(whole) == 2112 * 4096 * 7
    per = 4096 * 7
    assert s.svc.h_rows("t", jid, "1.c", 0, 2048) == whole[:2048 * per]
    assert s.svc.h_rows("t", jid, "1.c", 2048, 64) == whole[2048 * per:]
    assert s.svc.h_rows("t", jid, "1.c", 96, 32) == whole[96 * per:128 * per]
    blocks = s.svc.h_blocks_computed
    assert s.svc.h_rows("t", jid, "1.c", 1024, 1024) == whole[1024 * per:2048 * per]
    assert s.svc.h_blocks_computed == blocks  # a block is computed once, however it is read
    for row0, rows in ((0, 2112), (2016, 64), (8, 32), (0, 40), (0, 0)):
        with pytest.raises(ProtocolError):
            s.svc.h_rows("t", jid, "1.c", row0, rows)
    with pytest.raises(sp.NotFoundError):
        s.svc.h_rows("t", jid, "1.c", 2112, 32)
    # the weight and A are fetched once per linear, not once per block
    assert s.svc._jobs[jid].w_cache[0] == "1.c" and s.svc._jobs[jid].a_cache[0] == "1.c"  # type: ignore[index]


def test_device_operand_is_released_when_the_last_job_ends(weights: dict[str, np.ndarray]) -> None:
    """``A``'s bytes stay on the device between the blocks of a linear; once no hint job is left they are dropped."""
    s = _Session(weights)
    released: list[int] = []
    s.svc._gpu = SimpleNamespace(release=lambda: released.append(1))
    a = s.svc.create_job("t", FP, SEEDS[0], masked_head=False, linears=None)["job"]
    b = s.svc.create_job("t", FP, SEEDS[0], masked_head=False, linears=None)["job"]
    s.svc.delete_job("t", a)
    assert released == []  # another job may be between two blocks
    s.svc.delete_job("t", b)
    assert released == [1]
    c = s.svc.create_job("t", FP, SEEDS[0], masked_head=False, linears=None)["job"]
    s.svc._jobs[c].last_used -= s.svc.job_ttl_s + 1
    s.svc._expire()  # an abandoned job expires: the same
    assert released == [1, 1] and not s.svc._jobs


def test_pipeline_auto_and_old_way_build_the_same_store(weights: dict[str, np.ndarray], tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    from pgw.hemask.pks_backend import PKSHintStore

    # the reference: a local build with the same seeds (what hint="local" writes)
    ref = PKSHintStore.write(tmp_path / "ref", FP, SEEDS[0], SEEDS[1],
                             (pc._local_linear(k, weights[k], SEEDS[0]) for k in SPECS))
    ref.close()
    want = _files(tmp_path / "ref")
    assert set(want) == {f"{k}.npy" for k in SPECS}

    # before: 256-row chunk requests, every stage after the other
    monkeypatch.setenv(pc.ENV_HINT_PIPELINE, "0")
    old = _Session(weights)
    st = pc.ensure_provider_hint(tmp_path / "old", FP, SPECS, weights, old, mac_key=MAC, _seeds=SEEDS)
    assert st["built"] == 1.0 and old.calls == {"chunk": 1 + 1 + 9, "rows": 0}
    assert _files(tmp_path / "old") == want

    # after: whole blocks per request (3 linears: 1 + 1 + 2 requests), stages overlapped
    monkeypatch.delenv(pc.ENV_HINT_PIPELINE)
    new = _Session(weights)
    st = pc.ensure_provider_hint(tmp_path / "new", FP, SPECS, weights, new, mac_key=MAC, _seeds=SEEDS)
    assert new.calls == {"chunk": 0, "rows": 4} and st["provider_linears"] == 3 and "local_linears" not in st
    assert st["h_bytes"] == sum(m for m, _ in SPECS.values()) * 4096 * 7 and st["verify_s"] > 0
    assert _files(tmp_path / "new") == want
    assert _meta(tmp_path / "new")["source"] == "provider-verified"

    # a provider from before the change (no max_rows): the new client falls back to its chunks
    legacy = _Session(weights, old_provider=True)
    pc.ensure_provider_hint(tmp_path / "legacy", FP, SPECS, weights, legacy, mac_key=MAC, _seeds=SEEDS)
    assert legacy.calls == {"chunk": 11, "rows": 0} and _files(tmp_path / "legacy") == want

    # auto: the first linear from the provider, the second on this machine, then by the timings; same store
    monkeypatch.setattr(pc, "_local_gemm_fast", lambda: True)
    auto = _Session(weights)
    st = pc.ensure_provider_hint(tmp_path / "auto", FP, SPECS, weights, auto, mac_key=MAC, auto=True, _seeds=SEEDS)
    assert st["provider_linears"] >= 1 and st["local_linears"] >= 1
    assert st["provider_linears"] + st["local_linears"] == 3
    assert _files(tmp_path / "auto") == want
    meta = _meta(tmp_path / "auto")
    assert meta["source"] == "provider-verified+local" and meta["check"]["soundness_bits"] >= 40
    # a machine without the exact int8 kernels never builds locally under auto
    monkeypatch.setattr(pc, "_local_gemm_fast", lambda: False)
    st = pc.ensure_provider_hint(tmp_path / "auto2", FP, SPECS, weights, _Session(weights), mac_key=MAC, auto=True,
                                 _seeds=SEEDS)
    assert "local_linears" not in st and _files(tmp_path / "auto2") == want
    # a complete store is found, not rebuilt
    again = _Session(weights)
    st = pc.ensure_provider_hint(tmp_path / "new", FP, SPECS, weights, again, mac_key=MAC)
    assert st["built"] == 0.0 and again.calls == {"chunk": 0, "rows": 0}


@pytest.mark.parametrize("pipeline", ["0", "1"])
def test_a_wrong_h_is_refused_and_nothing_is_stored(weights: dict[str, np.ndarray], tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch, pipeline: str) -> None:
    """One flipped bit in a later block of the last linear: the check of that linear fails after its last block,
    whichever thread ran it, and no store appears (the build directory is removed)."""
    monkeypatch.setenv(pc.ENV_HINT_PIPELINE, pipeline)
    with pytest.raises(IntegrityError, match="failed the 41-bit check"):
        pc.ensure_provider_hint(tmp_path / "h", FP, SPECS, weights, _Session(weights, tamper="1.c"), mac_key=MAC,
                                _seeds=SEEDS)
    assert not list((tmp_path / "h").glob("*-n8192")) and not list((tmp_path / "h").glob("*building*"))


def test_auto_follows_the_measured_rates(weights: dict[str, np.ndarray], monkeypatch: pytest.MonkeyPatch) -> None:
    """The choice per linear: provider first, local second, then the smaller of provider seconds per row and local
    seconds per row scaled by the linear's inputs."""
    specs = {f"{i}.x": (64, 32 if i % 2 else 64) for i in range(6)}
    ws = {k: np.ones(mn, dtype=np.int8) for k, mn in specs.items()}
    monkeypatch.setattr(pc, "_local_gemm_fast", lambda: True)
    clock = {"t": 0.0}
    monkeypatch.setattr(pc.time, "perf_counter", lambda: clock["t"])
    seen: list[str] = []

    def local(key: str, w: np.ndarray, a_seed: bytes) -> Any:
        seen.append(key)
        return SimpleNamespace(key=key)

    monkeypatch.setattr(pc, "_local_linear", local)

    class Ck:
        def __init__(self, *a: Any) -> None:
            pass

        def add_weights(self, *a: Any) -> None:
            pass

        def wipe(self) -> None:
            pass

    monkeypatch.setattr("pgw.provision.hintcheck.LinearHCheck", Ck)
    ph = SimpleNamespace(pipeline=True, info={k: {"m": m, "n": n} for k, (m, n) in specs.items()})
    stats: dict[str, float] = {"verify_s": 0.0}
    gen = pc._provider_items(specs, pc._ArrayWeights(ws), SEEDS[0], ph, None, stats, auto=True)  # type: ignore[arg-type]
    # seconds each linear takes: the provider 6.4 s for 64 rows (0.1 s/row); local 3.2 s at n = 32 (0.05 s/row,
    # i.e. 0.1 s/row at n = 64): local wins only for the narrow linears
    cost = {"provider": 6.4, "local32": 3.2, "local64": 12.8}
    paths = []
    for i, item in enumerate(gen):
        path = "local" if getattr(item, "blocks", None) is None else "provider"
        paths.append(path)
        clock["t"] += cost["provider"] if path == "provider" else cost[f"local{specs[f'{i}.x'][1]}"]
    assert paths == ["provider", "local", "provider", "local", "provider", "local"]
    assert stats["provider_linears"] == 3 and stats["local_linears"] == 3 and seen == ["1.x", "3.x", "5.x"]

    # the source not in use is timed again every 8 linears on a short linear (never on a long one), so a first
    # sample that included a warm-up does not decide the whole build: here the provider's first linear took 100x
    # its real time; it is timed again 8 linears later and its real time replaces the estimate
    specs = {f"{i}.y": (64 if i != 8 else 16384, 32) for i in range(20)}
    ws = {k: np.ones(mn, dtype=np.int8) for k, mn in specs.items()}
    ph = SimpleNamespace(pipeline=True, info={k: {"m": m, "n": n} for k, (m, n) in specs.items()})
    stats = {"verify_s": 0.0}
    gen = pc._provider_items(specs, pc._ArrayWeights(ws), SEEDS[0], ph, None, stats, auto=True)  # type: ignore[arg-type]
    paths = []
    for i, item in enumerate(gen):
        path = "local" if getattr(item, "blocks", None) is None else "provider"
        paths.append(path)
        rows = specs[f"{i}.y"][0]
        clock["t"] += (640.0 if i == 0 else 0.1 * rows) if path == "provider" else 0.2 * rows
    # linear 8 has 16,384 rows: too long for a probe, so the provider is timed again on linear 9 (0.1 s per row
    # against the local 0.2) and serves from there on; the local source is timed again 8 linears after its last
    # use (linear 16) and stays the slower one
    assert [i for i, p in enumerate(paths) if p == "local"] == [1, 2, 3, 4, 5, 6, 7, 8, 16], paths


def test_gpu_hint_planes_keep_a_per_linear() -> None:
    """The device hint operand (run on the CPU here) keeps ``A``'s bytes while the same array is passed: the
    provider's row blocks of one linear; another ``A`` replaces them. Same planes as the CPU reference."""
    torch = pytest.importorskip("torch")
    from pgw.core.ringmm import cpu_int8_available
    from pgw.hemask.hint_gpu import GpuHintPlanes, cpu_planes

    if not cpu_int8_available() or not hasattr(torch, "_int_mm"):
        pytest.skip("no exact CPU int8 GEMM here")
    rng = np.random.default_rng(3)
    g = GpuHintPlanes("cpu")
    a1 = rng.integers(0, 2**63, size=(64, 96), dtype=np.uint64)
    a2 = rng.integers(0, 2**63, size=(64, 96), dtype=np.uint64)
    w = rng.integers(-128, 128, size=(96, 64), dtype=np.int8)
    assert np.array_equal(g(w[:32], a1), cpu_planes(w[:32], a1))
    held = g._a
    assert np.array_equal(g(w[32:], a1), cpu_planes(w[32:], a1)) and g._a is held  # not laid out again
    assert np.array_equal(g(w[:32], a2), cpu_planes(w[:32], a2)) and g._a is not held
    g.release()
    assert g._a is None and g._a_src is None

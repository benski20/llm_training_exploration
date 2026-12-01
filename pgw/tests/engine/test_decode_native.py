"""The native decode driver (``PGW_DECODE_NATIVE``): a decode pass's decoder layers in one native call per pass
(``pgw_fast.DecodeDriver``) on the native float path and the native per-trip path. Exact: the same logits as
the plain reference with the same native float ops, the same provider payloads (bytes, order) and the same
noise statistics as without the driver; over a native lane channel, refusals and a broken connection fall back
with the same request; tampering raises ``IntegrityError``; rows stay single use; default off.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import pytest
import torch

from pgw.core import native
from pgw.core.errors import IntegrityError
from pgw.core.ring import DEFAULT_RING
from pgw.engine import InMemoryPack, LocalComputeClient, MaskedBackend, PlainBackend, TransformerModel
from pgw.engine import decode_native as dn
from pgw.observability.noise import OutboundNoiseMonitor
from pgw.wire.messages import ComputeResponse, ComputeResult
from tests.engine import test_model_hooks as hooks
from tests.engine.test_trip_engine import _masked, _same
from tests.engine.test_trip_native import _Seeded, _Store, p31_template, store_template  # noqa: F401  (fixtures)

pytestmark = pytest.mark.skipif(not native.native_available("DecodeDriver", "TripLease", "float_rope_attend"),
                                reason="pgw_fast without the native decode driver")


def _plain_native(pack: Any) -> dict[str, torch.Tensor]:
    model = TransformerModel(pack, PlainBackend(pack, DEFAULT_RING))
    model.set_float_ops("native")
    try:
        return hooks.scenario_run(model, pack, "sync", False)
    finally:
        model.close()


@pytest.fixture(scope="module")
def ref_native(qwen_pack: InMemoryPack) -> dict[str, torch.Tensor]:
    return _plain_native(qwen_pack)


def _run(pack: Any, template: Path, monkeypatch: pytest.MonkeyPatch, driver: bool, client: Any = None,
         noise_async: bool = False, layers_per_call: int = 0,
         on_failure: Any = None, windows: tuple[int, int] = (5, 3), **kw: Any) -> tuple[dict[str, torch.Tensor], list[Any], Any, Any]:
    monkeypatch.setenv("PGW_TRIP_FAST", "1")
    monkeypatch.setenv("PGW_TRIP_NATIVE", "1")
    monkeypatch.setenv("PGW_NOISE_ASYNC_SAMPLED", "1" if noise_async else "0")
    monkeypatch.setenv("PGW_DECODE_NATIVE", "1" if driver else "0")
    monkeypatch.setenv("PGW_DECODE_NATIVE_LAYERS", str(layers_per_call))
    st = _Store(template, pack)
    monkeypatch.setattr(hooks, "_res", lambda p, n, seed: st.windowed(n, *windows))
    client = client or LocalComputeClient(pack, record=True)
    noise = kw.pop("noise", None) or _Seeded()
    model = _masked(pack, client=client, trip_engine=True, sync_trips=True, noise_monitor=noise, **kw)
    model.set_float_ops("native")
    be = model.backend
    be.freivalds_rate = 1.0
    be.on_integrity_failure = on_failure
    passes = []
    real = dn.NativeDecode.run

    def spy(self: Any, s: Any) -> None:
        passes.append(int(s.hs[0].shape[0]))
        real(self, s)

    monkeypatch.setattr(dn.NativeDecode, "run", spy)
    try:
        assert be.decode_native == driver
        out = hooks.scenario_run(model, pack, "sync", True)
        be._join_noise()
        be.join_checks()
    finally:
        model.close()
        st.close()
    rep = noise.report()
    stats = (rep.calls, rep.sampled_calls, rep.samples, rep.rows_checked, rep.duplicate_rows, rep.windows)
    sent = [(lid, tuple(x.shape), x.numpy().tobytes()) for lid, x in getattr(client, "received", [])]
    return out, sent, stats, (passes, be.stats.snapshot())


def test_default_off(qwen_pack: InMemoryPack, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PGW_DECODE_NATIVE", raising=False)
    monkeypatch.setenv("PGW_TRIP_FAST", "1")
    monkeypatch.setenv("PGW_TRIP_NATIVE", "1")
    be = MaskedBackend(qwen_pack, None, LocalComputeClient(qwen_pack), DEFAULT_RING, qwen_pack.fingerprint,
                       trip_engine=True)
    assert be.trip_native and not be.decode_native


@pytest.mark.parametrize(("noise_async", "per_call"), [(False, 0), (True, 1)])
def test_driver_equals_plain_and_bytes_identical(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                                 monkeypatch: pytest.MonkeyPatch, ref_native: dict[str, torch.Tensor],
                                                 noise_async: bool, per_call: int) -> None:
    """No native channel (a local client): the driver hands each trip back after its native prepare and
    continues with its output. Same logits as plain, same payloads and noise statistics as without it."""
    base, base_sent, base_stats, _ = _run(qwen_pack, store_template, monkeypatch, False, noise_async=noise_async)
    _same(ref_native, base)
    out, sent, stats, (passes, snap) = _run(qwen_pack, store_template, monkeypatch, True, noise_async=noise_async,
                                            layers_per_call=per_call)
    _same(ref_native, out)  # masked == plain, bit for bit
    assert passes and max(passes) <= dn.MAX_ROWS
    assert sent == base_sent  # byte-identical provider payloads, same order
    assert stats == base_stats  # same noise draws and statistics
    assert snap["integrity_failures"] == 0


class _Lane:
    """A native-lane client over the reference lane server (tests.engine.test_trip_engine._LaneLocal)."""

    def __init__(self, pack: Any, d: str, faults: str = ""):
        from pgw.wire.lane import LaneComputeClient, LaneConfig
        from tests.engine.test_trip_engine import _LaneLocal

        self.local = _LaneLocal(pack, d)
        if faults == "refuse":
            self.local.lane.refuse_next = [8, 8]
        elif faults == "drop":
            self.local.lane.drop_next = 1
        self.client = LaneComputeClient(self.local, LaneConfig(native=False if faults == "pychan" else None))

    def payloads(self) -> list[Any]:
        return [(h["linear"], h["rows"], body) for h, body in self.local.lane.trips]


@pytest.mark.parametrize("faults", ["", "refuse", "drop", "pychan"])
def test_driver_over_the_native_lane(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                     monkeypatch: pytest.MonkeyPatch, ref_native: dict[str, torch.Tensor],
                                     faults: str) -> None:
    from pgw.wire.lane import native_channel_class

    if native_channel_class() is None:
        pytest.skip("pgw_fast without the native lane channel")
    runs = []
    for driver in (False, True):
        with tempfile.TemporaryDirectory(prefix="pgwd") as d:
            lane = _Lane(qwen_pack, d, faults)
            try:
                out, _, stats, (passes, snap) = _run(qwen_pack, store_template, monkeypatch, driver, client=lane.client)
                lane_payloads = lane.payloads()
                regular = [x.numpy().tobytes() for _, x in lane.local.received]
                reasons = dict(lane.client.lane_stats.fallback_reasons)
                trips = lane.client.lane_stats.trips
            finally:
                lane.client.close()
            _same(ref_native, out)
            assert snap["integrity_failures"] == 0
            assert trips > 0 or faults == "drop"
            if driver:
                assert passes
                if faults == "pychan":  # a Python channel: every trip handed back, sent on the ordinary lane path
                    assert not lane.client.lane_eligible_for_driver
            if faults == "refuse":
                assert reasons.get("status:BUSY") == 2
            if faults == "drop":
                assert reasons.get("error:OSError") == 1
            runs.append((lane_payloads, regular, stats, trips))
    # the same bytes reached the provider in the same order (lane and regular path), same noise statistics
    assert runs[1][0] == runs[0][0]
    assert runs[1][1] == runs[0][1]
    assert runs[1][2] == runs[0][2]
    assert runs[1][3] == runs[0][3]


def test_next_trips_pad_asked_for_as_a_trip_leaves(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                                   monkeypatch: pytest.MonkeyPatch,
                                                   ref_native: dict[str, torch.Tensor]) -> None:
    """Over a native lane the driver asks the ``r`` helper for the next trip's one-time pad as each trip's request
    leaves (``PGW_TRIP_R_NEXT``, default on) instead of every lease scheduling its own next row a token ahead: the
    same keystream of the same rows, so the logits equal the plain reference and the provider receives the same
    bytes in the same order with the same noise statistics either way; pads derived ahead are used. By default
    (``PGW_TRIP_R_WAIT``) the decode thread derives that pad itself inside the trip's wait, after the request has
    left; ``PGW_TRIP_R_WAIT=0`` hands it to the helper thread: the same bytes again."""
    from pgw.core.native import fast
    from pgw.wire.lane import native_channel_class

    if native_channel_class() is None:
        pytest.skip("pgw_fast without the native lane channel")
    runs = []
    for mode, wait in (("0", "1"), ("1", "0"), ("1", "1")):
        monkeypatch.setenv("PGW_TRIP_R_NEXT", mode)
        monkeypatch.setenv("PGW_TRIP_R_WAIT", wait)
        with tempfile.TemporaryDirectory(prefix="pgwd") as d:
            lane = _Lane(qwen_pack, d)
            try:
                fast.decode_phase_ns(True)
                out, _, stats, (passes, snap) = _run(qwen_pack, store_template, monkeypatch, True, client=lane.client)
                ph = fast.decode_phase_ns(True)
                runs.append((lane.payloads(), [x.numpy().tobytes() for _, x in lane.local.received], stats,
                             lane.client.lane_stats.trips, int(ph[25]), int(ph[26])))
            finally:
                lane.client.close()
            _same(ref_native, out)
            assert passes and snap["integrity_failures"] == 0
    assert runs[1][:4] == runs[0][:4] == runs[2][:4]
    assert runs[1][5] == runs[0][5] == runs[2][5] > 0  # the same prepares
    assert runs[1][4] > 0  # pads asked for by the driver were ready and used
    assert runs[2][4] > 0  # ... and the ones the decode thread derived inside the wait


@pytest.mark.parametrize("min_work", ["1", "0"])
def test_attention_threads_chosen_by_work_keep_the_bits(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                                        monkeypatch: pytest.MonkeyPatch,
                                                        ref_native: dict[str, torch.Tensor], min_work: str) -> None:
    """The driver's attention uses the pool once a pass attends over enough query-head elements
    (``PGW_ATTN_MIN_WORK``; 1: every pass of this small model, 0: never below the context rule): the logits are
    the plain reference's and the provider payloads those of the driver without it."""
    _base, base_sent, base_stats, _ = _run(qwen_pack, store_template, monkeypatch, False)
    monkeypatch.setenv("PGW_ATTN_MIN_WORK", min_work)
    out, sent, stats, (passes, snap) = _run(qwen_pack, store_template, monkeypatch, True)
    _same(ref_native, out)
    assert passes and sent == base_sent and stats == base_stats and snap["integrity_failures"] == 0


class _Tamper(LocalComputeClient):
    def __init__(self, pack: Any, after: int):
        super().__init__(pack, record=True)
        self.after = after
        self.n = 0

    def compute_sync(self, request: Any) -> Any:
        r = super().compute_sync(request)
        self.n += 1
        if self.n != self.after:
            return r
        it = r.items[0]
        y = bytearray(it.y_hat)
        y[0] ^= 1
        return ComputeResponse(r.request_id, (ComputeResult(it.linear, it.rows, bytes(y)),))


@pytest.mark.parametrize("defer", [False, True])
def test_tamper_raises_and_rows_single_use(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                           monkeypatch: pytest.MonkeyPatch, defer: bool) -> None:
    """A tampered result in a driver pass (deferred and synchronous checks) raises IntegrityError; every
    payload sent was built from a fresh row (no row reused under the fault)."""
    monkeypatch.setenv("PGW_DEFERRED_CHECK", "1" if defer else "0")
    for after in (10, 13, 20):  # trips of 1-row decode passes (the driver's; pass 1 is the prompt)
        client = _Tamper(qwen_pack, after)
        with pytest.raises(IntegrityError):
            _run(qwen_pack, store_template, monkeypatch, True, client=client)
        payloads = [x.numpy().tobytes() for _, x in client.received]
        assert len(set(payloads)) == len(payloads)


@pytest.mark.parametrize("defer", [False, True])
def test_tamper_on_the_native_lane(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                   monkeypatch: pytest.MonkeyPatch, defer: bool) -> None:
    """A tampered lane reply finished inside the driver (synchronous or native deferred check) raises
    IntegrityError, counted in integrity_failures; payloads stay single use."""
    from pgw.wire.lane import native_channel_class

    if native_channel_class() is None:
        pytest.skip("pgw_fast without the native lane channel")
    monkeypatch.setenv("PGW_DEFERRED_CHECK", "1" if defer else "0")
    for after in (3, 6):
        with tempfile.TemporaryDirectory(prefix="pgwd") as d:
            lane = _Lane(qwen_pack, d)
            real = lane.local._lane_compute
            n = [0]

            def bad(li: Any, rows: int, ring: str, x: bytes, real: Any = real, n: list[int] = n,
                    after: int = after) -> bytes:
                y = real(li, rows, ring, x)
                n[0] += 1
                if n[0] == after:
                    b = bytearray(y)
                    b[1] ^= 4
                    return bytes(b)
                return y

            lane.local.lane.compute = bad
            failures: list[Any] = []
            try:
                with pytest.raises(IntegrityError):
                    _run(qwen_pack, store_template, monkeypatch, True, client=lane.client, on_failure=failures.append)
                payloads = lane.payloads()
            finally:
                lane.client.close()
            assert failures  # reported through on_integrity_failure
            bodies = [b for _, _, b in payloads]
            assert len(set(bodies)) == len(bodies)


def test_driver_wipes_and_single_use_unit(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """The driver's pass buffers are zeroed at the end of a pass and on abort; a lease row handed out by the
    driver is never handed out again (the lease cursor moved once per trip)."""
    monkeypatch.setenv("PGW_TRIP_FAST", "1")
    monkeypatch.setenv("PGW_TRIP_NATIVE", "1")
    monkeypatch.setenv("PGW_DECODE_NATIVE", "1")
    st = _Store(store_template, qwen_pack)
    model = _masked(qwen_pack, client=LocalComputeClient(qwen_pack, record=True), trip_engine=True, sync_trips=True)
    model.set_float_ops("native")
    try:
        from pgw.engine.model import SequenceInput

        res = st.windowed(40, 5, 3)
        cache = model.new_cache(64)
        model.forward_batch([SequenceInput([1, 2, 3], cache, res)])  # prompt: ordinary path
        nd = dn.driver_for(model)
        assert nd is not None
        before = {k: int(v.cursor) for k, v in res.trip_leases.items()}
        model.forward_batch([SequenceInput([4], cache, res)])
        model.backend.join_checks()
        after = {k: int(v.cursor) for k, v in res.trip_leases.items()}
        assert all(after[k] == before.get(k, after[k] - 1) + 1 for k in after)
        with pytest.raises(ValueError):
            nd.drv.current_input()  # no pass in progress: buffers gone
    finally:
        model.close()
        st.close()


@pytest.mark.parametrize("lane", [False, True])
def test_p31_driver_equals_plain_bytes_identical_and_tamper(qwen_pack: InMemoryPack, p31_template: Path,  # noqa: F811
                                                            monkeypatch: pytest.MonkeyPatch,
                                                            ref_native: dict[str, torch.Tensor], lane: bool) -> None:
    """Prime-field ("p31") leases: the prime check runs synchronously inside the driver's finish (before the
    unmask). Same logits as plain, the same payloads as without the driver; a tampered reply raises."""
    from pgw.wire.lane import native_channel_class

    if lane and native_channel_class() is None:
        pytest.skip("pgw_fast without the native lane channel")
    kw = {"prime_check": True, "min_soundness_bits": 20}
    runs = []
    for driver in (False, True):
        with tempfile.TemporaryDirectory(prefix="pgwd") as d:
            ln = _Lane(qwen_pack, d) if lane else None
            client = ln.client if ln is not None else LocalComputeClient(qwen_pack, record=True)
            try:
                out, sent, stats, (passes, snap) = _run(qwen_pack, p31_template, monkeypatch, driver, client=client,
                                                        **kw)
                if ln is not None:
                    sent = (ln.payloads(), [x.numpy().tobytes() for _, x in ln.local.received])
            finally:
                if ln is not None:
                    ln.client.close()
        _same(ref_native, out)
        assert snap["integrity_failures"] == 0 and (passes or not driver)
        runs.append((sent, stats))
    assert runs[0] == runs[1]
    if lane:
        with tempfile.TemporaryDirectory(prefix="pgwd") as d:
            ln = _Lane(qwen_pack, d)
            real = ln.local._lane_compute
            n = [0]

            def bad(li: Any, rows: int, ring: str, x: bytes) -> bytes:
                y = real(li, rows, ring, x)
                n[0] += 1
                return y if n[0] != 5 else bytes([y[0] ^ 1]) + y[1:]

            ln.local.lane.compute = bad
            try:
                with pytest.raises(IntegrityError):
                    _run(qwen_pack, p31_template, monkeypatch, True, client=ln.client, **kw)
            finally:
                ln.client.close()
    else:
        client = _Tamper(qwen_pack, 12)
        with pytest.raises(IntegrityError):
            _run(qwen_pack, p31_template, monkeypatch, True, client=client, **kw)


class _AlarmAt(_Seeded):
    """Alarms in the statistics of its ``at``-th sampled call and records how many payloads had left by then."""

    def __init__(self, at: int, sent: Any):
        super().__init__()
        self.at = at
        self.sent = sent
        self.seen = 0
        self.sent_at_alarm: int | None = None

    def _inspect(self, x: torch.Tensor, xq: torch.Tensor | None, reasons: list[str]) -> None:
        super()._inspect(x, xq, reasons)  # every path's statistics (guard, inspect_planned), under the lock
        self.seen += 1
        if self.seen == self.at:
            reasons.append("test: statistics alarm")
            self.sent_at_alarm = self.sent()


@pytest.mark.parametrize("at", [18, 21])
@pytest.mark.parametrize("noise_async", [False, True])
@pytest.mark.parametrize("lane", [False, True])
def test_sampled_alarm_stops_the_next_payload(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                              monkeypatch: pytest.MonkeyPatch, noise_async: bool,
                                              lane: bool, at: int) -> None:
    """An alarm raised by a sampled trip's statistics blocks the very next payload (fail closed), with and
    without the driver: the driver ends its call at each sampled trip, so the statistics run (or are
    joined) before the next trip's sampling draw and payload, as on the per-trip path; with inline statistics
    the sampled trip's own payload never leaves (it is handed back before its send). The alarm comes in a
    decode pass (past the first 16 always-sampled calls: the prompt pass and the first decode pass)."""
    from pgw.wire.lane import native_channel_class

    if lane and native_channel_class() is None:
        pytest.skip("pgw_fast without the native lane channel")
    got = []
    for driver in (False, True):
        with tempfile.TemporaryDirectory(prefix="pgwd") as d:
            ln = _Lane(qwen_pack, d) if lane else None
            client = ln.client if ln is not None else LocalComputeClient(qwen_pack, record=True)
            def count(ln: Any = ln, client: Any = client) -> int:
                return len(ln.local.lane.trips) + len(ln.local.received) if ln is not None else len(client.received)

            noise = _AlarmAt(at, count)
            try:
                with pytest.raises(IntegrityError, match="outbound-noise monitor alarm"):
                    _run(qwen_pack, store_template, monkeypatch, driver, client=client, noise_async=noise_async,
                         noise=noise)
            finally:
                if ln is not None:
                    ln.client.close()
            assert noise.sent_at_alarm is not None
            if not noise_async:  # inline statistics: nothing left after the alarm
                assert count() == noise.sent_at_alarm, (driver, count(), noise.sent_at_alarm)
            got.append(count())
    # the same trip carried the alarm and the same payloads had left when it stopped traffic (with
    # noise_async_sampled the statistics run beside the sampled trip's own send and are joined before the next)
    assert got[0] == got[1]


def test_sampled_trips_stay_on_the_native_lane(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                               monkeypatch: pytest.MonkeyPatch,
                                               ref_native: dict[str, torch.Tensor]) -> None:
    """Inline statistics with the sampled trip held in the driver (``DECODE_HOLD``, default on): the driver
    prepares the sampled trip and keeps it, its statistics run in Python before anything of it leaves, and the
    next call sends the held payload on the native lane (no hand-back, no Python send or finish). Same bytes in
    the same order, same request ids, same logits, same noise statistics as the hand-back path
    (``PGW_DECODE_NATIVE_HOLD=0``) and as without the driver."""
    from pgw.wire.lane import native_channel_class

    if native_channel_class() is None or not getattr(native.fast, "DECODE_HOLD", 0):
        pytest.skip("pgw_fast without the native lane channel or the held trip")
    monkeypatch.setenv("PGW_NOISE_DEFER_SAMPLED", "0")  # every sampled trip's statistics before its payload
    runs = []
    for driver, hold in ((False, "1"), (True, "0"), (True, "1")):
        monkeypatch.setenv("PGW_DECODE_NATIVE_HOLD", hold)
        handbacks: list[int] = []
        real = dn.NativeDecode._handback

        def spy(self: Any, *a: Any, _real: Any = real, _n: list[int] = handbacks) -> Any:
            _n.append(1)
            return _real(self, *a)

        monkeypatch.setattr(dn.NativeDecode, "_handback", spy)
        with tempfile.TemporaryDirectory(prefix="pgwd") as d:
            lane = _Lane(qwen_pack, d)
            try:
                out, _, stats, (_passes, snap) = _run(qwen_pack, store_template, monkeypatch, driver,
                                                      client=lane.client)
                payloads = lane.payloads()
                regular = [x.numpy().tobytes() for _, x in lane.local.received]
            finally:
                lane.client.close()
        monkeypatch.setattr(dn.NativeDecode, "_handback", real)
        _same(ref_native, out)
        assert snap["integrity_failures"] == 0
        assert stats[1] > 0  # sampled calls happened
        runs.append((payloads, regular, stats, len(handbacks)))
    (p0, r0, s0, _), (p1, r1, s1, h1), (p2, r2, s2, h2) = runs
    assert p1 == p0 and p2 == p0  # the same bytes on the lane, same order (a held trip is sent once)
    assert r1 == r0 and r2 == r0
    assert s1 == s0 and s2 == s0  # same noise draws and statistics
    assert h1 > 0  # without the hold: each sampled decode trip came back to Python
    assert h2 == 0  # with it: none did


class _SmallWindows(_Seeded):
    """Windows that close every few sampled trips of the small test model."""

    def __init__(self) -> None:
        OutboundNoiseMonitor.__init__(self, DEFAULT_RING, sample_rate=0.5, fail_closed=True, window_values=4096,
                                      feature_window_rows=64)
        import random

        self._rng = random.Random(7)


@pytest.mark.parametrize("small", [False, True])
def test_sampled_statistics_that_cannot_alarm_do_not_hold_the_trip(
        qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
        monkeypatch: pytest.MonkeyPatch, ref_native: dict[str, torch.Tensor], small: bool) -> None:
    """Inline statistics of a sampled trip that closes no window of the monitor cannot alarm, so the driver
    runs them right after its call instead of holding the trip for a call of its own
    (``PGW_NOISE_DEFER_SAMPLED``, default on; ``OutboundNoiseMonitor.defer_begin``). A trip that closes a
    window is held as before. Same bytes in the same order, same logits, same sampling draws and statistics
    (windows included) as with every sampled trip held and as without the driver; fewer driver calls."""
    from pgw.wire.lane import native_channel_class

    if native_channel_class() is None or not getattr(native.fast, "DECODE_HOLD", 0):
        pytest.skip("pgw_fast without the native lane channel or the held trip")
    runs = []
    for driver, defer in ((False, "1"), (True, "0"), (True, "1")):
        monkeypatch.setenv("PGW_NOISE_DEFER_SAMPLED", defer)
        calls: list[Any] = []
        real = dn.NativeDecode._call

        def spy(self: Any, *a: Any, _real: Any = real, _n: list[Any] = calls) -> Any:
            _n.append(self)
            return _real(self, *a)

        monkeypatch.setattr(dn.NativeDecode, "_call", spy)
        with tempfile.TemporaryDirectory(prefix="pgwd") as d:
            lane = _Lane(qwen_pack, d)
            try:
                out, _, stats, (_passes, snap) = _run(qwen_pack, store_template, monkeypatch, driver,
                                                      client=lane.client,
                                                      noise=_SmallWindows() if small else None)
                payloads = lane.payloads()
                regular = [x.numpy().tobytes() for _, x in lane.local.received]
            finally:
                lane.client.close()
        monkeypatch.setattr(dn.NativeDecode, "_call", real)
        _same(ref_native, out)
        assert snap["integrity_failures"] == 0
        after = sum({id(c): c.stats_after_call for c in calls}.values())
        runs.append((payloads, regular, stats, len(calls), after))
    (p0, r0, s0, _, _), (p1, r1, s1, c1, a1), (p2, r2, s2, c2, a2) = runs
    assert p1 == p0 and p2 == p0 and r1 == r0 and r2 == r0  # the same bytes, same order
    assert s1 == s0 and s2 == s0  # same draws, statistics and windows
    assert s0[1] > 0 and (s0[5] > 0) == small  # sampled calls; windows closed with the small ones
    assert a1 == 0 and a2 > 0  # statistics ran after their call only when allowed
    assert c2 < c1  # ... and those trips needed no call of their own


def test_driver_serves_passes_that_capture_the_last_hidden_state(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                                                  monkeypatch: pytest.MonkeyPatch,
                                                                  ref_native: dict[str, torch.Tensor]) -> None:
    """A pass that captures the last layer's hidden state (the draft head's feature: speculation
    ``draft_head``) runs in the driver: the captured states, the logits and the provider payloads are those
    of the per-trip path, bit for bit. Any other captured layer keeps the per-trip path."""
    last = qwen_pack.arch.num_layers - 1

    def run(driver: bool, layers: tuple[int, ...]) -> tuple[Any, list[Any], list[torch.Tensor], list[int]]:
        seen: list[Any] = []

        class Capturing(hooks.SequenceInput):  # type: ignore[misc]
            def __init__(self, *a: Any, **k: Any) -> None:
                super().__init__(*a, **k)
                self.capture_hidden = layers
                seen.append(self)

        monkeypatch.setattr(hooks, "SequenceInput", Capturing)
        out, sent, _stats, (passes, snap) = _run(qwen_pack, store_template, monkeypatch, driver)
        assert snap["integrity_failures"] == 0
        assert all(set(s.hidden) == set(layers) for s in seen)
        return out, sent, [s.hidden[layer] for s in seen for layer in layers], list(passes)  # (spies nest)

    _base, base_sent, base_hidden, base_passes = run(False, (last,))
    out, sent, hidden, passes = run(True, (last,))
    assert not base_passes and passes  # the driver ran the decode passes
    _same(ref_native, out)
    assert sent == base_sent
    assert len(hidden) == len(base_hidden) and all(torch.equal(a, b) for a, b in zip(hidden, base_hidden, strict=True))
    if last > 0:  # an inner layer's state is not the driver's output: the per-trip path, same results
        out2, sent2, _hidden2, passes2 = run(True, (0, last))
        assert not passes2
        _same(ref_native, out2)
        assert sent2 == base_sent


@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("parents", [[-1, 0, 0, 1], [-1, 0, 1, 2], [-1, 0, 0, 0], [-1, 0, 1, 0]])
def test_driver_serves_token_tree_passes(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                         monkeypatch: pytest.MonkeyPatch, parents: list[int], uniform: bool) -> None:
    """A verify pass whose rows form a token tree (``speculation="engine"`` / ``"tree"``: ``tree_parents``, with
    ``tree_uniform`` the engine's private shape) runs in the driver: the logits, the cache the pass leaves (the
    following passes read it), the provider payloads and the noise statistics are those of the per-trip path,
    bit for bit, and the logits those of the plain reference. ``PGW_DECODE_NATIVE_TREE=0`` keeps such passes on
    the per-trip path."""

    class Tree(hooks.SequenceInput):  # type: ignore[misc]
        def __init__(self, *a: Any, **k: Any) -> None:
            if k.get("serial_tail"):  # the scenario's 4-row verify pass
                k.update(serial_tail=0, tree_parents=list(parents), tree_uniform=uniform)
            super().__init__(*a, **k)

    monkeypatch.setattr(hooks, "SequenceInput", Tree)
    ref = _plain_native(qwen_pack)
    base, base_sent, base_stats, (base_passes, _) = _run(qwen_pack, store_template, monkeypatch, False)
    _same(ref, base)
    assert not base_passes
    out, sent, stats, (passes, snap) = _run(qwen_pack, store_template, monkeypatch, True)
    assert 4 in passes  # the driver ran the tree pass
    _same(ref, out)
    assert sent == base_sent
    assert stats == base_stats
    assert snap["integrity_failures"] == 0
    monkeypatch.setenv("PGW_DECODE_NATIVE_TREE", "0")
    n_before = len(passes)  # (the spies nest: earlier lists keep growing)
    out2, sent2, _stats2, (passes2, _) = _run(qwen_pack, store_template, monkeypatch, True)
    assert 4 not in passes2 and passes2 and 4 not in passes[n_before:]
    _same(ref, out2)
    assert sent2 == base_sent


def test_driver_serves_passes_larger_than_the_noise_block(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                                          monkeypatch: pytest.MonkeyPatch,
                                                          ref_native: dict[str, torch.Tensor]) -> None:
    """A pass whose sampled trips hold more values than the monitor inspects per call (it then draws a random
    block of rows; 4 rows at 7B widths) stays in the driver with inline statistics: the statistics run on the
    pass's thread before the next trip's draws, as on the per-trip path, so the draws and statistics are the same.
    With the statistics on a worker thread such passes keep the per-trip path (as before)."""

    def small() -> Any:
        mon = _Seeded()
        mon._max_values = 256  # a call of more values is inspected as a random block of whole rows
        return mon

    _base, base_sent, base_stats, _ = _run(qwen_pack, store_template, monkeypatch, False, noise=small())
    out, sent, stats, (passes, snap) = _run(qwen_pack, store_template, monkeypatch, True, noise=small())
    assert 4 in passes and 1 in passes
    n_before = len(passes)
    _same(ref_native, out)
    assert sent == base_sent
    assert stats == base_stats
    assert snap["integrity_failures"] == 0
    _out, sent3, _stats3, (passes3, _) = _run(qwen_pack, store_template, monkeypatch, True, noise=small(),
                                             noise_async=True)
    assert passes3 and 4 not in passes3 and 4 not in passes[n_before:]  # only the passes that fit the block
    assert sent3 == base_sent


class _TamperRows(LocalComputeClient):
    """Flips one bit of the ``which``-th reply of ``rows`` rows, in its first or its last row."""

    def __init__(self, pack: Any, rows: int, which: int, last_row: bool):
        super().__init__(pack, record=True)
        self.rows, self.which, self.last_row, self.n = rows, which, last_row, 0

    def compute_sync(self, request: Any) -> Any:
        r = super().compute_sync(request)
        it = r.items[0]
        if len(r.items) != 1 or it.rows != self.rows:
            return r
        self.n += 1
        if self.n != self.which:
            return r
        y = bytearray(it.y_hat)
        y[-1 if self.last_row else 0] ^= 1
        return ComputeResponse(r.request_id, (ComputeResult(it.linear, it.rows, bytes(y)),))


@pytest.mark.parametrize("prime", [False, True])
def test_trips_whose_rows_span_two_store_chunks(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                                p31_template: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
                                                prime: bool) -> None:
    """A verify pass whose rows cross a chunk of the mask store (8-slot chunks; rows 43..49 of one extent): each
    run of rows is unmasked straight out of its chunk. Same logits as plain, same payloads and noise statistics
    with and without the driver; a bit flipped in either run of rows raises ``IntegrityError`` (ring and prime
    checks), and no row is reused."""
    from pgw.core.native import fast

    class Seven(hooks.SequenceInput):  # type: ignore[misc]
        def __init__(self, ids: Any, *a: Any, **k: Any) -> None:
            if k.get("serial_tail"):  # the scenario's verify pass: 7 rows from row 43
                ids, k = [5, 6, 7, 8, 9, 10, 11], {**k, "last_logits": 7, "serial_tail": 6}
            super().__init__(ids, *a, **k)

    monkeypatch.setattr(hooks, "SequenceInput", Seven)
    template = p31_template if prime else store_template
    kw: dict[str, Any] = {"prime_check": True, "min_soundness_bits": 20} if prime else {}
    ref = _plain_native(qwen_pack)
    base, base_sent, base_stats, _ = _run(qwen_pack, template, monkeypatch, False, windows=(64, 64), **kw)
    _same(ref, base)
    before = fast.decode_phase_ns()[20]
    out, sent, stats, (passes, snap) = _run(qwen_pack, template, monkeypatch, True, windows=(64, 64), **kw)
    assert 7 in passes
    assert fast.decode_phase_ns()[20] > before  # finishes that unmasked several runs of rows
    _same(ref, out)
    assert sent == base_sent and stats == base_stats
    assert snap["integrity_failures"] == 0
    for driver in (False, True):
        for which in (1, 3, 4):
            for last_row in (False, True):
                client = _TamperRows(qwen_pack, 7, which, last_row)
                with pytest.raises(IntegrityError):
                    _run(qwen_pack, template, monkeypatch, driver, client=client, windows=(64, 64), **kw)
                assert client.n >= which
                payloads = [x.numpy().tobytes() for _, x in client.received]
                assert len(set(payloads)) == len(payloads)


@pytest.mark.parametrize("windows", [(12, 6, False), (40, 16, True)])
def test_leases_prepared_in_the_pass_gap(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                         monkeypatch: pytest.MonkeyPatch, windows: tuple[int, int, bool]) -> None:
    """The pass gap of speculation (``spec_pass_gap_ms``) prepares the next pass's mask leases on the pass's own
    thread (``TransformerModel.prepare_pass``): the logits, the provider payloads (every byte, in order: the same
    masks on the same rows in the same trips) and the noise statistics are those of the passes without it; the
    passes then find their leases attached (none is made inside a pass), leases prepared ahead are used, no row
    is taken by the preparation, and the rows taken and slots reserved at the end are the same."""
    import time

    from pgw.maskstore import store as store_mod

    first, window, chunked = windows

    def run(prepare: bool) -> tuple[list[torch.Tensor], list[Any], Any, dict[str, int], list[int], Any]:
        monkeypatch.setenv("PGW_TRIP_FAST", "1")
        monkeypatch.setenv("PGW_TRIP_NATIVE", "1")
        monkeypatch.setenv("PGW_NOISE_ASYNC_SAMPLED", "0")
        monkeypatch.setenv("PGW_DECODE_NATIVE", "1")
        st = _Store(store_template, qwen_pack)
        client = LocalComputeClient(qwen_pack, record=True)
        noise = _Seeded()
        model = _masked(qwen_pack, client=client, trip_engine=True, sync_trips=True, noise_monitor=noise)
        model.set_float_ops("native")
        model.sync_decode = True
        be = model.backend
        be.freivalds_rate = 1.0
        counts0 = dict(store_mod.LEASE_COUNTS)
        in_pass = [False]
        made_in_pass: list[int] = []
        real_new = store_mod.MaskReservation._new_lease_locked

        def spy_new(self: Any, *a: Any, **k: Any) -> Any:
            got = real_new(self, *a, **k)
            if got is not None and in_pass[0]:
                made_in_pass.append(1)
            return got

        monkeypatch.setattr(store_mod.MaskReservation, "_new_lease_locked", spy_new)
        prepared = [0, 0]
        outs = []
        lids = [lid for layer in model._lids for lid in layer]
        try:
            res = st.windowed(120, first, window, chunked=chunked)
            cache = model.new_cache(256)
            outs.append(model.forward_batch([hooks.SequenceInput(hooks._ids(8, 1), cache, res)])[0])
            # 2-row passes, then 1-row and 3-row passes: leases end inside, at and across chunks, extents and parts
            for i, rows in enumerate([2] * 22 + [1, 1, 3, 2, 2, 1, 3, 3, 2, 2]):
                seqs = [hooks.SequenceInput([11 + i + j for j in range(rows)], cache, res)]
                if prepare:
                    taken = [int(res.taken(lid)) for lid in lids]
                    got = model.prepare_pass(seqs, time.monotonic() + 30.0)
                    prepared[0] += got[0]
                    prepared[1] += got[1]
                    assert taken == [int(res.taken(lid)) for lid in lids]  # the preparation takes no row
                in_pass[0] = True
                try:
                    outs.append(model.forward_batch(seqs)[0])
                finally:
                    in_pass[0] = False
            be._join_noise()
            be.join_checks()
            end = (int(res.slots), [int(res.taken(lid)) for lid in lids])
        finally:
            monkeypatch.setattr(store_mod.MaskReservation, "_new_lease_locked", real_new)
            model.close()
            st.close()
        rep = noise.report()
        stats = (rep.calls, rep.sampled_calls, rep.samples, rep.rows_checked, rep.duplicate_rows, rep.windows)
        sent = [(lid, tuple(x.shape), x.numpy().tobytes()) for lid, x in client.received]
        counts = {k: v - counts0.get(k, 0) for k, v in store_mod.LEASE_COUNTS.items()}
        assert be.stats.snapshot()["integrity_failures"] == 0
        return outs, sent, stats, counts, [*prepared, len(made_in_pass)], end

    base, base_sent, base_stats, base_counts, base_prep, base_end = run(False)
    assert base_counts["ahead"] == 0 and base_prep[2] > 0  # without it the passes make their leases themselves
    out, sent, stats, counts, prep, end = run(True)
    assert len(out) == len(base)
    for a, b in zip(out, base, strict=True):
        assert torch.equal(a, b)  # the same logits, bit for bit (so the same tokens)
    assert sent == base_sent  # the same trips: every payload byte, in order
    assert stats == base_stats
    assert end == base_end  # the same rows taken, the same slots reserved
    assert prep[0] > 0 and prep[2] == 0  # every lease of a decode pass was ready before the pass started
    if chunked:  # the next part is reserved ahead: leases prepared ahead in a gap were attached
        assert counts["ahead"] > 0 and counts["ahead_used"] > 0
    assert counts["inline"] + counts["ahead_used"] == base_counts["inline"]  # the same leases, made earlier


def test_one_answer_passes_renew_leases_on_the_lease_ahead_thread(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """With ``PGW_TRIP_LEASE_AHEAD`` the one-answer driver passes hand each linear's next lease to the lease-ahead
    thread (``PGW_DECODE_LEASE_AHEAD``, default on): leases prepared there are attached, and the logits, the
    provider payloads (every byte, in order), the noise statistics, the rows taken and the slots reserved are
    those of the passes that renew their leases themselves."""
    import time

    from pgw.maskstore import store as store_mod

    def run(ahead: bool) -> tuple[list[torch.Tensor], list[Any], Any, dict[str, int], Any]:
        monkeypatch.setenv("PGW_TRIP_FAST", "1")
        monkeypatch.setenv("PGW_TRIP_NATIVE", "1")
        monkeypatch.setenv("PGW_NOISE_ASYNC_SAMPLED", "0")
        monkeypatch.setenv("PGW_DECODE_NATIVE", "1")
        monkeypatch.setenv("PGW_DECODE_LEASE_AHEAD", "1" if ahead else "0")
        monkeypatch.setattr(store_mod, "TRIP_DECRYPT_AHEAD", True)
        monkeypatch.setattr(store_mod, "TRIP_LEASE_AHEAD", True)
        st = _Store(store_template, qwen_pack)
        client = LocalComputeClient(qwen_pack, record=True)
        noise = _Seeded()
        model = _masked(qwen_pack, client=client, trip_engine=True, sync_trips=True, noise_monitor=noise)
        model.set_float_ops("native")
        model.sync_decode = True
        be = model.backend
        be.freivalds_rate = 1.0
        counts0 = dict(store_mod.LEASE_COUNTS)
        outs = []
        lids = [lid for layer in model._lids for lid in layer]
        try:
            res = st.windowed(120, 40, 16, chunked=True)
            cache = model.new_cache(256)
            outs.append(model.forward_batch([hooks.SequenceInput(hooks._ids(8, 1), cache, res)])[0])
            for i in range(40):  # one-row passes across chunks, extents and parts
                outs.append(model.forward_batch([hooks.SequenceInput([11 + i], cache, res)])[0])
                give_up = time.monotonic() + 10.0
                while be._ahead_jobs and time.monotonic() < give_up:  # the lease-ahead thread between passes
                    time.sleep(0.001)
            be._join_noise()
            be.join_checks()
            end = (int(res.slots), [int(res.taken(lid)) for lid in lids])
        finally:
            model.close()
            st.close()
        rep = noise.report()
        stats = (rep.calls, rep.sampled_calls, rep.samples, rep.rows_checked, rep.duplicate_rows, rep.windows)
        sent = [(lid, tuple(x.shape), x.numpy().tobytes()) for lid, x in client.received]
        counts = {k: v - counts0.get(k, 0) for k, v in store_mod.LEASE_COUNTS.items()}
        assert be.stats.snapshot()["integrity_failures"] == 0
        return outs, sent, stats, counts, end

    base, base_sent, base_stats, base_counts, base_end = run(False)
    out, sent, stats, counts, end = run(True)
    assert len(out) == len(base)
    for a, b in zip(out, base, strict=True):
        assert torch.equal(a, b)  # the same logits, bit for bit
    assert sent == base_sent  # the same trips: every payload byte, in order
    assert stats == base_stats
    assert end == base_end  # the same rows taken, the same slots reserved
    assert counts["ahead_used"] > base_counts["ahead_used"]  # renewals left the plaintext thread
    assert counts["inline"] < base_counts["inline"]
    assert counts["inline"] + counts["ahead_used"] == base_counts["inline"] + base_counts["ahead_used"]


def test_call_wider_than_the_lease_byte_bound_is_leased(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """A call of a few rows whose rows are wider than the lease's byte bound and end in another chunk (the masked
    LM head at 2+ rows: one vocabulary-wide row per chunk) gets a lease of exactly its rows instead of the
    ordinary path. With the byte bound at its smallest, the 7-row verify pass that crosses a store chunk is
    leased: logits equal the plain reference, payloads and noise statistics equal the default bound's, every
    check passes, and leases never hold more than the call's rows or the rest of a chunk."""
    from pgw.maskstore import store as store_mod

    class Seven(hooks.SequenceInput):  # type: ignore[misc]
        def __init__(self, ids: Any, *a: Any, **k: Any) -> None:
            if k.get("serial_tail"):  # the scenario's verify pass: 7 rows from row 43 (chunks of 8 slots)
                ids, k = [5, 6, 7, 8, 9, 10, 11], {**k, "last_logits": 7, "serial_tail": 6}
            super().__init__(ids, *a, **k)

    monkeypatch.setattr(hooks, "SequenceInput", Seven)
    ref = _plain_native(qwen_pack)
    base, base_sent, base_stats, _ = _run(qwen_pack, store_template, monkeypatch, True, windows=(64, 64))
    _same(ref, base)
    monkeypatch.setattr(store_mod, "TRIP_LEASE_BYTES", 1)
    sizes: list[tuple[int, int]] = []
    real_new = store_mod.MaskReservation._new_lease_locked

    def spy_new(self: Any, key: str, start: int, rows: int, *a: Any, **k: Any) -> Any:
        got = real_new(self, key, start, rows, *a, **k)
        if got is not None:
            sizes.append((rows, int(got[0].rows)))
        return got

    monkeypatch.setattr(store_mod.MaskReservation, "_new_lease_locked", spy_new)
    out, sent, stats, (passes, snap) = _run(qwen_pack, store_template, monkeypatch, True, windows=(64, 64))
    assert 7 in passes
    _same(ref, out)
    assert sent == base_sent and stats == base_stats
    assert snap["integrity_failures"] == 0
    assert (7, 7) in sizes  # the 7-row call across the chunk boundary: a lease of exactly its rows
    assert all(got <= max(rows, 8) for rows, got in sizes)


@pytest.mark.parametrize("split", ["2", "3"])
def test_driver_trip_split_keeps_bytes_and_logits(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                                  monkeypatch: pytest.MonkeyPatch, ref_native: dict[str, torch.Tensor],
                                                  split: str) -> None:
    """The driver's trip split (``PGW_TRIP_SPLIT``; automatic by width and the decode's CPUs when unset): every
    trip's prepare, finish and the SiLU gate over column ranges on the pool, whose workers are woken as the
    trip's request leaves. Forced on for every trip of the small model: the same bytes in the same order, the
    same statistics and logits as unsplit."""
    from pgw.wire.lane import native_channel_class

    if native_channel_class() is None:
        pytest.skip("pgw_fast without the native lane channel")
    runs = []
    for mode in ("0", split):
        monkeypatch.setenv("PGW_TRIP_SPLIT", mode)
        monkeypatch.setenv("PGW_TRIP_SPLIT_MIN_ELEMS", "1")
        with tempfile.TemporaryDirectory(prefix="pgwd") as d:
            lane = _Lane(qwen_pack, d)
            try:
                out, _, stats, (passes, snap) = _run(qwen_pack, store_template, monkeypatch, True, client=lane.client)
                runs.append((lane.payloads(), [x.numpy().tobytes() for _, x in lane.local.received], stats))
            finally:
                lane.client.close()
        _same(ref_native, out)
        assert passes and snap["integrity_failures"] == 0
    assert runs[0] == runs[1]


def test_automatic_trip_split_by_cpus_and_width(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    for cpus, want in ((4, 0), (5, 0), (6, 2), (8, 2), (15, 2), (16, 3), (32, 3)):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid, n=cpus: set(range(n)), raising=False)
        assert dn.auto_trip_split() == want
    # one row: the MLP's wide sides from 7B up, never the hidden-size sides
    assert 18944 >= dn.AUTO_SPLIT_MIN_ELEMS > 8192

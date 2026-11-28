"""Tests for the design search prototypes (run from ``pgw/``: ``python -m pytest research/design_search -q``).

* the WAN event model reduces to the round-trip model at G = 1 and is never slower with more groups on an
  unlimited link;
* fan-out on the real fused2 engine (tiny Qwen2 and Llama): 2L trips per pass for every width, live rows
  bit-identical to solo decoding, the provider transcript independent of content and of when branches stop,
  no payload row repeated; and tampering in a lockstep pass is still caught.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest
import torch

_HERE = pathlib.Path(__file__).resolve().parent


def _load(name: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(name, _HERE / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fs = _load("fanout_sim")
fe = _load("fanout_engine")
dn = _load("design_numbers")
sm = _load("streaming_model")
ta = _load("typeahead_model")
ct = _load("chunked_trip")


# ---------------------------------------------------------------- sub-vector streaming (C29)
@pytest.mark.parametrize("model", ["7B", "32B"])
@pytest.mark.parametrize("link", [fs.Link(20.0), fs.Link(20.0, 1000, 1000), fs.Link(20.0, 100, 10)])
def test_streaming_frame_is_today_and_cut_bounded(model: str, link) -> None:  # type: ignore[no-untyped-def]
    frame = sm.pass_ms(model, link, "frame")
    assert frame == pytest.approx(fs.closed_form_pass_ms(model, 1, link), rel=1e-9)
    intra, cut = sm.pass_ms(model, link, "intra"), sm.pass_ms(model, link, "cut")
    assert cut <= intra * 1.0001 <= frame * 1.0001
    assert frame / cut <= 1.5                      # max(U, D) >= (U + D) / 2: never more than 1.5x with RTT > 0
    if link.down_mbit is None:                     # nothing to overlap without serialisation
        assert cut == pytest.approx(frame, rel=1e-9)


def test_streaming_gain_largest_on_balanced_slow_links() -> None:
    g = {name: sm.tok_s("7B", lk, "cut") / sm.tok_s("7B", lk, "frame")
         for name, lk in (("1g", fs.Link(20.0, 1000, 1000)), ("100", fs.Link(20.0, 100, 100)),
                          ("cable", fs.Link(20.0, 100, 10)))}
    assert 1.0 < g["1g"] < 1.1 and g["100"] > 1.15 and g["cable"] < g["100"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_chunked_trip_exact_and_checked(seed: int) -> None:
    r = ct.demo(seed)
    assert r["H"] == r["H_ref"] and r["Z"] == r["Z_ref"] and r["checks_pass"]
    t = ct.Toy(32, 48, 64, seed + 10)
    import random
    g = random.Random(seed)  # noqa: S311 (toy test data, not masks of a real run)
    x = [g.randint(-2047, 2047) for _ in range(48)]
    R = [g.randint(-(1 << 30), 1 << 30) for _ in range(32)]
    for chunks in (1, 3, 8):                       # chunking never changes a bit
        a = ct.run(ct.Toy(32, 48, 64, seed + 10), x, R, in_chunks=chunks, z_chunks=chunks)
        assert a["Z"] == a["Z_ref"]
    bad = ct.run(t, x, R, tamper=(5, 1))           # one element of one streamed chunk
    assert not bad["checks_pass"]                  # caught at the deferred check, before any release


# ---------------------------------------------------------------- typing-ahead (C27)
def test_typeahead_ttft_and_padding_feasibility() -> None:
    fib, cab = fs.Link(20.0, 1000, 1000), fs.Link(20.0, 1000, 50)
    for m in ("7B", "32B"):
        r = ta.ttft(m, 100, fib)
        assert r["typing_ahead_s"] < r["today_s"] / 5
    assert ta.typing_rate_tok_s() < 1.0           # one padded row per second keeps up with 40 wpm
    assert ta.keeps_up("7B", fib, 2, 1.0) and ta.keeps_up("32B", fib, 2, 1.0)
    assert not ta.keeps_up("7B", cab, 1, 1.0)     # consumer cable uplinks cannot carry the padded schedule


# ---------------------------------------------------------------- event model
@pytest.mark.parametrize("model", ["7B", "32B"])
@pytest.mark.parametrize("link", [fs.Link(20.0), fs.Link(20.0, 1000, 1000), fs.Link(5.0, 300, 30)])
@pytest.mark.parametrize("rows", [1, 4])
def test_sim_g1_equals_closed_form(model: str, link, rows: int) -> None:  # type: ignore[no-untyped-def]
    r = fs.simulate(model, rows, 1, link, passes=3)
    assert r["pass_ms"] == pytest.approx(fs.closed_form_pass_ms(model, rows, link), rel=1e-9)


def test_sim_baseline_matches_round_trip_model() -> None:
    rtm = fs.ensure_shapes()
    for m in ("7B", "32B"):
        want = rtm.consumer_pass_ms(m, fs.FUSED2, 20.0)["pass_ms"]
        assert fs.simulate(m, 1, 1, fs.Link(20.0))["pass_ms"] == pytest.approx(want, rel=1e-9)


def test_trip_bytes_match_row_bytes() -> None:
    rtm = fs.ensure_shapes()
    for m in ("7B", "32B", "14B-q3"):
        tb = fs.trip_bytes(m)
        up, down = rtm.row_bytes(m, fs.FUSED2)
        assert sum(u for u, _ in tb) == pytest.approx(up)
        assert sum(d for _, d in tb) == pytest.approx(down)
        assert len(tb) == 2 * rtm.C_SHAPES[m][0]


def test_groups_never_slower_on_unlimited_link_and_scale() -> None:
    one = fs.simulate("7B", 1, 1, fs.Link(20.0))["tok_s"]
    for P in (2, 4, 8):
        lock = fs.simulate("7B", P, 1, fs.Link(20.0), cores=4)["tok_s"]
        stag = fs.simulate("7B", P, P, fs.Link(20.0), cores=4)["tok_s"]
        assert stag >= lock * 0.999
        assert stag > 0.95 * P * one  # trips are shared: near-linear while the link is free


def test_uplink_caps_fanout() -> None:
    lk = fs.Link(20.0, 1000, 50)
    a = fs.best_grouping("7B", 4, lk)[1]
    b = fs.best_grouping("7B", 8, lk)[1]
    assert a["up_util"] > 0.98 and b["tok_s"] == pytest.approx(a["tok_s"], rel=0.02)


def test_design_table_consistent() -> None:
    rows = dn.candidates()
    assert len(rows) >= 12
    base = dn.baseline()
    assert base["7B"] == pytest.approx(0.87, abs=0.01) and base["32B"] == pytest.approx(0.37, abs=0.01)
    for r in rows:
        assert r["verdict"] in ("survives", "killed", "orthogonal", "excluded")
        assert all(m in r["marks"] for m in ("7B", "32B"))
    surv = [r for r in rows if r["verdict"] == "survives"]
    assert 2 <= len(surv) <= 3


# ---------------------------------------------------------------- engine
@pytest.fixture(scope="module", params=["qwen2", "llama"])
def pack(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    from tests.conftest import _save_tiny

    from pgw.engine import InMemoryPack

    d = _save_tiny(tmp_path_factory.mktemp(f"tiny_{request.param}"), request.param,
                   seed=0 if request.param == "qwen2" else 1)
    return InMemoryPack.from_hf(d, name=f"tiny-{request.param}")


@pytest.fixture(scope="module")
def w(pack):  # type: ignore[no-untyped-def]
    return fe.fused_weights(pack)


def _prompts(seed: int, lens: list[int], vocab: int) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (n,), generator=g) for n in lens]


@pytest.mark.parametrize("P", [1, 2, 4])
def test_fanout_trips_exact_fresh(pack, w, P: int) -> None:  # type: ignore[no-untyped-def]
    r = fe.run_fanout(pack, w, _prompts(3, [4 + i for i in range(P)], pack.arch.vocab_size), steps=3)
    L = pack.arch.num_layers
    assert set(r.trips_per_pass) == {2 * L}          # shared round trips: independent of the width
    assert set(r.items_per_pass) == {2 * L * P}       # one provider item per sequence per trip (one lane call)
    assert r.exact                                    # every live row == the same sequence decoded alone
    assert r.repeated_rows == 0                       # one-time masks
    assert set(r.checks_per_pass) == {2 * 2 * L * P}      # two checks per pair trip, every trip, every pass


def test_fanout_transcript_is_data_independent(pack, w) -> None:  # type: ignore[no-untyped-def]
    v = pack.arch.vocab_size
    a = fe.run_fanout(pack, w, _prompts(5, [5, 5, 5], v), steps=4, stop_after=[4, 4, 4], check_solo=False)
    b = fe.run_fanout(pack, w, _prompts(9, [5, 5, 5], v), steps=4, stop_after=[1, 4, 2], check_solo=True)
    assert a.transcript == b.transcript              # same keys, shapes and order: content and stop times hidden
    assert b.exact and b.live_rows == 1 + 4 + 2
    assert a.bytes_up_per_pass == b.bytes_up_per_pass and a.bytes_down_per_pass == b.bytes_down_per_pass


def test_fanout_bytes_scale_with_width(pack, w) -> None:  # type: ignore[no-untyped-def]
    v = pack.arch.vocab_size
    one = fe.run_fanout(pack, w, _prompts(1, [4], v), steps=2, check_solo=False)
    four = fe.run_fanout(pack, w, _prompts(1, [4, 4, 4, 4], v), steps=2, check_solo=False)
    assert four.bytes_up_per_pass[0] == 4 * one.bytes_up_per_pass[0]
    assert four.bytes_down_per_pass[0] == 4 * one.bytes_down_per_pass[0]


def test_fanout_tamper_in_lockstep_detected(pack, w) -> None:  # type: ignore[no-untyped-def]
    from pgw.core.errors import IntegrityError
    from pgw.engine import SequenceInput
    from pgw.engine.fused2 import Fused2MaskedBackend, Fused2MaskSource, Fused2Provider

    class Evil(Fused2Provider):
        calls = 0

        def pair(self, k1, k2, r_hat, x_hat):  # type: ignore[no-untyped-def]
            h, z = super().pair(k1, k2, r_hat, x_hat)
            Evil.calls += 1
            if Evil.calls == 3:  # one element of one row of one trip of a 3-wide pass
                z = z.clone()
                z.view(-1)[-1] = (z.view(-1)[-1] + 1) & ((1 << self.k) - 1)
            return h, z

    be = Fused2MaskedBackend(fe.RING, Evil(w, fe.RING.k), Fused2MaskSource(w, fe.RING))
    m = fe._model(pack, be, w)
    ps = _prompts(2, [3, 3, 3], pack.arch.vocab_size)
    with pytest.raises(IntegrityError), torch.no_grad():
        m.forward_batch([SequenceInput(p, m.new_cache(8)) for p in ps])

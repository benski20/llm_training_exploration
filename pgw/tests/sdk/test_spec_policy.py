"""The public policy that picks ``spec_rows`` (``pgw.sdk.spec_policy``): the cost model and the choice."""

from __future__ import annotations

import inspect

import pytest

from pgw.sdk import spec_policy
from pgw.sdk.spec_policy import PUBLIC_TAUS, PassCosts, choose_spec_rows, public_taus, tokens_per_s


def test_cost_model() -> None:
    c = PassCosts(trips=100, trip_ms=0.5, row_trip_ms=0.05, draft_row_ms=1.0, fixed_ms=8.0)
    assert c.pass_ms(1) == pytest.approx(58.0)
    assert c.pass_ms(4) == pytest.approx(8.0 + 100 * 0.65 + 3.0)
    assert tokens_per_s(2.0, 4, c) == (pytest.approx(2.0 / 76.0 * 1e3), "time")
    masks = PassCosts(trips=100, trip_ms=0.5, mask_slots_per_s=30.0)
    assert tokens_per_s(2.0, 4, masks) == (pytest.approx(15.0), "masks")  # 30 slots/s, 4 per pass, 2 tokens each
    assert tokens_per_s(2.0, 4, PassCosts(100, 0.5, mask_slots_per_s=30.0, duty=0.25))[1] == "time"
    with pytest.raises(ValueError):
        tokens_per_s(0.0, 2, c)


def test_choice_follows_the_costs() -> None:
    taus = {2: 1.5, 3: 1.8, 4: 2.0, 6: 2.3, 8: 2.5}
    free_rows = choose_spec_rows(taus, PassCosts(trips=113, trip_ms=0.5))
    assert free_rows.rows == 8 and [r for r, *_ in free_rows.table] == [1, 2, 3, 4, 6, 8]
    dear_rows = choose_spec_rows(taus, PassCosts(trips=113, trip_ms=0.5, row_trip_ms=0.5))
    assert dear_rows.rows == 1  # every row doubles the trip: off is fastest
    middle = choose_spec_rows(taus, PassCosts(trips=113, trip_ms=0.5, row_trip_ms=0.08))
    assert 1 < middle.rows < 8
    starved = choose_spec_rows(taus, PassCosts(trips=113, trip_ms=0.5, mask_slots_per_s=10.0))
    assert starved.rows == 1 and starved.table[-1][3] == "masks"  # tokens per mask only falls with R
    assert choose_spec_rows({2: 1.01}, PassCosts(trips=10, trip_ms=1.0)).rows == 1  # below the minimum gain
    with pytest.raises(ValueError):
        choose_spec_rows({}, PassCosts(trips=10, trip_ms=1.0), candidates=(2,))


def test_public_tables() -> None:
    for mode, kinds in PUBLIC_TAUS.items():
        assert set(kinds) == {"chat", "extract", "code"}, mode
        for kind, row in kinds.items():
            assert sorted(row) == [2, 3, 4, 6, 8], (mode, kind)
            vals = [row[r] for r in sorted(row)]
            assert all(1.0 <= v <= r for v, r in zip(vals, sorted(row), strict=True)), (mode, kind)
            assert vals == sorted(vals), (mode, kind)  # more rows never yield fewer tokens per pass
    for kind in ("chat", "extract", "code"):  # the engine is never below the head chain at equal R
        assert all(PUBLIC_TAUS["engine"][kind][r] >= PUBLIC_TAUS["draft_head"][kind][r] for r in (2, 3, 4, 6, 8))
    chat = public_taus("engine")
    mixed = public_taus("engine", {"chat": 1, "code": 1})
    assert chat == pytest.approx(PUBLIC_TAUS["engine"]["chat"])
    assert all(chat[r] <= mixed[r] <= PUBLIC_TAUS["engine"]["code"][r] for r in chat)
    with pytest.raises(ValueError):
        public_taus("nope")
    with pytest.raises(ValueError):
        public_taus("engine", {"poetry": 1.0})


def test_policy_takes_no_request_data() -> None:
    """The choice is a function of public tables and deployment measurements: nothing in its signature (or in
    the cost model's fields) can carry a prompt, a token or a live acceptance rate."""
    params = set(inspect.signature(choose_spec_rows).parameters)
    assert params == {"taus", "costs", "candidates", "min_gain"}
    assert set(PassCosts.__dataclass_fields__) == {"trips", "trip_ms", "row_trip_ms", "draft_row_ms", "fixed_ms",
                                                   "mask_slots_per_s", "duty"}
    assert spec_policy.main(["--trips", "113", "--trip-ms", "0.45", "--row-trip-ms", "0.06"]) == 0


def test_engine_draft_env_does_not_break_other_modes(monkeypatch: object) -> None:
    """``PGW_ENGINE_DRAFT_AHEAD`` / ``PGW_ENGINE_DRAFT_MODEL`` set for an engine run must not make a client with
    speculation off (or the engine without the draft model) fail in the same process."""
    import pytest

    from pgw.sdk.options import SDKOptions

    mp = pytest.MonkeyPatch()
    try:
        mp.setenv("PGW_ENGINE_DRAFT_AHEAD", "1")
        mp.setenv("PGW_ENGINE_DRAFT_MODEL", "1")
        build = next(getattr(SDKOptions, n) for n in ("from_env", "resolve", "build") if hasattr(SDKOptions, n))
        off = build(speculation="off")
        assert off.speculation == "off" and not off.engine_draft_ahead and not off.engine_draft_model
        eng = build(speculation="engine")
        assert eng.engine_draft_model and eng.engine_draft_ahead
        mp.delenv("PGW_ENGINE_DRAFT_MODEL")
        eng2 = build(speculation="engine")
        assert not eng2.engine_draft_ahead
    finally:
        mp.undo()

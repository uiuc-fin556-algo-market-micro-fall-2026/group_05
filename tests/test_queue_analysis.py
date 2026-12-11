"""Queue statistics over fill tapes. All inputs are invented synthetic order flow."""

from __future__ import annotations

import pytest

from marketmaker.execution import ASK, BID, GridSpec, TapeBuilder
from marketmaker.execution.queue_analysis import analyze_tape
from marketmaker.execution.synthetic import SyntheticMarket, synthetic_session

SECOND = 1_000_000_000
OPEN = 34_200 * SECOND
TICK = 100
PX = 1_000_000  # 100.0000 USD


def build(rows: list[dict[str, object]], span: int) -> object:
    spec = GridSpec(interval_ns=SECOND, start_ns=OPEN, end_ns=OPEN + span * SECOND)
    return TapeBuilder("TEST", "20250102", spec).feed_all(rows).finish()


def test_known_scenario_scores_each_rule() -> None:
    market = SyntheticMarket()
    market.submit(OPEN - SECOND, BID, PX - TICK, 300)
    market.submit(OPEN - SECOND, ASK, PX + TICK, 300)
    market.submit(OPEN + 100, BID, PX - TICK, 200)  # joins behind our bid
    market.submit(OPEN + 200, ASK, PX - TICK, 300, ioc=True)  # the 300 ahead of us
    market.submit(OPEN + 300, ASK, PX - TICK, 150, ioc=True)  # reaches the order behind
    market.submit(OPEN + 9 * SECOND + 5, BID, PX - 10 * TICK, 100)  # moves the clock on
    tape = build(market.rows, span=10)

    # every=1000 keeps only the placement at row 0: one bid and one ask.
    stats = analyze_tape(tape, qty=100, horizon=3, every=1000, latencies_ns=(0,))
    assert stats["placements"] == 2
    fp = stats["fill_probability"]
    assert fp["queue_any"]["1s"] == 0.5  # the bid fills, the ask does not
    assert fp["queue_full"]["1s"] == 0.5
    assert fp["touch"]["1s"] == 0.5
    assert fp["cross"]["3s"] == 0.0  # the ask never came down to our bid
    assert stats["markout_placements"] == {
        "all_placements": 2,
        "queue": 1,
        "touch": 1,
        "cross": 0,
    }
    # Bid at 99.99; after the fill the book is 99.99 (50 left) / 100.01: mid 100.00.
    assert stats["markout_cents_per_share"]["queue"]["0s"] == pytest.approx(1.0)


def test_random_flow_statistics_are_consistent() -> None:
    tape = build(synthetic_session(3, seconds=240, start_ns=OPEN), span=240)
    stats = analyze_tape(tape, horizon=6, latencies_ns=(0, 1_000_000, SECOND))
    assert stats["placements"] > 100
    for rule, by_h in stats["fill_probability"].items():
        values = list(by_h.values())
        assert all(0.0 <= v <= 1.0 for v in values), rule
        assert values == sorted(values), rule  # longer horizon, never fewer fills
    fp = stats["fill_probability"]
    for label in fp["queue_any"]:
        assert fp["queue_full"][label] <= fp["queue_any"][label]
    # Later entry means later priority and later activation: never more fills.
    latency = stats["queue_latency_fill_probability"]
    for label in ("1s", "6s"):
        assert latency["1000ms"][label] <= latency["1ms"][label] <= latency["0ms"][label]
    assert latency["0ms"]["1s"] == fp["queue_any"]["1s"]
    assert sum(stats["queue_ahead"]["placements"]) == stats["placements"]


def test_rejects_bad_arguments() -> None:
    tape = build(synthetic_session(1, seconds=30, start_ns=OPEN), span=30)
    with pytest.raises(ValueError):
        analyze_tape(tape, qty=0)
    with pytest.raises(ValueError):
        analyze_tape(tape, horizon=0)

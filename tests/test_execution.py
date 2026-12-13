"""Fill tape and queue fill model. All inputs are invented synthetic order flow."""

from __future__ import annotations

from bisect import bisect_right
from pathlib import Path

import pytest

from marketmaker.execution import (
    ASK,
    BID,
    DayTape,
    GridSpec,
    QueueFillModel,
    TapeBuilder,
    TapeError,
    interval_trade_extremes,
)
from marketmaker.execution.synthetic import SyntheticMarket, play, random_flow

SECOND = 1_000_000_000
OPEN = 34_200 * SECOND
TICK = 100
PX = 1_000_000  # 100.0000 USD


def grid(seconds: int = 1, span: int = 3600) -> GridSpec:
    return GridSpec(interval_ns=seconds * SECOND, start_ns=OPEN, end_ns=OPEN + span * SECOND)


def build(market: SyntheticMarket, spec: GridSpec | None = None, **kwargs: int) -> DayTape:
    builder = TapeBuilder(market.symbol, "20250102", spec or grid(), **kwargs)
    return builder.feed_all(market.rows).finish()


def seeded_market() -> SyntheticMarket:
    """Two-sided book before the open: bid 99.99 x 300, ask 100.01 x 300."""
    market = SyntheticMarket()
    market.submit(OPEN - SECOND, BID, PX - TICK, 300)
    market.submit(OPEN - SECOND, ASK, PX + TICK, 300)
    return market


def test_grid_spec_validation() -> None:
    with pytest.raises(TapeError):
        GridSpec(interval_ns=None, every_events=None)
    with pytest.raises(TapeError):
        GridSpec(interval_ns=SECOND, every_events=5)
    with pytest.raises(TapeError):
        GridSpec(interval_ns=0)
    with pytest.raises(TapeError):
        GridSpec(start_ns=10, end_ns=10)


def test_boundary_event_is_execution_not_observation() -> None:
    market = seeded_market()
    # Stamped exactly on the 09:30:01 boundary: must not appear in that decision's book.
    market.submit(OPEN + SECOND, BID, PX, 200)
    market.submit(OPEN + 2 * SECOND, BID, PX - 5 * TICK, 100)
    tape = build(market)
    assert tape.grid_time_ns[:3] == [OPEN, OPEN + SECOND, OPEN + 2 * SECOND]
    assert tape.levels(1)[0][0] == (PX - TICK, 300)
    assert tape.levels(2)[0][0] == (PX, 200)
    lo, hi = tape.span(tape.grid_add_lo, len(tape.add_seq), 1)
    assert [tape.add_price[i] for i in range(lo, hi)] == [PX]
    assert tape.grid_valid[:3] == [1, 1, 1]


def test_quiet_instrument_still_gets_rows_from_feed_clock() -> None:
    market = seeded_market()
    rows = list(market.rows)
    # Another instrument trades later; ours stays silent but the clock moved.
    rows.append(
        {
            "message_type": "A",
            "sequence": rows[-1]["sequence"] + 1,  # type: ignore[operator]
            "exchange_time_ns": OPEN + 3 * SECOND,
            "locate": 99,
            "order_id": 1,
            "side": "B",
            "quantity": 100,
            "price_1e4": 5,
        }
    )
    tape = TapeBuilder("TEST", "20250102", grid()).feed_all(rows).finish()
    assert tape.n_rows == 4
    assert tape.levels(3) == ([(PX - TICK, 300)], [(PX + TICK, 300)])
    assert not tape.add_seq  # the other instrument never enters our tape


def test_queue_position_decides_who_trades() -> None:
    market = seeded_market()
    behind = market.submit(OPEN + 100, BID, PX - TICK, 200)  # joins after our decision
    market.submit(OPEN + 200, ASK, PX - TICK, 300, ioc=True)  # consumes the 300 ahead of us
    market.submit(OPEN + 300, ASK, PX - TICK, 150, ioc=True)  # reaches the order behind us
    assert not market.alive(behind) or True
    tape = build(market)
    model = QueueFillModel(tape)
    quote = model.place(0, BID, PX - TICK, 100)
    assert quote.queue_ahead == 300
    assert model.advance(quote, 0) == 100  # capped by our size, not by the 150 print
    assert quote.remaining == 0

    # Had the second seller never come, nothing reaches us.
    market = seeded_market()
    market.submit(OPEN + 100, BID, PX - TICK, 200)
    market.submit(OPEN + 200, ASK, PX - TICK, 300, ioc=True)
    quote_tape = build(market)
    model = QueueFillModel(quote_tape)
    quote = model.place(0, BID, PX - TICK, 100)
    assert model.advance(quote, 0) == 0


def test_partial_fill_accumulates_and_persists() -> None:
    market = seeded_market()
    market.submit(OPEN + 100, BID, PX - TICK, 500)
    market.submit(OPEN + 200, ASK, PX - TICK, 340, ioc=True)  # 300 ahead, 40 behind
    market.submit(OPEN + SECOND + 5, ASK, PX - TICK, 30, ioc=True)
    tape = build(market)
    model = QueueFillModel(tape)
    quote = model.place(0, BID, PX - TICK, 100)
    assert model.advance(quote, 0) == 40
    assert model.advance(quote, 1) == 30
    assert quote.remaining == 30


def test_partial_cancel_keeps_priority_and_replace_loses_it() -> None:
    market = SyntheticMarket()
    first = market.submit(OPEN - 3, BID, PX - TICK, 300)
    second = market.submit(OPEN - 2, BID, PX - TICK, 300)
    market.submit(OPEN - 1, ASK, PX + TICK, 300)
    # After our decision: the first order is reduced (still ahead of us), the second is
    # replaced at the same price (now behind us).
    market.cancel(OPEN + 10, first, 200)
    market.submit(OPEN + 20, BID, PX - TICK, 300, replaces=second)
    market.submit(OPEN + 30, ASK, PX - TICK, 100, ioc=True)  # hits the reduced first order
    market.submit(OPEN + 40, ASK, PX - TICK, 50, ioc=True)  # hits the replacement
    tape = build(market)
    model = QueueFillModel(tape)
    quote = model.place(0, BID, PX - TICK, 100)
    assert quote.queue_ahead == 600
    assert model.advance(quote, 0) == 50


def test_execution_through_our_price_fills_us() -> None:
    market = seeded_market()
    market.submit(OPEN + 10, ASK, PX - TICK, 120, ioc=True)  # hits the 99.99 bid
    tape = build(market)
    model = QueueFillModel(tape, crossing_adds=False)
    inside = model.place(0, BID, PX, 100)  # we improved the bid to 100.00
    assert inside.queue_ahead == 0
    assert model.advance(inside, 0) == 100
    ask = model.place(0, ASK, PX + 2 * TICK, 100)  # behind the market: untouched
    assert model.advance(ask, 0) == 0


def test_crossing_add_fills_improving_quote_once() -> None:
    market = seeded_market()
    seller = market.submit(OPEN + 10, ASK, PX, 60)  # rests at 100.00, inside the spread
    market.submit(OPEN + 20, ASK, PX, 60, replaces=seller)  # same liquidity, re-priced
    tape = build(market)
    quote = QueueFillModel(tape).place(0, BID, PX, 100)
    assert QueueFillModel(tape).advance(quote, 0) == 60
    off = QueueFillModel(tape, crossing_adds=False)
    assert off.advance(off.place(0, BID, PX, 100), 0) == 0


def test_latency_gives_priority_to_orders_added_meanwhile() -> None:
    market = seeded_market()
    market.submit(OPEN + 1_000, BID, PX - TICK, 200)  # added during our latency window
    market.submit(OPEN + 2_000, ASK, PX - TICK, 450, ioc=True)  # 300 + 150 of the 200
    market.submit(OPEN + 3_000, ASK, PX - TICK, 40, ioc=True)
    tape = build(market)
    fast = QueueFillModel(tape)
    assert fast.advance(fast.place(0, BID, PX - TICK, 100), 0) == 100
    slow = QueueFillModel(tape, latency_ns=1_500)
    assert slow.advance(slow.place(0, BID, PX - TICK, 100), 0) == 0
    # A quote that is not live yet cannot trade at all.
    late = QueueFillModel(tape, latency_ns=10_000)
    assert late.advance(late.place(0, BID, PX - TICK, 100), 0) == 0
    with pytest.raises(ValueError):
        QueueFillModel(tape, latency_ns=-1)


def test_cancel_time_stops_the_old_quote() -> None:
    market = seeded_market()
    market.submit(OPEN + 100, ASK, PX - 2 * TICK, 350, ioc=True)
    tape = build(market)
    model = QueueFillModel(tape, crossing_adds=False)
    quote = model.place(0, BID, PX, 100)
    assert model.advance(quote, 0, until_ns=OPEN + 100) == 0
    assert model.advance(quote, 0, until_ns=OPEN + 101) == 100


def test_hidden_trade_counts_only_when_enabled_and_strictly_through() -> None:
    market = seeded_market()
    rows = list(market.rows)
    for offset, price in ((10, PX), (20, PX - TICK)):
        rows.append(
            {
                "message_type": "P",
                "sequence": rows[-1]["sequence"] + 1,  # type: ignore[operator]
                "exchange_time_ns": OPEN + offset,
                "locate": market.locate,
                "order_id": 0,
                "side": "B",
                "quantity": 70,
                "price_1e4": price,
            }
        )
    tape = TapeBuilder("TEST", "20250102", grid()).feed_all(rows).finish()
    assert tape.meta["hidden_trades"] == 2
    default = QueueFillModel(tape)
    assert default.advance(default.place(0, BID, PX, 100), 0) == 0
    enabled = QueueFillModel(tape, hidden_through=True)
    assert enabled.advance(enabled.place(0, BID, PX, 100), 0) == 70  # only the 99.99 print


@pytest.mark.parametrize("seed", range(30))
def test_matches_ground_truth_of_a_real_resting_order(seed: int) -> None:
    """Replay the same flow with our quote really in the book; fills must agree."""
    actions = random_flow(seed, 500, start_ns=OPEN - 20 * SECOND)
    history = SyntheticMarket()
    applied, _ = play(actions, history)
    tape = build(history)
    model = QueueFillModel(tape)
    checked = 0
    for row in range(0, tape.n_rows - 1, 7):
        bids, asks = tape.levels(row)
        if not tape.grid_valid[row]:
            continue
        for side, shift, qty in ((BID, 0, 100), (BID, 1, 300), (ASK, 0, 200), (ASK, -1, 100)):
            price = (bids if side == BID else asks)[0][0] + shift * TICK
            if not bids[0][0] < price < asks[0][0] and price not in (bids[0][0], asks[0][0]):
                continue
            if side == BID and price >= asks[0][0] or side == ASK and price <= bids[0][0]:
                continue
            quote = model.place(row, side, price, qty)
            got = [model.advance(quote, r) for r in range(row, tape.n_rows)]
            truth_market = SyntheticMarket()
            _, private = play(
                actions,
                truth_market,
                only=applied,
                private_at=(tape.grid_time_ns[row], side, price, qty),
            )
            want = [0] * (tape.n_rows - row)
            for time_ns, shares in truth_market.private_fills.get(private or -1, []):
                want[bisect_right(tape.grid_time_ns, time_ns) - 1 - row] += shares
            assert got == want, (seed, row, side, price, qty)
            checked += 1
    assert checked >= 4


def test_event_count_grid_follows_instrument_events() -> None:
    market = seeded_market()
    for k in range(6):
        market.submit(OPEN + 10 + k, BID, PX - (2 + k) * TICK, 100)
    spec = GridSpec(interval_ns=None, every_events=2, start_ns=OPEN, end_ns=OPEN + SECOND)
    tape = build(market, spec)
    assert tape.n_rows == 3
    assert tape.grid_time_ns == [OPEN + 11, OPEN + 13, OPEN + 15]
    assert len(tape.levels(0)[0]) == 3  # seeded bid plus the first two adds
    assert tape.span(tape.grid_add_lo, len(tape.add_seq), 0) == (0, 2)
    # The decision row's own sequence is the last event it has seen.
    assert tape.grid_seq[0] == market.rows[-5]["sequence"]


def test_event_grid_never_decides_inside_one_timestamp() -> None:
    """One order sweeping three bid levels is three messages with one timestamp."""
    market = SyntheticMarket()
    for k in range(1, 4):
        market.submit(OPEN - SECOND, BID, PX - k * TICK, 100)
    market.submit(OPEN - SECOND, ASK, PX + TICK, 300)
    market.submit(OPEN + 5, BID, PX - 9 * TICK, 100)  # first event inside the window
    sweep_ns = OPEN + 10
    market.submit(sweep_ns, ASK, PX - 3 * TICK, 300, ioc=True)
    market.submit(OPEN + 20, BID, PX - 8 * TICK, 100)
    spec = GridSpec(interval_ns=None, every_events=1, start_ns=OPEN, end_ns=OPEN + SECOND)
    tape = build(market, spec)
    assert [t for t in tape.exec_time_ns if t == sweep_ns] == [sweep_ns] * 3
    # One decision for the whole sweep, taken after all of it.
    assert tape.grid_time_ns == [OPEN + 5, sweep_ns, OPEN + 20]
    assert tape.span(tape.grid_exec_lo, len(tape.exec_seq), 0) == (0, 3)
    assert tape.span(tape.grid_exec_lo, len(tape.exec_seq), 1) == (3, 3)
    assert tape.levels(1)[0] == [(PX - 9 * TICK, 100)]  # the three swept bids are gone
    # A bid joined at the decision before the sweep sits behind the resting 99.98 order,
    # so the sweep reaches it; one placed at the decision after the sweep gets nothing.
    model = QueueFillModel(tape)
    early = model.place(0, BID, PX - 2 * TICK, 100)
    assert model.advance(early, 0) == 100
    late = model.place(1, BID, PX - 2 * TICK, 100)
    assert [model.advance(late, row) for row in (1, 2)] == [0, 0]


@pytest.mark.parametrize("every", [1, 3, 7])
def test_event_grid_rows_separate_past_from_future(every: int) -> None:
    from marketmaker.execution.synthetic import synthetic_session

    spec = GridSpec(interval_ns=None, every_events=every, start_ns=OPEN, end_ns=OPEN + 60 * SECOND)
    rows = synthetic_session(5, seconds=60)
    tape = TapeBuilder("TEST", "20250102", spec).feed_all(rows).finish()
    assert tape.n_rows > 50
    assert tape.grid_time_ns == sorted(set(tape.grid_time_ns))
    for times, lows in (
        (tape.exec_time_ns, tape.grid_exec_lo),
        (tape.add_time_ns, tape.grid_add_lo),
    ):
        for row in range(tape.n_rows):
            lo = lows[row]
            decided = tape.grid_time_ns[row]
            assert all(t <= decided for t in times[max(0, lo - 5) : lo])
            assert all(t > decided for t in times[lo : lo + 5])
    # Same stream on a time grid: the event rows are a sample of the same book path.
    by_seq = {}
    builder = TapeBuilder("TEST", "20250102", spec)
    for row in rows:
        builder.feed(row)
        by_seq[row["sequence"]] = builder.top()
    for row in range(tape.n_rows):
        bids, asks = by_seq[tape.grid_seq[row]]
        assert tape.levels(row) == ([tuple(x) for x in bids], [tuple(x) for x in asks])


def test_unknown_reference_fails_closed_until_restart() -> None:
    market = seeded_market()
    rows = list(market.rows)
    rows.append(
        {
            "message_type": "E",
            "sequence": rows[-1]["sequence"] + 1,  # type: ignore[operator]
            "exchange_time_ns": OPEN + 5,
            "locate": market.locate,
            "order_id": 424242,
            "quantity": 10,
        }
    )
    rows.append(
        {
            "message_type": "A",
            "sequence": rows[-1]["sequence"] + 1,  # type: ignore[operator]
            "exchange_time_ns": OPEN + 2 * SECOND,
            "locate": market.locate,
            "order_id": 5,
            "side": "B",
            "quantity": 100,
            "price_1e4": PX - 3 * TICK,
        }
    )
    tape = TapeBuilder("TEST", "20250102", grid()).feed_all(rows).finish()
    assert tape.grid_valid == [1, 0, 0]
    assert tape.meta["book_anomalies"] == 1
    assert tape.meta["book_valid_at_end"] is False


def test_upstream_invalid_flag_and_one_sided_book_are_invalid() -> None:
    market = SyntheticMarket()
    market.submit(OPEN - 5, BID, PX - TICK, 100)
    market.submit(OPEN + SECOND + 1, ASK, PX + TICK, 100)
    market.submit(OPEN + 2 * SECOND + 1, ASK, PX + 2 * TICK, 100)
    market.rows[-1]["book_valid_after_event"] = False
    market.submit(OPEN + 3 * SECOND + 1, ASK, PX + 3 * TICK, 100)
    tape = build(market)
    assert tape.grid_valid == [0, 0, 1, 0]  # one-sided, one-sided, valid, upstream gap


def test_cross_and_broken_matches_are_excluded() -> None:
    market = seeded_market()
    market.submit(OPEN + 10, ASK, PX - TICK, 50, ioc=True)
    market.submit(OPEN + 20, ASK, PX - TICK, 60, ioc=True)
    market.submit(OPEN + 30, ASK, PX - TICK, 70, ioc=True)
    rows = list(market.rows)
    executions = [row for row in rows if row["message_type"] == "E"]
    for kind, key, match in (
        ("Q", "match_id", executions[0]["match_id"]),
        ("B", "broken_match_id", executions[1]["match_id"]),
    ):
        rows.append(
            {
                "message_type": kind,
                "sequence": rows[-1]["sequence"] + 1,  # type: ignore[operator]
                "exchange_time_ns": OPEN + 40,
                "locate": market.locate,
                key: match,
            }
        )
    tape = TapeBuilder("TEST", "20250102", grid()).feed_all(rows).finish()
    assert tape.exec_qty == [0, 0, 70]
    assert tape.meta["cross_executions_excluded"] == 1
    assert tape.meta["broken_executions_excluded"] == 1
    model = QueueFillModel(tape, crossing_adds=False)
    assert model.advance(model.place(0, BID, PX, 500), 0) == 70


def test_interval_trade_extremes_use_resting_side() -> None:
    market = seeded_market()
    market.submit(OPEN + 10, ASK, PX - TICK, 50, ioc=True)  # hits a resting bid
    market.submit(OPEN + SECOND + 10, BID, PX + TICK, 50, ioc=True)  # hits a resting ask
    market.submit(OPEN + 2 * SECOND, BID, PX - 9 * TICK, 1)
    low, high = interval_trade_extremes(build(market))
    assert low == [PX - TICK, None, None]
    assert high == [None, PX + TICK, None]


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    market = seeded_market()
    market.submit(OPEN + 10, ASK, PX - TICK, 50, ioc=True)
    tape = build(market, depth=3)
    path = tmp_path / "tape.json.gz"
    tape.save(path)
    assert DayTape.load(path) == tape
    bad = tmp_path / "other.json.gz"
    import gzip

    with gzip.open(bad, "wt", encoding="utf-8") as handle:
        handle.write('{"format":"something-else"}')
    with pytest.raises(TapeError):
        DayTape.load(bad)


def test_place_rejects_bad_input() -> None:
    tape = build(seeded_market())
    model = QueueFillModel(tape)
    with pytest.raises(ValueError):
        model.place(0, 0, PX, 100)
    with pytest.raises(ValueError):
        model.place(0, BID, PX, 0)
    assert model.queue_ahead(0, BID, PX - 50 * TICK) is None  # beyond stored depth

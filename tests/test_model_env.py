"""Model-facing dataset and environment. Synthetic order flow only; needs NumPy."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from marketmaker.execution import ASK, BID, DayTape, GridSpec, TapeBuilder  # noqa: E402
from marketmaker.execution.synthetic import SyntheticMarket, synthetic_session  # noqa: E402
from marketmaker.model.dataset import (  # noqa: E402
    assign_split,
    build_model_data,
    episode_starts,
    legacy_frames,
)
from marketmaker.model.env import L3EnvConfig, L3MarketMakingEnv  # noqa: E402

SECOND = 1_000_000_000
OPEN = 34_200 * SECOND
TICK = 100
PX = 1_000_000


def session_tape(seed: int = 3, seconds: int = 240, day: str = "20000101") -> DayTape:
    grid = GridSpec(interval_ns=SECOND, start_ns=OPEN, end_ns=OPEN + seconds * SECOND)
    return (
        TapeBuilder("TEST", day, grid).feed_all(synthetic_session(seed, seconds=seconds)).finish()
    )


def with_features(tapes: list[DayTape]):  # type: ignore[no-untyped-def]
    data = build_model_data(tapes)
    data.features = np.zeros((len(data), 4))
    return data


def small_book(extra) -> DayTape:  # type: ignore[no-untyped-def]
    """Depth-1 tape: bid 99.99 x 300 / ask 100.01 x 300, then ``extra(market)``."""
    market = SyntheticMarket()
    market.submit(OPEN - SECOND, BID, PX - TICK, 300)
    market.submit(OPEN - SECOND, ASK, PX + TICK, 300)
    extra(market)
    # Keep the book two-sided and the clock running through four decisions.
    for k in range(1, 5):
        market.submit(OPEN + k * SECOND + 900_000_000, ASK, PX + 40 * TICK, 1, ioc=False)
    grid = GridSpec(interval_ns=SECOND, start_ns=OPEN, end_ns=OPEN + 10 * SECOND)
    return TapeBuilder("TEST", "20000101", grid, depth=1).feed_all(market.rows).finish()


QUOTE_AT_TOUCH = L3EnvConfig(episode_len=3, max_spread=0.02, max_bias=0.0)


def test_dataset_units_and_validity() -> None:
    tape = session_tape()
    data = build_model_data([tape])
    assert len(data) == tape.n_rows
    assert data.lob.shape == (tape.n_rows, 40)
    row = int(np.flatnonzero(data.valid)[0])
    bids, asks = tape.levels(row)
    assert data.best_bid[row] == pytest.approx(bids[0][0] / 1e4)
    assert data.best_ask[row] == pytest.approx(asks[0][0] / 1e4)
    assert data.lob[row, 0] == data.best_ask[row] and data.lob[row, 2] == data.best_bid[row]
    assert data.lob[row, 1] == asks[0][1] and data.lob[row, 3] == bids[0][1]
    assert data.mid[row] == pytest.approx((bids[0][0] + asks[0][0]) / 2e4)
    assert int(data.bid_i[row]) == bids[0][0]


def test_thin_book_rows_are_invalid() -> None:
    tape = small_book(lambda market: None)
    assert build_model_data([tape]).valid.all()
    grid = GridSpec(interval_ns=SECOND, start_ns=OPEN, end_ns=OPEN + 10 * SECOND)
    market = SyntheticMarket()
    market.submit(OPEN - SECOND, BID, PX - TICK, 300)
    market.submit(OPEN - SECOND, ASK, PX + TICK, 300)
    market.submit(OPEN + SECOND + 1, ASK, PX + 2 * TICK, 300)
    deep = TapeBuilder("TEST", "20000101", grid, depth=2).feed_all(market.rows).finish()
    assert not build_model_data([deep]).valid.any()  # only one bid level for depth 2


def test_episodes_stay_inside_one_session_and_split_is_chronological() -> None:
    tapes = [session_tape(1, day="20000101"), session_tape(2, day="20000102")]
    data = build_model_data(tapes)
    starts = episode_starts(data, 30, 50)
    assert starts
    for start in starts:
        assert data.row_tape[start - 49] == data.row_tape[start + 30]
        assert data.valid[start - 49 : start + 31].all()
    assert all(b - a >= 30 for a, b in zip(starts, starts[1:], strict=False))

    assign_split(data, 30, 50, train_frac=0.5)
    assert data.train_episode_starts and data.test_episode_starts
    last_train_row = data.train_episode_starts[-1] + 30
    assert min(data.test_episode_starts) - 49 > last_train_row

    assign_split(data, 30, 50, test_sessions=1)
    assert {int(data.row_tape[s]) for s in data.train_episode_starts} == {0}
    assert {int(data.row_tape[s]) for s in data.test_episode_starts} == {1}
    with pytest.raises(ValueError):
        assign_split(data, 30, 50, test_sessions=2)


def test_invalid_rows_break_episodes() -> None:
    data = build_model_data([session_tape()])
    clean = episode_starts(data, 30, 50)
    data.valid[clean[1] + 5] = False
    assert clean[1] not in episode_starts(data, 30, 50)


@pytest.mark.parametrize("mode", ["queue", "touch", "cross"])
def test_episode_runs_flat_and_within_limits(mode: str) -> None:
    data = with_features([session_tape()])
    config = L3EnvConfig(fill_mode=mode, omega=2, max_spread=0.04)
    env = L3MarketMakingEnv(data, config)
    rng = np.random.default_rng(0)
    for start in episode_starts(data, config.episode_len, 50):
        obs = env.reset(start)
        assert obs.shape == (6,)
        done = False
        steps = 0
        while not done:
            obs, reward, done, info = env.step(float(rng.random()), float(rng.random()))
            assert abs(info["inv"]) <= config.omega + 1e-9 or done
            assert np.isfinite(reward)
            steps += 1
        assert steps == config.episode_len
        assert env.shares == 0 and env.inv == 0
        assert np.isfinite(env.cash)


def test_quotes_are_tick_aligned_post_only_and_respect_the_touch() -> None:
    data = with_features([session_tape()])
    start = episode_starts(data, 30, 50)[0]
    rng = np.random.default_rng(1)
    for touch_floor in (True, False):
        env = L3MarketMakingEnv(data, L3EnvConfig(touch_floor=touch_floor, max_bias=0.2))
        env.reset(start)
        for shares in (0, 500, -500):
            env.shares = shares
            for _ in range(50):
                bid, ask = env.quote_prices(float(rng.random()), float(rng.random()))
                assert bid % TICK == 0 and ask % TICK == 0 and bid < ask
                assert bid < data.ask_i[start] and ask > data.bid_i[start]
                if touch_floor:
                    assert bid <= data.bid_i[start] and ask >= data.ask_i[start]


def test_queue_rule_never_fills_more_than_the_touch_rule_in_one_step() -> None:
    data = with_features([session_tape(5)])
    queue = L3MarketMakingEnv(data, L3EnvConfig(fill_mode="queue", crossing_adds=False))
    touch = L3MarketMakingEnv(data, L3EnvConfig(fill_mode="touch"))
    seen_gap = False
    for start in range(60, len(data) - 31):
        if not data.valid[start : start + 2].all():
            continue
        queue.reset(start)
        touch.reset(start)
        _, _, _, q = queue.step(0.0, 0.0)
        _, _, _, t = touch.step(0.0, 0.0)
        assert q["bought"] <= t["bought"] and q["sold"] <= t["sold"]
        seen_gap = seen_gap or q["bought"] < t["bought"] or q["sold"] < t["sold"]
    assert seen_gap  # the optimistic rule really does fill more on this tape


def test_kept_quote_keeps_its_place_and_requote_goes_to_the_back() -> None:
    def flow(market: SyntheticMarket) -> None:
        market.submit(OPEN + 100, BID, PX - TICK, 200)  # joins behind a quote from row 0
        market.submit(OPEN + 200, ASK, PX - TICK, 300, ioc=True)  # clears the 300 ahead
        market.submit(OPEN + SECOND + 100, ASK, PX - TICK, 100, ioc=True)  # next in line

    data = with_features([small_book(flow)])
    kept = L3MarketMakingEnv(data, QUOTE_AT_TOUCH)
    kept.reset(0)
    _, _, _, first = kept.step(0.0, 1.0)
    _, _, _, second = kept.step(0.0, 1.0)
    assert first["bought"] == 0 and second["bought"] == 100
    assert kept.stats["kept_quotes"] >= 1

    fresh = L3MarketMakingEnv(data, QUOTE_AT_TOUCH)
    fresh.reset(1)  # first quotes at row 1: now behind the 200 that arrived meanwhile
    _, _, _, late = fresh.step(0.0, 1.0)
    assert late["bought"] == 0
    assert fresh.stats["queue_ahead_sum"] == 200 + 300  # displayed bid and ask queues


def test_partial_fills_are_accounted_in_shares() -> None:
    def flow(market: SyntheticMarket) -> None:
        market.submit(OPEN + 100, BID, PX - TICK, 500)
        market.submit(OPEN + 200, ASK, PX - TICK, 340, ioc=True)  # 300 ahead, 40 for us

    data = with_features([small_book(flow)])
    env = L3MarketMakingEnv(data, QUOTE_AT_TOUCH)
    env.reset(0)
    _, _, _, info = env.step(0.0, 1.0)
    assert info["bought"] == 40 and env.shares == 40
    assert env.inv == pytest.approx(0.4)
    assert env.cash == pytest.approx(-40 * 99.99)
    assert info["volume"] == pytest.approx(40 * 99.99)


def test_latency_keeps_the_new_quote_out_of_early_trades() -> None:
    def flow(market: SyntheticMarket) -> None:
        market.submit(OPEN + 100, BID, PX - TICK, 200)
        market.submit(OPEN + 200, ASK, PX - TICK, 400, ioc=True)

    data = with_features([small_book(flow)])
    fast = L3MarketMakingEnv(data, QUOTE_AT_TOUCH)
    fast.reset(0)
    assert fast.step(0.0, 1.0)[3]["bought"] == 100
    from dataclasses import replace

    slow = L3MarketMakingEnv(data, replace(QUOTE_AT_TOUCH, latency_ns=150))
    slow.reset(0)
    assert slow.step(0.0, 1.0)[3]["bought"] == 0  # the 200 arrived first and took the print


@pytest.mark.parametrize(
    ("latency_ns", "behind_at", "sell_at", "fill_step", "filled"),
    [
        # The old bid trades in the interval of the decision that replaced it.
        (SECOND // 2, 600_000_000, SECOND + 100, 1, 100),
        # Its cancel is still in flight one interval later.
        (3 * SECOND // 2, 1_600_000_000, 2_200_000_000, 2, 100),
        # The sell arrives after the cancel: nothing trades.
        (3 * SECOND // 2, 1_600_000_000, 2_600_000_000, 2, 0),
    ],
)
def test_replaced_quote_trades_at_its_own_price_until_the_cancel_arrives(
    latency_ns: int, behind_at: int, sell_at: int, fill_step: int, filled: int
) -> None:
    def flow(market: SyntheticMarket) -> None:
        market.submit(OPEN + behind_at, BID, PX - TICK, 200)  # behind our live bid
        market.submit(OPEN + sell_at, ASK, PX - TICK, 400, ioc=True)  # 300 ahead, 100 behind

    from dataclasses import replace

    data = with_features([small_book(flow)])
    config = replace(QUOTE_AT_TOUCH, max_spread=0.06, latency_ns=latency_ns)
    env = L3MarketMakingEnv(data, config)
    env.reset(0)
    infos = [env.step(0.0, 1 / 3)[3]]  # bid at the touch, 99.99
    assert env.quote_prices(0.0, 1.0)[0] == PX - 3 * TICK
    infos.append(env.step(0.0, 1.0)[3])  # re-priced to 99.97; the 99.99 bid is still live
    infos.append(env.step(0.0, 1.0)[3])
    assert [int(info["bought"]) for info in infos] == [
        filled if step == fill_step else 0 for step in range(3)
    ]
    # Booked at the price of the quote that traded, not at the new quote's price.
    assert infos[fill_step]["bought_usd"] == pytest.approx(filled * 99.99)
    # The episode ends here and the position is sold at the 99.99 bid: bought at 99.99,
    # the round trip is flat. Booking the fill at the new 99.97 quote would show +2.00.
    assert env.shares == 0 and env.cash == pytest.approx(0.0, abs=1e-6)


def test_quote_that_would_cross_on_arrival_is_rejected() -> None:
    def flow(market: SyntheticMarket) -> None:
        market.submit(OPEN + 100, ASK, PX - TICK, 300, ioc=True)  # the 99.99 bid is gone
        market.submit(OPEN + 200, ASK, PX - TICK, 100)  # an ask rests at our price
        market.submit(OPEN + 600_000_000, ASK, PX - 2 * TICK, 100)  # after we arrive
        market.submit(OPEN + 700_000_000, BID, PX - 3 * TICK, 300)

    from dataclasses import replace

    from marketmaker.execution.queue import QueueFillModel

    tape = small_book(flow)
    naive = QueueFillModel(tape, latency_ns=SECOND // 2)
    stale = naive.place(0, BID, PX - TICK, 100)
    assert not stale.rejected and naive.advance(stale, 0) == 100  # bought above the market
    checked = QueueFillModel(tape, latency_ns=SECOND // 2, post_only_on_arrival=True)
    late = checked.place(0, BID, PX - TICK, 100)
    assert late.rejected and checked.advance(late, 0) == 0
    # No latency: the quote is in the book before the market moves, so nothing changes.
    prompt = QueueFillModel(tape, post_only_on_arrival=True)
    assert not prompt.place(0, BID, PX - TICK, 100).rejected

    env = L3MarketMakingEnv(
        with_features([tape]), replace(QUOTE_AT_TOUCH, latency_ns=SECOND // 2, episode_len=1)
    )
    env.reset(0)
    assert env.step(0.0, 1.0)[3]["bought"] == 0
    assert env.stats["rejected_quotes"] == 1


def test_closing_crosses_the_spread_and_pays_the_fee() -> None:
    def flow(market: SyntheticMarket) -> None:
        market.submit(OPEN + 100, ASK, PX - 2 * TICK, 400, ioc=True)  # trades through 99.99
        market.submit(OPEN + 200, BID, PX - TICK, 300)  # bid side comes back

    data = with_features([small_book(flow)])
    for close, fee in (("touch", 0.003), ("mid", 0.0)):
        from dataclasses import replace

        config = replace(
            QUOTE_AT_TOUCH, fill_mode="touch", terminal_close=close, taker_fee=fee, episode_len=1
        )
        env = L3MarketMakingEnv(data, config)
        env.reset(0)
        _, _, done, info = env.step(0.0, 1.0)
        assert done and info["bought"] == 100 and env.shares == 0
        exit_price = 99.99 if close == "touch" else 100.00
        assert env.cash == pytest.approx(100 * (exit_price - 99.99) - 100 * fee)

    env = L3MarketMakingEnv(data, replace(QUOTE_AT_TOUCH, fill_mode="touch", taker_fee=0.003))
    env.reset(0)
    env.step(0.0, 1.0)
    _, _, _, info = env.step(0.0, 0.0, close_position=True)
    assert env.shares == 0 and info["volume"] == pytest.approx(100 * 99.99)
    assert env.cash == pytest.approx(-0.3)


def test_closing_cost_is_part_of_the_reward() -> None:
    def flow(market: SyntheticMarket) -> None:
        market.submit(OPEN + 100, ASK, PX - 2 * TICK, 400, ioc=True)
        market.submit(OPEN + 200, BID, PX - TICK, 300)

    from dataclasses import replace

    data = with_features([small_book(flow)])
    rewards, cash = {}, {}
    for close in ("touch", "mid"):
        config = replace(
            QUOTE_AT_TOUCH, fill_mode="touch", terminal_close=close, episode_len=1, zeta=0.0
        )
        env = L3MarketMakingEnv(data, config)
        env.reset(0)
        _, rewards[close], done, info = env.step(0.0, 1.0)
        assert done and info["bought"] == 100
        cash[close] = env.cash
    # Bought 100 at 99.99; the next mid is 100.00. Closing at the mid keeps the 1.00 USD,
    # closing at the 99.99 bid gives it back, and the learner must see that difference:
    # the lost 1.00 enters once as mark-to-market loss and once as trading PnL.
    assert cash["mid"] - cash["touch"] == pytest.approx(1.0)
    assert rewards["mid"] - rewards["touch"] == pytest.approx(2.0)
    env = L3MarketMakingEnv(
        data, replace(QUOTE_AT_TOUCH, fill_mode="touch", episode_len=1, zeta=0.0, taker_fee=0.003)
    )
    env.reset(0)
    assert rewards["touch"] - env.step(0.0, 1.0)[1] == pytest.approx(0.3)


def test_cross_rule_needs_the_market_strictly_through_the_quote() -> None:
    def flow(lands: int):  # type: ignore[no-untyped-def]
        def play(market: SyntheticMarket) -> None:
            # The resting bids are taken out and a new ask rests at ``lands``.
            market.submit(OPEN + 100, ASK, lands, 400)

        return play

    from dataclasses import replace

    config = replace(QUOTE_AT_TOUCH, fill_mode="cross", episode_len=1)
    for lands, bought in ((PX - TICK, 0), (PX - 2 * TICK, 100)):
        data = with_features([small_book(flow(lands))])
        assert data.bid_i[0] == PX - TICK and data.ask_i[1] == lands
        env = L3MarketMakingEnv(data, config)
        env.reset(0)
        assert env.quote_prices(0.0, 1.0)[0] == PX - TICK
        assert env.step(0.0, 1.0)[3]["bought"] == bought


def test_split_keeps_every_symbol_of_a_date_on_one_side() -> None:
    from marketmaker.model.dataset import split_dates

    def tape(symbol: str, day: str, seed: int) -> DayTape:
        grid = GridSpec(interval_ns=SECOND, start_ns=OPEN, end_ns=OPEN + 200 * SECOND)
        rows = synthetic_session(seed, seconds=200, symbol=symbol)
        return TapeBuilder(symbol, day, grid).feed_all(rows).finish()

    days = ("20000103", "20000104", "20000105", "20000106")
    tapes = [tape(sym, day, 7 * i + j) for i, day in enumerate(days) for j, sym in enumerate("AB")]
    data = with_features(tapes)

    def dates(starts: list[int]) -> set[str]:
        return {tapes[int(data.row_tape[s])].session for s in starts}

    def symbols(starts: list[int]) -> set[str]:
        return {tapes[int(data.row_tape[s])].symbol for s in starts}

    assign_split(data, 30, 50, val_dates=["20000105"], test_dates=["20000106"])
    assert dates(data.train_episode_starts) == {"20000103", "20000104"}
    assert dates(data.val_episode_starts) == {"20000105"}
    assert dates(data.test_episode_starts) == {"20000106"}
    for part in (data.train_episode_starts, data.val_episode_starts, data.test_episode_starts):
        assert symbols(part) == {"A", "B"}

    assign_split(data, 30, 50, test_sessions=2)  # the last two dates, not the last two tapes
    assert dates(data.test_episode_starts) == {"20000105", "20000106"}
    assert symbols(data.test_episode_starts) == {"A", "B"}
    assert not data.val_episode_starts

    with pytest.raises(ValueError, match="by date"):
        assign_split(data, 30, 50, train_frac=0.8)
    with pytest.raises(ValueError, match="train, then validation"):
        split_dates(days, val_dates=["20000103"], test_dates=["20000106"])
    with pytest.raises(ValueError, match="train, then validation"):
        split_dates(days, test_dates=["20000104"])
    with pytest.raises(ValueError, match="no tape"):
        split_dates(days, test_dates=["20000199"])
    with pytest.raises(ValueError, match="both"):
        split_dates(days, val_dates=["20000106"], test_dates=["20000106"])
    with pytest.raises(ValueError, match="not both"):
        split_dates(days, test_dates=["20000106"], test_sessions=1)
    with pytest.raises(ValueError, match="training date"):
        split_dates(days, test_sessions=4)
    assert split_dates(days) == (set(days), set(), set())


def test_inventory_cap_stops_quoting_that_side() -> None:
    data = with_features([session_tape(5)])
    env = L3MarketMakingEnv(data, L3EnvConfig(fill_mode="touch", omega=1, episode_len=30))
    env.reset(episode_starts(data, 30, 50)[0])
    for _ in range(29):
        _, _, _, info = env.step(0.0, 0.0)
        assert abs(info["inv"]) <= 1


def test_reset_rejects_episode_past_session_and_bad_config() -> None:
    tapes = [session_tape(1, day="20000101"), session_tape(2, day="20000102")]
    data = with_features(tapes)
    env = L3MarketMakingEnv(data, L3EnvConfig())
    boundary = data.segments()[0][1]
    with pytest.raises(ValueError):
        env.reset(boundary - 10)
    with pytest.raises(ValueError):
        env.reset(len(data) - 5)
    with pytest.raises(ValueError):
        L3EnvConfig(fill_mode="optimistic")
    with pytest.raises(ValueError):
        L3EnvConfig(trade_unit=0)
    with pytest.raises(ValueError):
        L3MarketMakingEnv(build_model_data(tapes), L3EnvConfig())


def test_legacy_frames_match_the_earlier_column_layout() -> None:
    pytest.importorskip("pandas")
    tape = session_tape()
    snapshots, ticks = legacy_frames(tape, "XYZ")
    for column in ("timestamp", "mid_price", "best_bid", "best_ask", "lob_imbalance"):
        assert column in snapshots
    assert "XYZ.bid_price_1" in snapshots and "XYZ.ask_size_10" in snapshots
    assert (snapshots["XYZ.bid_price_1"] < snapshots["XYZ.ask_price_1"]).all()
    assert snapshots["lob_imbalance"].abs().max() <= 1
    assert set(ticks["side"].unique()) <= {-1, 1}
    assert len(ticks) == sum(1 for qty in tape.exec_qty if qty)
    assert snapshots["time_ns"].dtype.kind == "i"  # integer nanoseconds preserved


def test_run_cli_refuses_output_inside_repository(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("paper_replication")
    from marketmaker.model.run import main

    with pytest.raises(SystemExit):
        main(["--synthetic", "--out", str(Path(__file__).resolve().parents[1] / "outputs" / "x")])
    with pytest.raises(SystemExit):
        main(["--out", str(tmp_path / "x")])


def test_bridge_trains_reference_agents_on_the_queue_environment(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    exp4 = pytest.importorskip("paper_replication.rl.tickfill.exp4")
    from marketmaker.model.bridge import exp4_bound, run_experiment
    from marketmaker.model.run import synthetic_tapes

    before = {
        name: getattr(exp4, name) for name in ("EPISODE_LEN", "TRADE_UNIT", "QuoteThroughEnv")
    }
    tapes = synthetic_tapes(sessions=2, seconds=400)
    config = L3EnvConfig(max_spread=0.04, episode_len=20)
    summary = run_experiment(
        tapes, config, tmp_path / "run", cppo_updates=1, ddqn_steps=1100, test_sessions=1
    )
    assert summary["backbone"].startswith("random-init")
    assert summary["feature_dim"] == 64
    assert summary["split_dates"] == {"train": ["20000101"], "val": [], "test": ["20000102"]}
    assert summary["results_val"] == {}
    assert summary["trained_under"] == "queue"
    assert set(summary["results"]) == {"queue", "touch", "cross"}
    for table in summary["results"].values():
        assert set(table) == {
            "C-PPO", "D-DQN", "Random", "Fixed(15%)", "Fixed(50%)", "Fixed(100%)", "AS",
            "Lean(15%,+1t)", "Lean(15%,+2t)", "Lean(15%,-2t)", "Lean(50%,+2t)",
        }  # fmt: skip
        assert all(np.isfinite(m["pnl_mean_usd"]) for m in table.values())
    assert (tmp_path / "run" / "metrics.json").exists()
    # The reference module is left exactly as it was.
    assert before == {name: getattr(exp4, name) for name in before}
    data = with_features(tapes)
    with exp4_bound(data, config) as bound:
        assert bound.EPISODE_LEN == 20 and bound.TRADE_UNIT == 100
        assert isinstance(bound.QuoteThroughEnv(None, "tick"), L3MarketMakingEnv)
    assert exp4.EPISODE_LEN == before["EPISODE_LEN"]


def test_diagnostics_account_for_every_fill_and_match_the_scored_pnl(tmp_path: Path) -> None:
    from marketmaker.model.dataset import assign_split
    from marketmaker.model.diagnostics import diagnose_policy

    tapes = [session_tape(3, day="20000101"), session_tape(4, day="20000102")]
    data = with_features(tapes)
    config = L3EnvConfig(fill_mode="touch", episode_len=40, max_spread=0.02)
    assign_split(data, config.episode_len, 1, test_sessions=1)
    starts = data.train_episode_starts + data.test_episode_starts

    def tight(_obs, _env):  # type: ignore[no-untyped-def]
        return 0.0, 0.0, False

    report = diagnose_policy(data, config, tight, starts, markout_rows=(1, 5), rebates=(0.002,))
    assert set(report) == {"20000101", "20000102"}
    # Replay the same episodes by hand and compare the aggregates of the second date.
    env = L3MarketMakingEnv(data, config)
    pnls, shares, edge, mark = [], 0.0, 0.0, 0.0
    _, hi = data.segments()[1]
    for start in data.test_episode_starts:
        env.reset(start)
        done = False
        while not done:
            t = env.t
            bid_i, ask_i = env.quote_prices(0.0, 0.0)
            _, _, done, info = env.step(0.0, 0.0)
            for qty, price_i, sign in ((info["bought"], bid_i, 1), (info["sold"], ask_i, -1)):
                price = price_i / 10_000
                shares += qty
                edge += qty * sign * (data.mid[t] - price)
                mark += qty * sign * (data.mid[min(t + 5, hi - 1)] - price)
        pnls.append(env.cash)
    row = report["20000102"]
    assert shares > 0 and row["episodes"] == len(data.test_episode_starts)
    assert row["pnl_mean_usd"] == pytest.approx(np.mean(pnls))
    assert row["passive_shares_per_episode"] == pytest.approx(shares / len(pnls))
    assert row["edge_at_quote_ticks_per_share"] == pytest.approx(edge / shares / 0.01)
    assert row["markout_5_rows_ticks_per_share"] == pytest.approx(mark / shares / 0.01)
    # A quote at the touch of a one-tick book sits half a tick from the mid or further.
    assert row["edge_at_quote_ticks_per_share"] >= 0.5 - 1e-9
    assert row["mean_bid_distance_ticks"] >= 0.5 - 1e-9 and row["mean_a2"] == 0.0
    assert row["pnl_mean_usd_with_rebate_0.002"] == pytest.approx(
        row["pnl_mean_usd"] + 0.002 * row["passive_shares_per_episode"]
    )
    # With the rebate in the environment itself the same policy earns exactly that much.
    paid = diagnose_policy(
        data, L3EnvConfig(**{**config.__dict__, "maker_rebate": 0.002}), tight, starts
    )
    assert paid["20000102"]["pnl_mean_usd"] == pytest.approx(row["pnl_mean_usd_with_rebate_0.002"])
    assert row["closing_cost_usd_per_episode"] >= 0.0
    assert row["mean_episode_seconds"] == pytest.approx(40.0)


def test_saved_agents_are_scored_without_training_and_diagnostics_are_stored(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("paper_replication.rl.tickfill.exp4")
    from marketmaker.model.bridge import run_experiment
    from marketmaker.model.diagnostics import main as show
    from marketmaker.model.run import synthetic_tapes

    tapes = synthetic_tapes(sessions=2, seconds=400)
    config = L3EnvConfig(max_spread=0.04, episode_len=20)
    first = run_experiment(
        tapes, config, tmp_path / "a", cppo_updates=1, ddqn_steps=1100, test_sessions=1
    )
    again = run_experiment(
        tapes, config, tmp_path / "b", test_sessions=1, agents_dir=tmp_path / "a"
    )
    assert first["agents"] == "trained in this run" and again["agents"].startswith("loaded")
    for mode in ("queue", "touch", "cross"):
        for name in ("C-PPO", "D-DQN", "Fixed(50%)"):
            assert again["results"][mode][name] == first["results"][mode][name], (mode, name)
            by_date = again["diagnostics"]["test"][mode][name]
            assert list(by_date) == ["20000102"]
            assert by_date["20000102"]["pnl_mean_usd"] == pytest.approx(
                first["results"][mode][name]["pnl_mean_usd"]
            )
    for name in ("Lean(15%,+1t)", "Lean(15%,+2t)", "Lean(15%,-2t)", "Lean(50%,+2t)"):
        assert name in again["results"]["queue"]
        assert again["diagnostics"]["test"]["queue"][name]["20000102"]["episodes"] > 0
    wide = again["diagnostics"]["test"]["queue"]["Fixed(100%)"]["20000102"]
    tight = again["diagnostics"]["test"]["queue"]["Fixed(15%)"]["20000102"]
    assert wide["mean_bid_distance_ticks"] > tight["mean_bid_distance_ticks"]
    assert show([str(tmp_path / "b" / "metrics.json"), "--policy", "C-PPO", "AS"]) == 0
    printed = capsys.readouterr().out
    assert "C-PPO 20000102 n=" in printed and "AS 20000102" in printed and "D-DQN" not in printed


def test_queue_diagnostics_say_what_filled_each_share() -> None:
    from marketmaker.model.dataset import assign_split
    from marketmaker.model.diagnostics import diagnose_policy

    data = with_features([session_tape(5, seconds=400)])
    config = L3EnvConfig(fill_mode="queue", episode_len=40, max_spread=0.02)
    assign_split(data, config.episode_len, 1, train_frac=0.5)
    starts = data.train_episode_starts + data.test_episode_starts

    def tight(_obs, _env):  # type: ignore[no-untyped-def]
        return 0.0, 0.0, False

    row = diagnose_policy(data, config, tight, starts)["20000101"]
    assert row["passive_shares_per_episode"] > 0
    parts = [row[f"share_of_fills_{name}"] for name in ("through", "behind", "crossing", "hidden")]
    assert sum(parts) == pytest.approx(1.0) and row["share_of_fills_hidden"] == 0.0
    assert 0.0 <= row["share_of_quote_steps_kept_in_queue"] <= 1.0
    assert row["mean_shares_ahead_when_joining"] >= 0.0
    off = diagnose_policy(
        data, L3EnvConfig(**{**config.__dict__, "crossing_adds": False}), tight, starts
    )["20000101"]
    assert off["share_of_fills_crossing"] == 0.0
    touch = diagnose_policy(
        data, L3EnvConfig(**{**config.__dict__, "fill_mode": "touch"}), tight, starts
    )["20000101"]
    assert "share_of_fills_through" not in touch


def test_lean_moves_the_far_side_and_the_policies_follow_the_imbalance() -> None:
    from marketmaker.model.bridge import lean_policies

    data = with_features([session_tape()])
    start = episode_starts(data, 30, 50)[0]
    config = L3EnvConfig()
    env = L3MarketMakingEnv(data, config)
    env.reset(start)
    flat = env.quote_prices(0.0, 0.15)
    env.lean_usd = 2 * TICK * 1e-4
    up = env.quote_prices(0.0, 0.15)
    env.lean_usd = -2 * TICK * 1e-4
    down = env.quote_prices(0.0, 0.15)
    # Leaning up lifts the ask and never lifts the bid past the touch; and the reverse.
    assert up[1] > flat[1] and up[0] <= data.bid_i[start]
    assert down[0] < flat[0] and down[1] >= data.ask_i[start]
    env.reset(start)
    assert env.lean_usd == 0.0 and env.quote_prices(0.0, 0.15) == flat

    data.lob[start, 3], data.lob[start, 1] = 900.0, 100.0  # bid-heavy: expect a lift
    data.lob[start + 1, 3], data.lob[start + 1, 1] = 0.0, 0.0  # empty: no lean, no error
    policies = lean_policies(data, config)
    env.reset(start)
    assert policies["Lean(15%,+2t)"](env.obs(), env) == (0.0, 0.15, False)
    assert env.lean_usd == pytest.approx(2 * TICK * 1e-4 * 0.8)
    policies["Lean(15%,-2t)"](env.obs(), env)
    assert env.lean_usd == pytest.approx(-2 * TICK * 1e-4 * 0.8)
    env.t = start + 1
    policies["Lean(15%,+1t)"](env.obs(), env)
    assert env.lean_usd == 0.0


def test_baselines_only_scores_the_rule_policies_without_training(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("paper_replication.rl.tickfill.exp4")
    from marketmaker.model.bridge import run_experiment
    from marketmaker.model.run import synthetic_tapes

    tapes = synthetic_tapes(sessions=2, seconds=400)
    config = L3EnvConfig(max_spread=0.04, episode_len=20)
    summary = run_experiment(tapes, config, tmp_path / "base", test_sessions=1, baselines_only=True)
    assert summary["agents"] == "none (baselines only)"
    for mode in ("queue", "touch", "cross"):
        names = set(summary["results"][mode])
        assert "C-PPO" not in names and "D-DQN" not in names
        assert {"Random", "Fixed(15%)", "AS", "Lean(15%,+2t)"} <= names
        assert set(summary["diagnostics"]["test"][mode]) == names
    assert (tmp_path / "base" / "metrics.json").exists()
    assert not (tmp_path / "base" / "cppo.pt").exists()


def test_paired_difference_uses_the_same_episodes(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    from marketmaker.model.diagnostics import main as show
    from marketmaker.model.diagnostics import paired_lines

    def row(values: list[float]) -> dict[str, object]:
        return {"pnl_by_episode_usd": values}

    report: dict[str, object] = {
        "diagnostics": {
            "test": {
                "queue": {
                    # Episode noise of +-100 is shared; B is exactly 1, 2, 3 better than A.
                    "A": {"d1": row([100.0, -100.0, 50.0])},
                    "B": {"d1": row([101.0, -98.0, 53.0])},
                    "C": {"d1": row([1.0, 2.0])},
                }
            }
        }
    }
    lines = paired_lines(report, "test", "queue", "A")
    assert lines[0] == "B - A d1: +2.00+-0.58 n=3 t=+3.5"
    assert lines[1] == "C - A d1: no per-episode PnL to pair"
    with pytest.raises(ValueError):
        paired_lines(report, "test", "queue", "missing")
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(report))
    assert show([str(path), "--versus", "A", "--policy", "B"]) == 0
    assert capsys.readouterr().out.strip() == "B - A d1: +2.00+-0.58 n=3 t=+3.5"


def test_as_variance_uses_only_the_past_and_the_training_sessions() -> None:
    from marketmaker.model.bridge import AS_MIN_CHANGES, trailing_variance

    tapes = [session_tape(seed=3, day="20000101"), session_tape(seed=4, day="20000102")]
    data = with_features(tapes)
    assign_split(data, 30, 50, test_sessions=1)
    tick_usd = TICK * 1e-4
    variance, reference = trailing_variance(data, tick_usd)
    (lo0, hi0), (lo1, hi1) = data.segments()
    ok = data.valid[lo0 + 1 : hi0] & data.valid[lo0 : hi0 - 1]
    changes = (np.diff(data.mid[lo0:hi0]) / tick_usd)[ok]
    assert reference == pytest.approx(float(np.mean(changes**2)))  # first session only
    # Too little history at the start of each session: the training level stands in.
    assert variance[lo0] == reference and variance[lo1] == reference

    # Moving the market after row t changes nothing known at row t or before.
    t = lo1 + 2 * AS_MIN_CHANGES + 20
    later = with_features(tapes)
    assign_split(later, 30, 50, test_sessions=1)
    later.mid[t + 1 :] += 0.37
    variance_later, reference_later = trailing_variance(later, tick_usd)
    assert reference_later == reference
    assert np.array_equal(variance_later[: t + 1], variance[: t + 1])
    assert variance_later[t + 1] != variance[t + 1]


def test_as_policies_follow_the_formula_inside_the_action_range() -> None:
    import math

    from marketmaker.model.bridge import (
        AS_KAPPAS,
        AS_SKEWS,
        as_name,
        as_policies,
        trailing_variance,
    )

    data = with_features([session_tape(seed=3, seconds=400)])
    config = L3EnvConfig(episode_len=30, max_bias=0.05, max_spread=0.10)
    assign_split(data, config.episode_len, 50, train_frac=0.8)
    policies = as_policies(data, config)
    assert set(policies) == {as_name(g, k) for g in AS_SKEWS for k in AS_KAPPAS}
    tick_usd = TICK * 1e-4
    variance, reference = trailing_variance(data, tick_usd)
    assert reference > 0
    env = L3MarketMakingEnv(data, config)
    start = data.train_episode_starts[-1]
    env.reset(start)
    env.t = start + 10
    skew, kappa = 2.0, 1.5
    policy = policies[as_name(skew, kappa)]
    gamma = skew / (reference * config.episode_len)
    risk = skew * variance[env.t] / reference * (1 - 10 / config.episode_len)
    width = risk + (2 / gamma) * math.log1p(gamma / kappa)

    env.shares = 0
    a1, a2, close = policy(env.obs(), env)
    assert a1 == 0.0 and not close
    assert a2 == pytest.approx(min(1.0, width * tick_usd / config.max_spread))
    env.shares = 3 * config.trade_unit
    long_a1, long_a2, _ = policy(env.obs(), env)
    assert long_a1 == pytest.approx(min(1.0, 3 * risk * tick_usd / config.max_bias))
    assert long_a2 == a2  # width does not depend on inventory
    env.shares = -3 * config.trade_unit
    assert policy(env.obs(), env)[0] == long_a1  # the environment applies the sign

    # A wider-kappa policy quotes tighter; every action stays in [0, 1].
    assert policies[as_name(skew, 4.0)](env.obs(), env)[1] <= a2
    env.shares = 10 * config.trade_unit
    for candidate in policies.values():
        b, w, _ = candidate(env.obs(), env)
        assert 0.0 <= b <= 1.0 and 0.0 <= w <= 1.0


def test_as_grid_is_scored_and_families_are_chosen_on_validation_only(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("paper_replication.rl.tickfill.exp4")
    from marketmaker.model.bridge import as_name, run_experiment, select_on_validation
    from marketmaker.model.run import synthetic_tapes

    tapes = synthetic_tapes(sessions=3, seconds=400)
    config = L3EnvConfig(max_spread=0.04, episode_len=20)
    summary = run_experiment(
        tapes,
        config,
        tmp_path / "grid",
        val_dates=("20000102",),
        test_dates=("20000103",),
        baselines_only=True,
        as_grid=True,
    )
    names = set(summary["results"]["queue"])
    assert {"AS", as_name(0.5, 0.5), as_name(8.0, 4.0)} <= names
    chosen = summary["selected_on_validation"]
    assert set(chosen) == {"AS grid", "Fixed", "Lean"}
    assert chosen == select_on_validation(summary["results_val"]["queue"])
    assert chosen["AS grid"].startswith("AS(") and chosen["Fixed"].startswith("Fixed(")

    plain = run_experiment(tapes, config, tmp_path / "plain", test_sessions=1, baselines_only=True)
    assert not any(name.startswith("AS(") for name in plain["results"]["queue"])
    assert plain["selected_on_validation"] == {}
    table = {"Fixed(15%)": {"pnl_mean_usd": -1.0}, "Fixed(50%)": {"pnl_mean_usd": 2.0}}
    assert select_on_validation(table) == {"Fixed": "Fixed(50%)"}


def test_tuned_trainers_reproduce_the_reference_weights_at_default_settings() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("paper_replication.rl.tickfill.exp4")
    from marketmaker.model import tuning
    from marketmaker.model.bridge import exp4_bound
    from marketmaker.model.run import synthetic_tapes

    tapes = synthetic_tapes(sessions=2, seconds=400)
    config = L3EnvConfig(max_spread=0.04, episode_len=20)
    data = with_features(tapes)
    assign_split(data, config.episode_len, 50, test_sessions=1)
    scored: list[int] = []

    def validate(policy) -> float:  # type: ignore[no-untyped-def]
        scored.append(len(scored))
        return float(-abs(len(scored) - 2))  # best at the second checkpoint

    with exp4_bound(data, config) as exp4:
        ref_cppo = exp4.train_cppo(data, seed=3, updates=2)
        ref_ddqn = exp4.train_ddqn(data, seed=3, total_steps=1300)
        cppo, curve = tuning.train_cppo(exp4, data, seed=3, updates=2)
        ddqn, _ = tuning.train_ddqn(exp4, data, seed=3, total_steps=1300)
        # Asking for checkpoints must not change what is trained: the weights kept are
        # the ones of the best-scoring checkpoint, here the second of four.
        picked = tuning.TrainSettings(checkpoints=4)
        early, early_curve = tuning.train_ddqn(
            exp4, data, seed=3, total_steps=1300, settings=picked, validate=validate
        )
        half, _ = tuning.train_ddqn(exp4, data, seed=3, total_steps=650)
        other, _ = tuning.train_ddqn(
            exp4, data, seed=3, total_steps=1300, settings=tuning.TrainSettings(gamma=0.9)
        )
        kept = tuning.TrainSettings(hold=5, ddqn_eps_final=0.01)
        kept_ddqn, _ = tuning.train_ddqn(exp4, data, seed=3, total_steps=1300, settings=kept)
        kept_cppo, _ = tuning.train_cppo(exp4, data, seed=3, updates=2, settings=kept)
    assert curve == []
    for mine, reference in ((cppo, ref_cppo), (ddqn, ref_ddqn), (early, half)):
        for name, weight in reference.state_dict().items():
            assert torch.equal(mine.state_dict()[name], weight), name
    assert [p["step"] for p in early_curve] == [325.0, 650.0, 975.0, 1300.0]
    assert [p["selected"] for p in early_curve] == [0.0, 1.0, 0.0, 0.0]
    for changed, reference in ((other, ref_ddqn), (kept_ddqn, ref_ddqn), (kept_cppo, ref_cppo)):
        weights = changed.state_dict()
        assert all(torch.isfinite(w).all() for w in weights.values())
        assert any(not torch.equal(weights[n], w) for n, w in reference.state_dict().items())


def test_training_settings_are_parsed_and_checked() -> None:
    from marketmaker.model.tuning import TrainSettings, checkpoint_marks, parse_settings

    assert parse_settings([]) == TrainSettings()
    parsed = parse_settings(["gamma=0.999", "ddqn_replay=5e5", "checkpoints=10"])
    assert parsed.gamma == 0.999 and parsed.ddqn_replay == 500_000 and parsed.checkpoints == 10
    assert isinstance(parsed.ddqn_replay, int)
    with pytest.raises(ValueError):
        parse_settings(["learning_rate=1"])
    with pytest.raises(ValueError):
        parse_settings(["gamma=1.5"])
    with pytest.raises(ValueError):
        parse_settings(["hold=0"])
    assert parse_settings(["hold=20", "ddqn_eps_final=0.01"]).hold == 20
    assert checkpoint_marks(100, 10) == [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert checkpoint_marks(3, 10) == [1, 2, 3]
    assert checkpoint_marks(0, 10) == [] and checkpoint_marks(100, 0) == []


def test_selection_runs_keep_the_best_validation_weights_and_never_score_test(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("paper_replication.rl.tickfill.exp4")
    from marketmaker.model.bridge import run_experiment
    from marketmaker.model.run import synthetic_tapes
    from marketmaker.model.tuning import TrainSettings

    tapes = synthetic_tapes(sessions=3, seconds=400)
    config = L3EnvConfig(max_spread=0.04, episode_len=20)
    summary = run_experiment(
        tapes,
        config,
        tmp_path / "tune",
        cppo_updates=2,
        ddqn_steps=1200,
        val_dates=("20000102",),
        test_dates=("20000103",),
        settings=TrainSettings(checkpoints=2, cppo_clip=0.5),
        agents_only=True,
        validation_only=True,
    )
    assert summary["results"] == {} and "test" not in summary["diagnostics"]
    assert summary["scored"] == "validation dates only"
    assert summary["train_settings"]["cppo_clip"] == 0.5
    for agent, steps in (("C-PPO", [1.0, 2.0]), ("D-DQN", [600.0, 1200.0])):
        curve = summary["learning_curves"][agent]
        assert [p["step"] for p in curve] == steps
        assert sum(p["selected"] for p in curve) == 1.0
        best = max(p["validation_pnl_usd"] for p in curve)
        # The kept weights are the best checkpoint: scoring them again gives its score.
        assert summary["results_val"]["queue"][agent]["pnl_mean_usd"] == pytest.approx(best)
        assert set(summary["results_val"]["queue"]) == {"C-PPO", "D-DQN"}
    final = run_experiment(
        tapes,
        config,
        tmp_path / "final",
        val_dates=("20000102",),
        test_dates=("20000103",),
        agents_dir=tmp_path / "tune",
        agents_only=True,
    )
    assert set(final["results"]["queue"]) == {"C-PPO", "D-DQN"}
    assert final["results_val"]["queue"] == summary["results_val"]["queue"]
    with pytest.raises(ValueError):
        run_experiment(
            tapes, config, tmp_path / "bad", test_sessions=1, validation_only=True,
            baselines_only=True,
        )  # fmt: skip

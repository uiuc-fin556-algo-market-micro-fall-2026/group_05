"""Turn fill tapes into the arrays the model and the environment consume.

Units: tape prices are integer 1e-4 USD; model-facing prices are float USD. Sizes are
shares. Rows from several sessions are concatenated, and every consumer must respect
``row_tape`` boundaries: lookback windows and episodes never span two sessions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from marketmaker.execution.queue import interval_trade_extremes
from marketmaker.execution.tape import DayTape

PRICE_SCALE = 1e-4


@dataclass
class L3ModelData:
    """Concatenated decision rows. Attribute names match the model's ``Exp4Data``."""

    tapes: list[DayTape]
    depth: int
    row_tape: np.ndarray  # (n,) index into ``tapes``
    row_local: np.ndarray  # (n,) decision row inside that tape
    time_ns: np.ndarray  # (n,) exchange ns since midnight
    valid: np.ndarray  # (n,) two-sided, uncrossed, full depth, upstream book valid
    mid: np.ndarray  # USD
    best_bid: np.ndarray  # USD
    best_ask: np.ndarray  # USD
    bid_i: np.ndarray  # best bid, integer 1e-4 USD
    ask_i: np.ndarray
    lob: np.ndarray  # (n, 4*depth): ask_price, ask_size, bid_price, bid_size per level
    low_on_bids: np.ndarray  # USD, NaN if no execution hit a resting bid in the interval
    high_on_asks: np.ndarray
    features: np.ndarray | None = None  # (n, d) frozen-backbone features
    train_episode_starts: list[int] = field(default_factory=list)
    val_episode_starts: list[int] = field(default_factory=list)
    test_episode_starts: list[int] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.mid)

    def segments(self) -> list[tuple[int, int]]:
        """Half-open global row range of each tape."""
        bounds = np.flatnonzero(np.diff(self.row_tape)) + 1
        edges = [0, *bounds.tolist(), len(self)]
        return list(zip(edges[:-1], edges[1:], strict=True))


def build_model_data(tapes: list[DayTape]) -> L3ModelData:
    if not tapes:
        raise ValueError("at least one tape is required")
    depth = tapes[0].depth
    if any(tape.depth != depth for tape in tapes):
        raise ValueError("all tapes must share one depth")
    row_tape, row_local, time_ns, valid = [], [], [], []
    lob_parts, low_parts, high_parts = [], [], []
    for index, tape in enumerate(tapes):
        n = tape.n_rows
        bid_p = np.asarray(tape.bid_price, dtype=np.int64).reshape(n, depth)
        bid_s = np.asarray(tape.bid_size, dtype=np.int64).reshape(n, depth)
        ask_p = np.asarray(tape.ask_price, dtype=np.int64).reshape(n, depth)
        ask_s = np.asarray(tape.ask_size, dtype=np.int64).reshape(n, depth)
        lob = np.empty((n, 4 * depth), dtype=np.float64)
        lob[:, 0::4] = ask_p * PRICE_SCALE
        lob[:, 1::4] = ask_s
        lob[:, 2::4] = bid_p * PRICE_SCALE
        lob[:, 3::4] = bid_s
        full = (bid_p > 0).all(axis=1) & (ask_p > 0).all(axis=1)
        row_tape.append(np.full(n, index, dtype=np.int64))
        row_local.append(np.arange(n, dtype=np.int64))
        time_ns.append(np.asarray(tape.grid_time_ns, dtype=np.int64))
        valid.append(np.asarray(tape.grid_valid, dtype=bool) & full)
        lob_parts.append(lob)
        low, high = interval_trade_extremes(tape)
        low_parts.append(
            np.array([np.nan if v is None else v * PRICE_SCALE for v in low], dtype=np.float64)
        )
        high_parts.append(
            np.array([np.nan if v is None else v * PRICE_SCALE for v in high], dtype=np.float64)
        )
    lob_all = np.concatenate(lob_parts)
    best_ask = lob_all[:, 0]
    best_bid = lob_all[:, 2]
    return L3ModelData(
        tapes=tapes,
        depth=depth,
        row_tape=np.concatenate(row_tape),
        row_local=np.concatenate(row_local),
        time_ns=np.concatenate(time_ns),
        valid=np.concatenate(valid),
        mid=(best_bid + best_ask) / 2.0,
        best_bid=best_bid.copy(),
        best_ask=best_ask.copy(),
        bid_i=np.rint(best_bid / PRICE_SCALE).astype(np.int64),
        ask_i=np.rint(best_ask / PRICE_SCALE).astype(np.int64),
        lob=lob_all,
        low_on_bids=np.concatenate(low_parts),
        high_on_asks=np.concatenate(high_parts),
    )


def episode_starts(data: L3ModelData, episode_len: int, window: int) -> list[int]:
    """Non-overlapping episode starts with a full valid lookback and a valid episode.

    An episode starting at row ``s`` observes rows ``s - window + 1 .. s`` and steps
    through ``s .. s + episode_len``; all of them must be valid rows of one session.
    """
    starts: list[int] = []
    for lo, hi in data.segments():
        start = lo + window - 1
        while start + episode_len < hi:
            if data.valid[start - window + 1 : start + episode_len + 1].all():
                starts.append(start)
                start += episode_len
            else:
                start += 1
    return starts


def split_dates(
    dates: Sequence[str],
    *,
    val_dates: Sequence[str] = (),
    test_dates: Sequence[str] = (),
    test_sessions: int = 0,
) -> tuple[set[str], set[str], set[str]]:
    """Train, validation and test trading dates. A date is never split.

    Named ``val_dates`` / ``test_dates`` take whole dates; every other date trains.
    ``test_sessions`` instead holds out the last N distinct dates. Either way the split
    is chronological: every training date precedes every validation date, which
    precedes every test date, and all symbols of one date land on the same side.
    """
    known = sorted(set(dates))
    val, test = set(val_dates), set(test_dates)
    if val or test:
        if test_sessions:
            raise ValueError("give dates or test_sessions, not both")
        missing = sorted((val | test) - set(known))
        if missing:
            raise ValueError(f"no tape for split dates {missing}")
        if val & test:
            raise ValueError("a date cannot be both validation and test")
    elif test_sessions:
        if test_sessions >= len(known):
            raise ValueError("test_sessions must leave at least one training date")
        test = set(known[-test_sessions:])
    train = set(known) - val - test
    if not train:
        raise ValueError("the split leaves no training date")
    ordered = [sorted(part) for part in (train, val, test) if part]
    for earlier, later in zip(ordered[:-1], ordered[1:], strict=True):
        if earlier[-1] >= later[0]:
            raise ValueError("split dates must run train, then validation, then test")
    return train, val, test


def assign_split(
    data: L3ModelData,
    episode_len: int,
    window: int,
    *,
    train_frac: float = 0.8,
    test_sessions: int = 0,
    val_dates: Sequence[str] = (),
    test_dates: Sequence[str] = (),
) -> None:
    """Chronological split of the episode starts, by whole trading date when possible.

    With ``val_dates`` / ``test_dates`` or ``test_sessions`` the split follows
    :func:`split_dates`. Otherwise the first ``train_frac`` of the episodes train and
    the rest test, with the first test episode's lookback window kept clear of
    training steps; that fallback is refused when the tapes hold several symbols,
    because a cut inside a date would put one symbol's future in training while another
    symbol's same hours are tested.
    """
    starts = episode_starts(data, episode_len, window)
    sessions = [tape.session for tape in data.tapes]
    val: list[int] = []
    if val_dates or test_dates or test_sessions:
        _, val_set, test_set = split_dates(
            sessions, val_dates=val_dates, test_dates=test_dates, test_sessions=test_sessions
        )
        train, test = [], []
        for start in starts:
            session = sessions[int(data.row_tape[start])]
            if session in test_set:
                test.append(start)
            elif session in val_set:
                val.append(start)
            else:
                train.append(start)
    else:
        if not 0.0 < train_frac < 1.0:
            raise ValueError("train_frac must be between 0 and 1")
        if len({tape.symbol for tape in data.tapes}) > 1:
            raise ValueError("several symbols need a split by date, not by fraction")
        cut = int(len(starts) * train_frac)
        train, test = starts[:cut], starts[cut:]
        if train:
            last_train_row = train[-1] + episode_len
            test = [s for s in test if s - window + 1 > last_train_row]
    data.train_episode_starts = train
    data.val_episode_starts = val
    data.test_episode_starts = test


def legacy_frames(tape: DayTape, symbol: str | None = None):  # type: ignore[no-untyped-def]
    """Snapshot and trade tables in the column layout of the earlier crypto pipeline.

    Returns ``(snapshots, ticks)`` as pandas frames. ``timestamp`` is float seconds
    since midnight (the legacy code expects floats; integer nanoseconds stay in the
    ``time_ns`` column). ``side`` in the tick table is derived, not observed: +1 when
    the execution hit a resting ask, -1 when it hit a resting bid.
    """
    import pandas as pd

    name = symbol or tape.symbol
    data = build_model_data([tape])
    keep = data.valid
    frame: dict[str, np.ndarray] = {
        "timestamp": data.time_ns / 1e9,
        "time_ns": data.time_ns,
        "mid_price": data.mid,
        "best_bid": data.best_bid,
        "best_ask": data.best_ask,
    }
    bid_total = np.zeros(len(data))
    ask_total = np.zeros(len(data))
    for level in range(tape.depth):
        base = 4 * level
        frame[f"{name}.ask_price_{level + 1}"] = data.lob[:, base]
        frame[f"{name}.ask_size_{level + 1}"] = data.lob[:, base + 1]
        frame[f"{name}.bid_price_{level + 1}"] = data.lob[:, base + 2]
        frame[f"{name}.bid_size_{level + 1}"] = data.lob[:, base + 3]
        ask_total += data.lob[:, base + 1]
        bid_total += data.lob[:, base + 3]
    total = bid_total + ask_total
    frame["lob_imbalance"] = np.divide(
        bid_total - ask_total, total, out=np.zeros(len(data)), where=total > 0
    )
    frame["min_trade_price"] = np.fmin(data.low_on_bids, data.high_on_asks)
    frame["max_trade_price"] = np.fmax(data.low_on_bids, data.high_on_asks)
    frame["tick_sell_min"] = data.low_on_bids
    frame["tick_buy_max"] = data.high_on_asks
    snapshots = pd.DataFrame(frame)[keep].reset_index(drop=True)
    live = [i for i, qty in enumerate(tape.exec_qty) if qty]
    ticks = pd.DataFrame(
        {
            "timestamp": [tape.exec_time_ns[i] / 1e9 for i in live],
            "time_ns": [tape.exec_time_ns[i] for i in live],
            "price": [tape.exec_trade_price[i] * PRICE_SCALE for i in live],
            "quantity": [tape.exec_qty[i] for i in live],
            "side": [-tape.exec_side[i] for i in live],
        }
    )
    return snapshots, ticks

"""Queue-position statistics for passive quotes, from fill tapes.

A fixed, policy-free experiment. At each decision row whose book stays valid for the
whole horizon, a bid joins the back of the best bid and an ask joins the back of the
best ask, ``qty`` shares each, and rests unchanged for up to ``horizon`` intervals. The
same placements are scored under the three fill rules of :mod:`marketmaker.model.env`:

- ``queue``: :class:`~marketmaker.execution.queue.QueueFillModel` (price-time priority,
  partial fills in shares);
- ``touch``: a full fill in the first interval in which a displayed execution against
  the quote's side prints at or through the quote price;
- ``cross``: a full fill in the first interval after which the next decision's opposite
  best price has reached the quote price.

Reported per symbol-day, as aggregates only (both sides pooled):

- fill probability within each horizon, per rule (queue: any fill and full fill);
- queue: mean filled shares, median time to first fill, and fill probability by the
  displayed size already queued at the quote price when it was placed (quintiles);
- markouts in cents per share: for quotes first filled in their first interval, the
  side-signed midpoint minus the quote price (``mid - bid`` for a bid, ``ask - mid`` for
  an ask), measured ``k`` intervals after that interval ends, per rule. Positive means
  the fill was worth more than the price paid. ``all_placements`` is the same quantity
  over every placement; with both sides pooled the midpoint drift cancels, so it equals
  the mean half spread at placement, the value a fill would have with no adverse
  selection. Fill times are known only to the interval, so the ``0s`` markout is taken
  up to one interval after the fill;
- queue fill probability against order-entry latency;
- spread: the share of valid rows with a one-tick spread.

Row-level data is never written; the tapes themselves stay outside the repository.

    python -m marketmaker.execution.queue_analysis --tapes TAPE_DIR --output stats.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean, median

from marketmaker.execution.queue import QueueFillModel, interval_trade_extremes
from marketmaker.execution.tape import ASK, BID, NS_PER_SECOND, DayTape

HORIZONS = (1, 3, 6, 30)  # intervals; 10 s, 30 s, 1 min and 5 min on a 10-second grid
MARKOUTS = (0, 6, 30)  # intervals after the fill interval ends
LATENCIES_NS = (0, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000)
LATENCY_HORIZONS = (1, 6)
RULES = ("queue", "touch", "cross")
TICK = 100  # 1e-4 USD: one cent


def _valid_windows(tape: DayTape, length: int) -> list[bool]:
    """``ok[t]``: rows ``t`` through ``t + length`` all exist and are valid."""
    prefix = [0]
    for flag in tape.grid_valid:
        prefix.append(prefix[-1] + (1 if flag else 0))
    n = tape.n_rows
    return [t + length < n and prefix[t + length + 1] - prefix[t] == length + 1 for t in range(n)]


def _best(tape: DayTape) -> tuple[list[int], list[int]]:
    """Best bid and best ask per row (0 when that side is empty)."""
    k = tape.depth
    rows = range(tape.n_rows)
    return [tape.bid_price[r * k] for r in rows], [tape.ask_price[r * k] for r in rows]


def _label(intervals: int, step_s: float | None) -> str:
    return f"{intervals * step_s:g}s" if step_s else f"{intervals}rows"


def _first_hit(hits: Sequence[bool]) -> int | None:
    for index, hit in enumerate(hits):
        if hit:
            return index
    return None


def _quintiles(values: list[int]) -> list[int]:
    ordered = sorted(values)
    return [ordered[(len(ordered) * q) // 5] for q in (1, 2, 3, 4)]


def _bucket(value: int, edges: list[int]) -> int:
    for index, edge in enumerate(edges):
        if value < edge:
            return index
    return len(edges)


def _rate(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def analyze_tape(
    tape: DayTape,
    *,
    qty: int = 100,
    horizon: int = max(HORIZONS),
    every: int = 1,
    latencies_ns: Sequence[int] = LATENCIES_NS,
) -> dict[str, object]:
    """Aggregate queue statistics for one tape (see the module docstring)."""
    if qty <= 0 or horizon < 1 or every < 1:
        raise ValueError("qty, horizon and every must be positive")
    interval_ns = tape.grid.get("interval_ns")
    step_s = interval_ns / NS_PER_SECOND if interval_ns else None
    horizons = [h for h in HORIZONS if h <= horizon]
    best_bid, best_ask = _best(tape)
    mid_x2 = [b + a if b and a else 0 for b, a in zip(best_bid, best_ask, strict=True)]
    low_on_bids, high_on_asks = interval_trade_extremes(tape)
    ok = _valid_windows(tape, horizon)
    rows = [t for t in range(0, tape.n_rows, every) if ok[t]]

    valid_rows = [r for r in range(tape.n_rows) if tape.grid_valid[r]]
    spreads = [(best_ask[r] - best_bid[r]) // TICK for r in valid_rows]

    model = QueueFillModel(tape)
    first: dict[str, list[int | None]] = {rule: [] for rule in RULES}
    full_at: list[int | None] = []
    filled_by: dict[int, list[int]] = {h: [] for h in horizons}
    queue_ahead: list[int] = []
    markout_rows: list[tuple[int, int, int]] = []  # (side, price, placed row)

    for t in rows:
        for side, price in ((BID, best_bid[t]), (ASK, best_ask[t])):
            quote = model.place(t, side, price, qty)
            queue_ahead.append(quote.queue_ahead or 0)
            markout_rows.append((side, price, t))
            cumulative: list[int] = []
            total = 0
            for h in range(horizon):
                if quote.remaining:
                    total += model.advance(quote, t + h)
                cumulative.append(total)
            first["queue"].append(_first_hit([c > 0 for c in cumulative]))
            full_at.append(_first_hit([c >= qty for c in cumulative]))
            for h in horizons:
                filled_by[h].append(cumulative[h - 1])
            window = range(t, t + horizon)
            if side == BID:
                touch = [low_on_bids[i] is not None and low_on_bids[i] <= price for i in window]
                cross = [0 < best_ask[i + 1] <= price for i in window]
            else:
                touch = [high_on_asks[i] is not None and high_on_asks[i] >= price for i in window]
                cross = [best_bid[i + 1] >= price for i in window]
            first["touch"].append(_first_hit(touch))
            first["cross"].append(_first_hit(cross))

    def within(hits: list[int | None], h: int) -> float | None:
        return _rate([f is not None and f < h for f in hits])

    fill_probability: dict[str, dict[str, float | None]] = {
        "queue_any": {_label(h, step_s): within(first["queue"], h) for h in horizons},
        "queue_full": {_label(h, step_s): within(full_at, h) for h in horizons},
    }
    for rule in ("touch", "cross"):
        fill_probability[rule] = {_label(h, step_s): within(first[rule], h) for h in horizons}

    first_fills = [f for f in first["queue"] if f is not None]
    by_queue: dict[str, object] = {}
    if queue_ahead:
        edges = _quintiles(queue_ahead)
        h = min(6, horizon)
        hits: list[list[bool]] = [[] for _ in range(5)]
        for size, f in zip(queue_ahead, first["queue"], strict=True):
            hits[_bucket(size, edges)].append(f is not None and f < h)
        by_queue = {
            "quintile_edges_shares": edges,
            "median_shares": median(queue_ahead),
            f"fill_within_{_label(h, step_s)}": [_rate(b) for b in hits],
            "placements": [len(b) for b in hits],
        }

    markouts: dict[str, dict[str, float | None]] = {}
    counts: dict[str, int] = {}
    for name in ("all_placements", *RULES):
        chosen = [
            (side, price, t)
            for (side, price, t), f in zip(
                markout_rows,
                first["queue"] if name == "all_placements" else first[name],
                strict=True,
            )
            if name == "all_placements" or f == 0
        ]
        counts[name] = len(chosen)
        markouts[name] = {}
        for k in MARKOUTS:
            values = [
                side * (mid_x2[t + 1 + k] - 2 * price) / 2 / TICK
                for side, price, t in chosen
                if t + 1 + k < tape.n_rows and tape.grid_valid[t + 1 + k]
            ]
            markouts[name][_label(k, step_s)] = fmean(values) if values else None

    latency: dict[str, dict[str, float | None]] = {}
    lat_h = [h for h in LATENCY_HORIZONS if h <= horizon]
    for latency_ns in latencies_ns:
        lat_model = QueueFillModel(tape, latency_ns=latency_ns)
        hits_by_h: dict[int, list[bool]] = {h: [] for h in lat_h}
        for t in rows:
            for side, price in ((BID, best_bid[t]), (ASK, best_ask[t])):
                quote = lat_model.place(t, side, price, qty)
                total = 0
                for h in range(max(lat_h)):
                    total += lat_model.advance(quote, t + h)
                    if h + 1 in hits_by_h:
                        hits_by_h[h + 1].append(total > 0)
        latency[f"{latency_ns / 1e6:g}ms"] = {
            _label(h, step_s): _rate(flags) for h, flags in hits_by_h.items()
        }

    return {
        "symbol": tape.symbol,
        "session": tape.session,
        "grid_seconds": step_s,
        "qty": qty,
        "horizon_intervals": horizon,
        "every": every,
        "placements": len(markout_rows),
        "spread": {
            "valid_rows": len(valid_rows),
            "one_tick_share": _rate([s == 1 for s in spreads]),
            "mean_ticks": fmean(spreads) if spreads else None,
        },
        "fill_probability": fill_probability,
        "queue_mean_filled_shares": {
            _label(h, step_s): fmean(filled_by[h]) if filled_by[h] else None for h in horizons
        },
        "queue_first_fill_median_intervals": median(first_fills) if first_fills else None,
        "queue_ahead": by_queue,
        "markout_cents_per_share": markouts,
        "markout_placements": counts,
        "queue_latency_fill_probability": latency,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tapes", type=Path, required=True, help="directory of *.json.gz tapes")
    parser.add_argument("--output", type=Path, required=True, help="aggregate JSON file")
    parser.add_argument("--qty", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=max(HORIZONS))
    parser.add_argument("--every", type=int, default=1, help="place at every N-th decision row")
    parser.add_argument("--symbols", nargs="*", help="only these symbols")
    args = parser.parse_args(argv)
    paths = sorted(args.tapes.glob("*.json.gz"))
    results = []
    for path in paths:
        tape = DayTape.load(path)
        if args.symbols and tape.symbol not in args.symbols:
            continue
        result = analyze_tape(tape, qty=args.qty, horizon=args.horizon, every=args.every)
        results.append(result)
        fp = result["fill_probability"]
        print(
            f"{tape.symbol} {tape.session}: placements={result['placements']} "
            + " ".join(f"{rule}={next(iter(fp[rule].values())):.3f}" for rule in fp),
            file=sys.stderr,
        )
        del tape
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

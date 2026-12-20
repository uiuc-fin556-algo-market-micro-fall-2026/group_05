"""Why a quoting policy made or lost money: fills, markouts and where the PnL went.

:func:`diagnose_policy` replays one policy over the given episodes and returns, per
session date, aggregates only:

- episodes, their mean length in seconds, mean and deviation of PnL in USD;
- how often each side was filled and how many shares traded passively;
- the mean of the two actions and the mean quoted distance from the mid in ticks, so a
  policy that only ever quotes as wide as it can is visible;
- per passively traded share, in ticks: the edge against the mid at the decision row,
  and the markout against the mid ``h`` rows later (positive is in our favour);
- under the queue rule: what filled us (executions through our price, executions
  behind us at our price, orders that later rested at or through our price), how
  often a quote kept its place, and the displayed shares ahead when joining a level;
- the cost of the closing market orders, and PnL under a few maker rebates (a rebate
  does not change what a fixed policy does, so this is exact arithmetic).

Print a stored report with

    python -m marketmaker.model.diagnostics METRICS.json --split test --mode queue
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from marketmaker.model.dataset import PRICE_SCALE, L3ModelData
from marketmaker.model.env import L3EnvConfig, L3MarketMakingEnv

Policy = Callable[[np.ndarray, L3MarketMakingEnv], tuple[float, float, bool]]
MARKOUT_ROWS = (1, 10, 100)
REBATES = (0.002, 0.003)  # USD per share; check the venue's fee schedule before quoting


def diagnose_policy(
    data: L3ModelData,
    config: L3EnvConfig,
    policy: Policy,
    starts: Sequence[int],
    *,
    markout_rows: tuple[int, ...] = MARKOUT_ROWS,
    rebates: tuple[float, ...] = REBATES,
) -> dict[str, dict[str, float]]:
    """Replay ``policy`` from every start row; aggregates keyed by session date."""
    env = L3MarketMakingEnv(data, replace(config))
    tick = config.tick * PRICE_SCALE
    session_end = {index: hi - 1 for index, (_, hi) in enumerate(data.segments())}
    sums: dict[str, dict[str, float]] = {}
    pnls: dict[str, list[float]] = {}
    for start in starts:
        tape_index = int(data.row_tape[start])
        date = data.tapes[tape_index].session
        acc = sums.setdefault(date, {})
        last_row = session_end[tape_index]
        obs = env.reset(int(start))
        done = False

        def add(key: str, value: float, acc: dict[str, float] = acc) -> None:
            acc[key] = acc.get(key, 0.0) + float(value)

        shares_before_close = 0
        while not done:
            t = env.t
            a1, a2, close = policy(obs, env)
            mid = float(data.mid[t])
            if not close:
                bid_i, ask_i = env.quote_prices(a1, a2)
                add("quoted_steps", 1)
                add("a1_sum", a1)
                add("a2_sum", a2)
                add("bid_distance_ticks_sum", (mid - bid_i * PRICE_SCALE) / tick)
                add("ask_distance_ticks_sum", (ask_i * PRICE_SCALE - mid) / tick)
            else:
                add("close_actions", 1)
                add("closing_shares", abs(env.shares))
                side = data.best_bid[t] if env.shares > 0 else data.best_ask[t]
                add("closing_cost_usd", abs(env.shares) * abs(mid - float(side)))
            held = env.shares
            obs, _reward, done, info = env.step(a1, a2, close_position=close)
            add("steps", 1)
            add("abs_inventory_units_sum", abs(info["inv"]))
            if not close:
                # Average price of the quotes that actually traded: with latency a fill
                # can belong to the previous quote, not the one decided at this step.
                for qty, notional, sign in (
                    (info["bought"], info["bought_usd"], 1.0),
                    (info["sold"], info["sold_usd"], -1.0),
                ):
                    if not qty:
                        continue
                    price = notional / qty
                    add("bid_fill_steps" if sign > 0 else "ask_fill_steps", 1)
                    add("passive_shares", qty)
                    add("edge_at_quote_usd", qty * sign * (mid - price))
                    for rows in markout_rows:
                        later = float(data.mid[min(t + rows, last_row)])
                        add(f"markout_{rows}_usd", qty * sign * (later - price))
                shares_before_close = held + int(info["bought"]) - int(info["sold"])
            else:
                shares_before_close = 0
        if shares_before_close:
            end = env.t
            side = data.best_bid[end] if shares_before_close > 0 else data.best_ask[end]
            add("closing_shares", abs(shares_before_close))
            add(
                "closing_cost_usd",
                abs(shares_before_close) * abs(float(data.mid[end]) - float(side)),
            )
        for key in (
            "requotes",
            "kept_quotes",
            "queue_ahead_sum",
            "queue_ahead_count",
            "fill_through_shares",
            "fill_behind_shares",
            "fill_crossing_shares",
            "fill_hidden_shares",
            "rejected_quotes",
        ):
            add(key, env.stats[key])
        add("episodes", 1)
        add("seconds", (int(data.time_ns[env.t]) - int(data.time_ns[start])) / 1e9)
        pnls.setdefault(date, []).append(env.cash)

    out: dict[str, dict[str, float]] = {}
    for date, acc in sorted(sums.items()):
        episodes = acc["episodes"]
        quoted = max(acc.get("quoted_steps", 0.0), 1.0)
        shares = acc.get("passive_shares", 0.0)
        per_share = max(shares, 1.0)
        pnl = np.asarray(pnls[date])
        row = {
            "episodes": episodes,
            "mean_episode_seconds": acc["seconds"] / episodes,
            "pnl_mean_usd": float(pnl.mean()),
            "pnl_std_usd": float(pnl.std()),
            "pnl_standard_error_usd": float(pnl.std() / np.sqrt(len(pnl))),
            "passive_shares_per_episode": shares / episodes,
            "bid_fill_rate_per_quoted_step": acc.get("bid_fill_steps", 0.0) / quoted,
            "ask_fill_rate_per_quoted_step": acc.get("ask_fill_steps", 0.0) / quoted,
            "mean_a1": acc.get("a1_sum", 0.0) / quoted,
            "mean_a2": acc.get("a2_sum", 0.0) / quoted,
            "mean_bid_distance_ticks": acc.get("bid_distance_ticks_sum", 0.0) / quoted,
            "mean_ask_distance_ticks": acc.get("ask_distance_ticks_sum", 0.0) / quoted,
            "close_actions_per_episode": acc.get("close_actions", 0.0) / episodes,
            "mean_abs_inventory_units": acc["abs_inventory_units_sum"] / acc["steps"],
            "edge_at_quote_ticks_per_share": acc.get("edge_at_quote_usd", 0.0) / per_share / tick,
            "closing_shares_per_episode": acc.get("closing_shares", 0.0) / episodes,
            "closing_cost_usd_per_episode": acc.get("closing_cost_usd", 0.0) / episodes,
        }
        if config.fill_mode == "queue":
            placed = acc["requotes"] + acc["kept_quotes"]
            row["share_of_quote_steps_kept_in_queue"] = acc["kept_quotes"] / max(placed, 1.0)
            row["mean_shares_ahead_when_joining"] = acc["queue_ahead_sum"] / max(
                acc["queue_ahead_count"], 1.0
            )
            for name in ("through", "behind", "crossing", "hidden"):
                row[f"share_of_fills_{name}"] = acc[f"fill_{name}_shares"] / per_share
            row["share_of_requotes_rejected_on_arrival"] = acc["rejected_quotes"] / max(
                acc["requotes"], 1.0
            )
        for rows in markout_rows:
            row[f"markout_{rows}_rows_ticks_per_share"] = (
                acc.get(f"markout_{rows}_usd", 0.0) / per_share / tick
            )
        for rebate in rebates:
            row[f"pnl_mean_usd_with_rebate_{rebate}"] = float(pnl.mean()) + rebate * (
                shares / episodes
            )
        # One number per episode (not market data), in episode order, so two policies
        # replayed over the same episodes can be compared pairwise.
        row["pnl_by_episode_usd"] = [round(float(x), 4) for x in pnl]  # type: ignore[assignment]
        out[date] = row
    return out


def paired_lines(report: dict[str, object], split: str, mode: str, versus: str) -> list[str]:
    """Each policy's PnL minus ``versus`` on the same episodes, with a paired standard error.

    Policies are replayed from identical start rows, so most of the episode-to-episode
    noise (what the market did) is common to both and cancels in the difference.
    """
    table = report["diagnostics"][split][mode]  # type: ignore[index]
    if versus not in table:
        raise ValueError(f"no policy named {versus!r} in this report")
    lines = []
    for name, by_date in table.items():
        if name == versus:
            continue
        for date, row in by_date.items():
            base = table[versus].get(date, {}).get("pnl_by_episode_usd")
            mine = row.get("pnl_by_episode_usd")
            if not base or not mine or len(base) != len(mine):
                lines.append(f"{name} - {versus} {date}: no per-episode PnL to pair")
                continue
            diff = np.asarray(mine) - np.asarray(base)
            error = float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else 0.0
            ratio = f" t={diff.mean() / error:+.1f}" if error > 0 else ""
            lines.append(
                f"{name} - {versus} {date}: {diff.mean():+.2f}+-{error:.2f} n={len(diff)}{ratio}"
            )
    return lines


def brief_lines(report: dict[str, object], split: str, mode: str) -> list[str]:
    """Short lines for a narrow terminal: one block per policy and date."""
    lines = []
    table = report["diagnostics"][split][mode]  # type: ignore[index]
    for name, by_date in table.items():
        for date, row in by_date.items():
            lines.append(
                f"{name} {date} n={row['episodes']:.0f} sec={row['mean_episode_seconds']:.0f} "
                f"pnl={row['pnl_mean_usd']:+.2f}+-{row['pnl_standard_error_usd']:.2f}"
            )
            lines.append(
                f"  sh={row['passive_shares_per_episode']:.0f} "
                f"fill={row['bid_fill_rate_per_quoted_step']:.3f}/"
                f"{row['ask_fill_rate_per_quoted_step']:.3f} "
                f"a={row['mean_a1']:.2f},{row['mean_a2']:.2f} "
                f"dist={row['mean_bid_distance_ticks']:.1f}/{row['mean_ask_distance_ticks']:.1f}"
            )
            marks = " ".join(
                f"m{key.split('_')[1]}={value:+.2f}"
                for key, value in row.items()
                if key.startswith("markout_")
            )
            rebates = " ".join(
                f"r{key.rsplit('_', 1)[1]}={value:+.2f}"
                for key, value in row.items()
                if key.startswith("pnl_mean_usd_with_rebate_")
            )
            lines.append(
                f"  edge={row['edge_at_quote_ticks_per_share']:+.2f} {marks} "
                f"close={row['closing_cost_usd_per_episode']:.2f} {rebates}"
            )
            if "share_of_fills_through" in row:
                lines.append(
                    f"  src thr={row['share_of_fills_through']:.2f} "
                    f"beh={row['share_of_fills_behind']:.2f} "
                    f"x={row['share_of_fills_crossing']:.2f} "
                    f"kept={row['share_of_quote_steps_kept_in_queue']:.2f} "
                    f"ahead={row['mean_shares_ahead_when_joining']:.0f}"
                )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("metrics", type=Path, help="metrics.json written by marketmaker.model.run")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--mode", default="queue")
    parser.add_argument("--policy", nargs="*", help="only these policy names")
    parser.add_argument(
        "--versus", help="print each policy's paired PnL difference against this policy"
    )
    args = parser.parse_args(argv)
    report = json.loads(args.metrics.read_text(encoding="utf-8"))
    if args.versus:
        lines = paired_lines(report, args.split, args.mode, args.versus)
        if args.policy:
            lines = [line for line in lines if line.split(" - ")[0] in args.policy]
        print("\n".join(lines))
        return 0
    if args.policy:
        table = report["diagnostics"][args.split][args.mode]
        report["diagnostics"][args.split][args.mode] = {
            name: rows for name, rows in table.items() if name in args.policy
        }
    print("\n".join(brief_lines(report, args.split, args.mode)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

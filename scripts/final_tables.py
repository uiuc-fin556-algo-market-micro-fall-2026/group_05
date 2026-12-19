#!/usr/bin/env python3
"""Markdown tables for the final report, from the files of ``summarize_final.py``.

    python scripts/final_tables.py docs/results/final_NVDA.json docs/results/final_INTC.json \\
        > docs/results/final_tables.md

Every number is an aggregate already present in the input. PnL is USD per episode on
the queue fill rule unless a table says otherwise; "+-" is a standard error that treats
episodes of one date as independent (the independent unit that matters is the date, so
agreement across dates carries more weight than any single error bar). 04-07 is a
stress day (tariff sell-off) and is kept in its own column, never pooled.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

AGENTS = ("C-PPO", "D-DQN")
STRESS = "20250407"


def short(date: str) -> str:
    return f"{date[4:6]}-{date[6:]}" + ("*" if date == STRESS else "")


def pm(mean: float, error: float) -> str:
    return f"{mean:+.2f} +- {error:.2f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def seeds_of(runs: dict) -> list[str]:
    return sorted(v for v in runs if v.startswith("_s") and v[2:].isdigit())


def cell(run: dict, split: str, mode: str, policy: str, date: str) -> dict | None:
    return run["policies"].get(split, {}).get(mode, {}).get(policy, {}).get(date)


def dates_of(run: dict, split: str) -> list[str]:
    queue = run["policies"].get(split, {}).get("queue", {})
    return sorted(next(iter(queue.values()))) if queue else []


def section_setup(symbol: str, runs: dict, out: list[str]) -> None:
    ref = runs.get("_base") or next(iter(runs.values()))
    cfg = ref["config"]
    out.append(f"## {symbol}\n")
    split = ref["split_dates"]
    out.append(
        f"Train {', '.join(short(d) for d in split['train'])}; "
        f"validate {', '.join(short(d) for d in split['val'])}; "
        f"test {', '.join(short(d) for d in split['test'])} (* = stress day). "
        f"Episode = {cfg['episode_len']} decisions; quote size {cfg['trade_unit']} shares; "
        f"inventory cap {cfg['omega']} units; width up to {cfg['max_spread'] * 100:.0f} ticks, "
        f"bias up to {cfg['max_bias'] * 100:.0f} ticks; fees and latency zero unless stated.\n"
    )
    rows = []
    for name in ("val", "test"):
        for date in dates_of(ref, name):
            row = cell(ref, name, "queue", "Random", date)
            if row:
                minutes = row["episodes"] * row["mean_episode_seconds"] / 60
                rows.append(
                    [
                        short(date),
                        name,
                        f"{row['episodes']:.0f}",
                        f"{row['mean_episode_seconds']:.0f}",
                        f"{minutes:.0f}",
                    ]
                )
    out.append(table(["date", "split", "episodes", "seconds per episode", "minutes covered"], rows))


def section_predictor(summary: dict, out: list[str]) -> None:
    pre = summary.get("pretrain") or {}
    if not pre:
        return
    out.append("### Predictor (Attn-LOB, next-step direction)\n")
    signal = summary.get("signal_check") or {}
    rows = []
    for date, row in sorted(pre.get("by_date", {}).items()):
        direction = row["direction"]
        line = [
            short(date),
            row["split"],
            f"{row['samples']:,}",
            f"{direction['score_move_correlation']:.3f}",
            f"{direction.get('sign_match_when_both_directional', float('nan')):.3f}",
        ]
        raw = next((v for k, v in signal.items() if k.endswith(date)), None)
        if raw:
            line += raw_signal_cells(raw)
        rows.append(line)
    header = ["date", "split", "rows", "network corr.", "network sign match"]
    if signal:
        header += ["imbalance corr.", "imbalance sign match", "half spread (bp)"]
    out.append(table(header, rows))
    pooled = []
    for name in ("val", "test"):
        net = pre.get(name, {}).get("direction", {}).get("score_move_correlation")
        lin = (
            pre.get("linear_baselines", {})
            .get("imbalance", {})
            .get(name, {})
            .get("direction", {})
            .get("score_move_correlation")
        )
        if net is not None and lin is not None:
            pooled.append(f"{name}: network {net:.3f} vs one-number imbalance model {lin:.3f}")
    if pooled:
        out.append("Pooled correlation with the next move -- " + "; ".join(pooled) + ".\n")
    history = pre.get("history", [])
    if history:
        curve = ", ".join(f"{h['val_score_move_correlation']:.2f}" for h in history)
        out.append(f"Validation correlation on up/down rows by epoch: {curve}.\n")


def raw_signal_cells(raw: dict) -> list[str]:
    """Best-level size imbalance one decision ahead, and the half spread of that session."""
    signal = raw.get("horizons", {}).get("1", {}).get("imbalance_1", {})
    return [
        f"{signal.get('pearson', float('nan')):.3f}",
        f"{signal.get('sign_match_when_mid_moved', float('nan')):.3f}",
        f"{raw.get('half_spread_bp', float('nan')):.2f}",
    ]


def agent_cells(runs: dict, seeds: list[str], split: str, agent: str, date: str) -> tuple[str, str]:
    cells = [cell(runs[s], split, "queue", agent, date) for s in seeds]
    cells = [c for c in cells if c]
    if not cells:
        return "", ""
    pnl = [c["pnl_mean_usd"] for c in cells]
    shares = [c["passive_shares_per_episode"] for c in cells]
    mean = sum(pnl) / len(pnl)
    return (
        f"{mean:+.2f} [{min(pnl):+.2f}, {max(pnl):+.2f}]",
        f"{sum(shares) / len(shares):.0f}",
    )


def rule_names(base: dict) -> list[tuple[str, str]]:
    chosen = base.get("selected_on_validation", {})
    names = [
        (chosen.get("AS grid", ""), "AS, calibrated (chosen on validation)"),
        (chosen.get("Fixed", ""), "Fixed width (chosen on validation)"),
        (chosen.get("Lean", ""), "Imbalance lean (chosen on validation)"),
        ("AS", "AS, reference implementation"),
        ("Fixed(15%)", "Fixed, at the touch"),
        ("Fixed(100%)", "Fixed, widest"),
        ("Lean(15%,-2t)", "Imbalance lean, wrong way"),
        ("Random", "Random"),
    ]
    seen: set[str] = set()
    keep = []
    for name, label in names:
        if name and name not in seen:
            seen.add(name)
            keep.append((name, f"{label}: `{name}`" if "chosen" in label else label))
    return keep


def section_main(runs: dict, out: list[str]) -> None:
    base = runs.get("_base")
    seeds = seeds_of(runs)
    if base is None:
        return
    for split in ("test", "val"):
        dates = dates_of(base, split)
        if not dates:
            continue
        out.append(f"### RL against rule policies, {split} dates (queue fills)\n")
        out.append(
            "PnL per episode (USD). Agents: mean over seeds [lowest seed, highest seed]. "
            "Rules: mean +- standard error. Second line of each cell: shares filled per episode.\n"
        )
        rows = []
        for agent in AGENTS if seeds else ():
            pairs = [agent_cells(runs, seeds, split, agent, d) for d in dates]
            rows.append([f"{agent} ({len(seeds)} seeds)"] + [f"{p}<br>{s} sh" for p, s in pairs])
        for name, label in rule_names(base):
            line = [label]
            for date in dates:
                row = cell(base, split, "queue", name, date)
                line.append(
                    f"{pm(row['pnl_mean_usd'], row['pnl_standard_error_usd'])}"
                    f"<br>{row['passive_shares_per_episode']:.0f} sh"
                    if row
                    else ""
                )
            rows.append(line)
        out.append(table(["policy"] + [short(d) for d in dates], rows))
    if seeds:
        out.append("### Paired differences on the same episodes, test dates (queue fills)\n")
        dates = dates_of(base, "test")
        rows = []
        for seed in seeds:
            versus = runs[seed].get("versus_rules", {}).get("test", {})
            for agent in AGENTS:
                for rule, by_date in versus.get(agent, {}).items():
                    line = [f"{agent} {seed[1:]} minus `{rule}`"]
                    for date in dates:
                        d = by_date.get(date)
                        line.append(pm(d["mean_usd"], d["standard_error_usd"]) if d else "")
                    rows.append(line)
        out.append(table(["difference"] + [short(d) for d in dates], rows))


SETTING_NOTES = {
    "r": "reference settings",
    "g": "discount 0.999",
    "x": "longer exploration and replay (D-DQN), smaller clipped steps (C-PPO)",
    "xg": "both of the above",
    "xs": "as `x`, rewards ten times smaller",
    "h20": "exploratory actions kept 20 decisions",
    "h100": "exploratory actions kept 100 decisions",
    "h100e": "kept 100 decisions, 1% random decisions at the end (D-DQN)",
}


def section_tuning(summary: dict, out: list[str]) -> None:
    tuning = summary.get("tuning") or {}
    if not tuning:
        return
    runs = summary["runs"]
    chosen = (summary.get("tuning_selection") or {}).get("chosen", {})
    out.append("### Model selection on the validation dates\n")
    out.append(
        "Each candidate is one training run scored ten times during training on the "
        "validation dates only (mean PnL per episode, queue fills, greedy policy). `best` is "
        "the highest of those scores and the step it was reached at; `last` is the score of "
        "the final weights, which is what a run without selection would have kept. The "
        "candidate marked **chosen** has the highest `best` for that agent; only its weights "
        "were then scored on the test dates.\n"
    )
    rows = []
    for name in sorted(tuning):
        cand = tuning[name]
        setting = name.rsplit("_s", 1)[0]
        line = [f"`{name}`", SETTING_NOTES.get(setting, setting)]
        for agent in AGENTS:
            curve = cand.get("learning_curves", {}).get(agent, [])
            if not curve:
                line.append("")
                continue
            best = max(curve, key=lambda p: p["validation_pnl_usd"])
            mark = " **chosen**" if chosen.get(agent) == name else ""
            line.append(
                f"best {best['validation_pnl_usd']:+.2f} at {best['step']:,.0f}; "
                f"last {curve[-1]['validation_pnl_usd']:+.2f}{mark}"
            )
        rows.append(line)
    out.append(table(["candidate", "setting"] + list(AGENTS), rows))
    for agent in AGENTS:
        name = chosen.get(agent)
        curve = tuning.get(name, {}).get("learning_curves", {}).get(agent, []) if name else []
        if curve:
            points = ", ".join(f"{p['validation_pnl_usd']:+.2f}" for p in curve)
            out.append(
                f"Learning curve of the chosen {agent} (`{name}`), validation PnL: {points}.\n"
            )
    tuned = runs.get("_tuned")
    if tuned is None:
        return
    seeds = seeds_of(runs)
    for split in ("test", "val"):
        dates = dates_of(tuned, split)
        if not dates:
            continue
        out.append(
            f"### Tuned agents against the reference training, {split} dates (queue fills)\n"
        )
        rows = []
        for agent in AGENTS:
            line = [f"{agent}, tuned"]
            for date in dates:
                row = cell(tuned, split, "queue", agent, date)
                line.append(
                    f"{pm(row['pnl_mean_usd'], row['pnl_standard_error_usd'])}"
                    f"<br>{row['passive_shares_per_episode']:.0f} sh"
                    if row
                    else ""
                )
            rows.append(line)
            if seeds:
                pairs = [agent_cells(runs, seeds, split, agent, d) for d in dates]
                rows.append(
                    [f"{agent}, reference ({len(seeds)} seeds)"]
                    + [f"{p}<br>{s} sh" for p, s in pairs]
                )
        out.append(table(["policy"] + [short(d) for d in dates], rows))
    versus = tuned.get("versus_rules", {}).get("test", {})
    if versus:
        out.append("### Tuned agents minus rule policies, same episodes, test dates\n")
        dates = dates_of(tuned, "test")
        rows = []
        for agent in AGENTS:
            for rule, by_date in versus.get(agent, {}).items():
                line = [f"{agent} tuned minus `{rule}`"]
                for date in dates:
                    d = by_date.get(date)
                    line.append(pm(d["mean_usd"], d["standard_error_usd"]) if d else "")
                rows.append(line)
        out.append(table(["difference"] + [short(d) for d in dates], rows))


def section_agents(runs: dict, out: list[str]) -> None:
    variants = [v for v in runs if v != "_base" and "base" not in v]
    if not variants:
        return
    out.append("### Every trained run (test dates, queue fills)\n")
    out.append(
        "Per date: PnL per episode +- s.e.; shares per episode; mean quote distance from the "
        "mid in ticks. `b0` is the untrained agent, `b50`/`b200` half and double the training "
        "budget, `lat5` the same agents with 5 ms latency, `z001` a ten times smaller "
        "inventory penalty, `tuned` the agents chosen on the validation dates.\n"
    )
    dates = dates_of(runs[variants[0]], "test")
    rows = []
    for variant in sorted(variants):
        run = runs[variant]
        for agent in AGENTS:
            line = [
                f"{agent} `{variant}`",
                f"{run.get('cppo_updates')} / {run.get('ddqn_steps'):,}",
            ]
            for date in dates:
                row = cell(run, "test", "queue", agent, date)
                if not row:
                    line.append("")
                    continue
                distance = (row["mean_bid_distance_ticks"] + row["mean_ask_distance_ticks"]) / 2
                line.append(
                    f"{pm(row['pnl_mean_usd'], row['pnl_standard_error_usd'])}<br>"
                    f"{row['passive_shares_per_episode']:.0f} sh, {distance:.1f} t"
                )
            rows.append(line)
    header = ["agent, run", "C-PPO updates / D-DQN steps"] + [short(d) for d in dates]
    out.append(table(header, rows))


def section_fill_rules(runs: dict, out: list[str]) -> None:
    base = runs.get("_base")
    if base is None:
        return
    seeds = seeds_of(runs)
    subjects = [(base, name, label) for name, label in rule_names(base)[:3]]
    subjects += [(base, "Fixed(15%)", "Fixed, at the touch"), (base, "Random", "Random")]
    if seeds:
        subjects += [(runs[seeds[0]], agent, f"{agent} seed {seeds[0][2:]}") for agent in AGENTS]
    if "_tuned_modes" in runs:
        subjects += [(runs["_tuned_modes"], agent, f"{agent} tuned") for agent in AGENTS]
    dates = dates_of(base, "test")
    out.append("### What the fill rule changes (test dates)\n")
    out.append(
        "Same policy, same episodes, three execution assumptions. `queue` = order-level "
        "price-time priority (needs Level 3); `touch` = filled in full when a trade prints at "
        "the quote; `cross` = filled in full when the opposite best price moves through the "
        "quote. Each cell: PnL per episode, shares per episode. The `minus queue` rows are "
        "paired differences +- s.e.\n"
    )
    rows = []
    for run, name, label in subjects:
        for mode in ("queue", "touch", "cross"):
            line = [label if mode == "queue" else "", mode]
            for date in dates:
                row = cell(run, "test", mode, name, date)
                line.append(
                    f"{row['pnl_mean_usd']:+.2f}, {row['passive_shares_per_episode']:.0f} sh"
                    if row
                    else ""
                )
            rows.append(line)
        for mode in ("touch", "cross"):
            diff = run["optimistic_minus_queue"].get("test", {}).get(mode, {}).get(name, {})
            line = ["", f"{mode} minus queue"]
            for date in dates:
                d = diff.get(date)
                line.append(pm(d["mean_usd"], d["standard_error_usd"]) if d else "")
            rows.append(line)
    out.append(table(["policy", "fill rule"] + [short(d) for d in dates], rows))

    out.append("### Where queue fills come from and what happens after them (test dates)\n")
    out.append(
        "`behind` = filled after the orders ahead in the queue traded or cancelled; `through` "
        "= the level was taken out past the quote; `crossing` = an incoming order priced "
        "through the quote. Markout = mid move in our favour 1 / 10 / 100 decisions after a "
        "fill, ticks per share. `kept` = share of decisions where the resting quote kept its "
        "price and queue place.\n"
    )
    rows = []
    for run, name, label in subjects:
        for date in dates:
            row = cell(run, "test", "queue", name, date)
            if not row or "share_of_fills_behind" not in row:
                continue
            rows.append(
                [
                    label,
                    short(date),
                    f"{row['passive_shares_per_episode']:.0f}",
                    f"{row['share_of_fills_behind']:.2f} / {row['share_of_fills_through']:.2f}"
                    f" / {row['share_of_fills_crossing']:.2f}",
                    f"{row['markout_1_rows_ticks_per_share']:+.2f} / "
                    f"{row['markout_10_rows_ticks_per_share']:+.2f} / "
                    f"{row['markout_100_rows_ticks_per_share']:+.2f}",
                    f"{row['share_of_quote_steps_kept_in_queue']:.2f}",
                    f"{row['mean_shares_ahead_when_joining']:.0f}",
                    f"{row['pnl_mean_usd_with_rebate_0.002']:+.2f}",
                ]
            )
    header = [
        "policy",
        "date",
        "shares / episode",
        "behind / through / crossing",
        "markout 1 / 10 / 100",
        "kept",
        "shares ahead on joining",
        "PnL with 0.2 c rebate",
    ]
    out.append(table(header, rows))


def section_latency(runs: dict, out: list[str]) -> None:
    pairs = [("_base", "_base_lat5"), ("_s0", "_s0_lat5"), ("_tuned", "_tuned_lat5")]
    if not any(a in runs and b in runs for a, b in pairs):
        return
    out.append("### Zero latency against 5 ms (test dates, queue fills)\n")
    rows = []
    for fast, slow in pairs:
        if fast not in runs or slow not in runs:
            continue
        names = (
            [n for n, _ in rule_names(runs[fast])[:2]] + ["Fixed(15%)"]
            if fast == "_base"
            else list(AGENTS)
        )
        dates = dates_of(runs[fast], "test")
        for name in names:
            shown = f"`{name}`" + (" tuned" if fast == "_tuned" else "")
            for label, run in (("0 ms", runs[fast]), ("5 ms", runs[slow])):
                line = [shown if label == "0 ms" else "", label]
                for date in dates:
                    row = cell(run, "test", "queue", name, date)
                    line.append(
                        f"{pm(row['pnl_mean_usd'], row['pnl_standard_error_usd'])}, "
                        f"through {row.get('share_of_fills_through', 0):.2f}"
                        if row
                        else ""
                    )
                rows.append(line)
    out.append(table(["policy", "latency"] + [short(d) for d in dates], rows))


def main(argv: list[str] | None = None) -> int:
    paths = [Path(p) for p in (argv if argv is not None else sys.argv[1:])]
    if not paths:
        print(__doc__)
        return 2
    out = ["# Final-run tables\n", "Generated by `scripts/final_tables.py`; do not edit.\n"]
    for path in paths:
        summary = json.loads(path.read_text(encoding="utf-8"))
        runs = summary["runs"]
        section_setup(summary["symbol"], runs, out)
        section_predictor(summary, out)
        section_main(runs, out)
        section_tuning(summary, out)
        section_agents(runs, out)
        section_fill_rules(runs, out)
        section_latency(runs, out)
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

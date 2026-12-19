#!/usr/bin/env python3
"""Collect the final-report runs of one symbol into one file of aggregate statistics.

    python scripts/summarize_final.py RUNS SYMBOL --out docs/results/final_SYMBOL.json \\
        [--signal SIGNAL_CHECK.json]

Reads every ``rl_<SYMBOL>_ev*_queue<NAME>*/metrics.json`` and the matching
``pretrain_*<NAME>/pretrain_metrics.json`` under ``RUNS`` and writes, per run, policy,
fill rule and date, the summary rows of :mod:`marketmaker.model.diagnostics` (means,
standard errors, shares, distances, markouts). Nothing row-level is copied: per-episode
lists are used here to form paired differences and are then left out, and no path of
the machine is written.

Paired differences (same episodes, so what the market did cancels):

- ``optimistic_minus_queue``: each policy under ``touch`` and ``cross`` minus itself
  under ``queue`` -- what the optimistic fill rules add on paper;
- ``versus_rules``: C-PPO and D-DQN of each run minus rule policies of the baselines
  run (the members chosen on the validation dates, plus a few fixed references).

Runs named ``_tune_*`` are candidates for model selection (they score validation dates
only); they go to ``tuning`` with their settings, learning curves and validation rows,
next to the ``selection.json`` written by ``select_tuned.py``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

REFERENCES = ("AS", "Fixed(100%)", "Random")
AGENTS = ("C-PPO", "D-DQN")
META_KEYS = (
    "symbols",
    "sessions",
    "rows",
    "valid_rows",
    "train_episodes",
    "val_episodes",
    "test_episodes",
    "split_dates",
    "backbone",
    "trained_under",
    "config",
    "cppo_updates",
    "ddqn_steps",
    "seed",
    "agents",
    "selected_on_validation",
)
PRETRAIN_KEYS = (
    "by_date",
    "linear_baselines",
    "history",
    "epochs_run",
    "horizon",
    "train",
    "val",
    "test",
)


def rounded(value: object) -> object:
    if isinstance(value, float):
        return round(value, 4) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return value


def paired(mine: list[float] | None, base: list[float] | None) -> dict[str, float] | None:
    if not mine or not base or len(mine) != len(base):
        return None
    diff = [a - b for a, b in zip(mine, base, strict=True)]
    n = len(diff)
    mean = sum(diff) / n
    if n < 2:
        return {"mean_usd": mean, "standard_error_usd": 0.0, "episodes": n}
    variance = sum((d - mean) ** 2 for d in diff) / (n - 1)
    return {"mean_usd": mean, "standard_error_usd": math.sqrt(variance / n), "episodes": n}


def episodes(table: dict, policy: str, date: str) -> list[float] | None:
    return table.get(policy, {}).get(date, {}).get("pnl_by_episode_usd")


def summarize_run(report: dict) -> dict:
    out: dict[str, object] = {key: report[key] for key in META_KEYS if key in report}
    diagnostics = report.get("diagnostics", {})
    rows: dict[str, object] = {}
    optimistic: dict[str, object] = {}
    for split, by_mode in diagnostics.items():
        rows[split] = {
            mode: {
                policy: {
                    date: {k: v for k, v in row.items() if not isinstance(v, list)}
                    for date, row in by_date.items()
                }
                for policy, by_date in table.items()
            }
            for mode, table in by_mode.items()
        }
        queue = by_mode.get("queue", {})
        optimistic[split] = {
            mode: {
                policy: {
                    date: paired(row.get("pnl_by_episode_usd"), episodes(queue, policy, date))
                    for date, row in by_date.items()
                }
                for policy, by_date in table.items()
            }
            for mode, table in by_mode.items()
            if mode != "queue"
        }
    out["policies"] = rows
    out["optimistic_minus_queue"] = optimistic
    return out


def summarize_candidate(report: dict) -> dict:
    """One model-selection run: what was tried and how it did on the validation dates."""
    config = report.get("config", {})
    queue = report.get("diagnostics", {}).get("val", {}).get("queue", {})
    keep = ("pnl_mean_usd", "pnl_standard_error_usd", "passive_shares_per_episode", "episodes")
    return {
        "seed": report.get("seed"),
        "cppo_updates": report.get("cppo_updates"),
        "ddqn_steps": report.get("ddqn_steps"),
        "train_settings": report.get("train_settings"),
        "zeta": config.get("zeta"),
        "reward_scale": config.get("reward_scale"),
        "learning_curves": report.get("learning_curves", {}),
        "validation_pooled_pnl_usd": {
            agent: row.get("pnl_mean_usd")
            for agent, row in report.get("results_val", {}).get("queue", {}).items()
        },
        "validation": {
            agent: {date: {k: row[k] for k in keep if k in row} for date, row in by_date.items()}
            for agent, by_date in queue.items()
        },
    }


def versus_rules(report: dict, base: dict) -> dict:
    chosen = list(base.get("selected_on_validation", {}).values())
    names = [name for name in dict.fromkeys([*chosen, *REFERENCES])]
    out: dict[str, object] = {}
    for split, by_mode in report.get("diagnostics", {}).items():
        mine = by_mode.get("queue", {})
        theirs = base.get("diagnostics", {}).get(split, {}).get("queue", {})
        out[split] = {
            agent: {
                rule: {
                    date: paired(row.get("pnl_by_episode_usd"), episodes(theirs, rule, date))
                    for date, row in mine[agent].items()
                }
                for rule in names
                if rule in theirs
            }
            for agent in AGENTS
            if agent in mine
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, help="output root of the experiment scripts")
    parser.add_argument("symbol")
    parser.add_argument("--name", default="_f", help="NAME suffix the runs were made with")
    parser.add_argument(
        "--signal", type=Path, help="JSON written by marketmaker.model.signal_check --out"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    marker = f"_queue{args.name}"
    reports: dict[str, dict] = {}
    for path in sorted(args.runs.glob(f"rl_{args.symbol}_ev*{marker}*/metrics.json")):
        variant = path.parent.name.split(marker, 1)[1] or "_"
        reports[variant] = json.loads(path.read_text(encoding="utf-8"))
    if not reports:
        parser.error("no finished runs found")
    base = reports.get("_base")

    summary: dict[str, object] = {
        "format": "marketmaker-final-summary-v1",
        "symbol": args.symbol,
        "runs": {},
        "pretrain": {},
        "tuning": {},
    }
    for variant, report in reports.items():
        if variant.startswith("_tune_"):
            summary["tuning"][variant[6:]] = summarize_candidate(report)  # type: ignore[index]
            continue
        run = summarize_run(report)
        if base is not None and variant != "_base" and "base" not in variant:
            run["versus_rules"] = versus_rules(report, base)
        summary["runs"][variant] = run  # type: ignore[index]
    for path in sorted(
        args.runs.glob(f"pretrain_{args.symbol}_ev*{args.name}/pretrain_metrics.json")
    ):
        report = json.loads(path.read_text(encoding="utf-8"))
        summary["pretrain"] = {key: report[key] for key in PRETRAIN_KEYS if key in report}

    for path in sorted(args.runs.glob(f"rl_{args.symbol}_ev*{marker}_tunedsrc/selection.json")):
        summary["tuning_selection"] = json.loads(path.read_text(encoding="utf-8"))

    if args.signal:
        # Per-session strength of the raw book signals (aggregates; no fitted quantity).
        summary["signal_check"] = json.loads(args.signal.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(rounded(summary), sort_keys=True, separators=(",", ":"))
    args.out.write_text(text + "\n", encoding="utf-8")
    print(f"{args.symbol}: {len(reports)} runs -> {args.out} ({len(text) // 1024} KiB)")
    for variant, report in reports.items():
        print(f"  {variant}: {report.get('agents')}, seed {report.get('seed')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

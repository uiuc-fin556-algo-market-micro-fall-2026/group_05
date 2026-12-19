#!/usr/bin/env python3
"""Pick the tuned agents on the validation dates and put their weights in one folder.

    python scripts/select_tuned.py RUNS SYMBOL

Reads every ``rl_<SYMBOL>_ev*_queue<NAME>_tune_*/metrics.json`` under ``RUNS`` (written by
``run_final_report.sh SYMBOL tune``; those runs never score the test dates). For each
agent the candidate with the highest mean validation PnL per episode under queue fills
wins; its weights are copied to ``rl_<TAG>_queue<NAME>_tunedsrc`` next to a
``selection.json`` that lists every candidate, so the choice can be checked.
``run_final_report.sh SYMBOL tuned`` then scores that folder on every date.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

AGENTS = {"C-PPO": "cppo.pt", "D-DQN": "ddqn.pt"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path)
    parser.add_argument("symbol")
    parser.add_argument("--name", default="_f")
    args = parser.parse_args(argv)

    marker = f"_queue{args.name}_tune_"
    candidates: dict[str, dict] = {}
    folders: dict[str, Path] = {}
    for path in sorted(args.runs.glob(f"rl_{args.symbol}_ev*{marker}*/metrics.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        variant = path.parent.name.split(marker, 1)[1]
        table = report.get("results_val", {}).get(report.get("trained_under", "queue"), {})
        candidates[variant] = {
            agent: round(table[agent]["pnl_mean_usd"], 4) for agent in AGENTS if agent in table
        }
        folders[variant] = path.parent
    if not candidates:
        parser.error("no finished tuning runs found")
    tag = next(iter(folders.values())).name.split(marker, 1)[0]
    out = args.runs / f"{tag}_queue{args.name}_tunedsrc"
    out.mkdir(parents=True, exist_ok=True)
    chosen: dict[str, str] = {}
    for agent, weights in AGENTS.items():
        scored = {v: c[agent] for v, c in candidates.items() if agent in c}
        if not scored:
            parser.error(f"no tuning run has a validation score for {agent}")
        chosen[agent] = max(scored, key=lambda v: scored[v])
        shutil.copyfile(folders[chosen[agent]] / weights, out / weights)
    selection = {
        "criterion": "mean validation PnL per episode (USD), queue fills, best checkpoint",
        "chosen": chosen,
        "validation_pnl_usd": candidates,
    }
    (out / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    for variant, scores in candidates.items():
        marks = " ".join(
            f"{agent} {scores.get(agent, float('nan')):+.2f}" + "*" * (chosen[agent] == variant)
            for agent in AGENTS
        )
        print(f"{variant}: {marks}")
    print(f"chosen -> {out.name}: {chosen}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

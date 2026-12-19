"""Train the reference agents on fill tapes and compare execution assumptions.

    python -m marketmaker.model.run --tapes DIR_OR_FILES... --out OUTSIDE_REPO/run1 \
        --checkpoint BACKBONE.pt

    python -m marketmaker.model.run --synthetic --out OUTSIDE_REPO/smoke   # no market data

Tapes are ordered by session; training uses the earlier dates and evaluation the later
ones (``--val-dates`` / ``--test-dates`` name whole trading dates). Only aggregate
metrics and model weights are written, and never inside the repository. A synthetic run
and a run without ``--checkpoint`` prove the pipeline works; their numbers are not
research results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from marketmaker.execution.synthetic import synthetic_session
from marketmaker.execution.tape import (
    NS_PER_SECOND,
    REGULAR_OPEN_NS,
    DayTape,
    GridSpec,
    TapeBuilder,
)
from marketmaker.model.bridge import run_experiment
from marketmaker.model.env import FILL_MODES, L3EnvConfig
from marketmaker.model.tuning import parse_settings


def load_tapes(paths: list[Path]) -> list[DayTape]:
    files: list[Path] = []
    for path in paths:
        files.extend(sorted(path.glob("*.json.gz")) if path.is_dir() else [path])
    tapes = [DayTape.load(path) for path in files]
    return sorted(tapes, key=lambda tape: (tape.session, tape.symbol))


def synthetic_tapes(sessions: int = 2, seconds: int = 600) -> list[DayTape]:
    grid = GridSpec(
        interval_ns=NS_PER_SECOND,
        start_ns=REGULAR_OPEN_NS,
        end_ns=REGULAR_OPEN_NS + seconds * NS_PER_SECOND,
    )
    return [
        TapeBuilder("TEST", f"2000010{day + 1}", grid)
        .feed_all(synthetic_session(day, seconds=seconds))
        .finish()
        for day in range(sessions)
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tapes", type=Path, nargs="*", default=[], help="tape files or folders")
    parser.add_argument("--synthetic", action="store_true", help="use invented order flow")
    parser.add_argument("--out", type=Path, required=True, help="output folder outside the repo")
    parser.add_argument("--checkpoint", help="pretrained Attn-LOB backbone weights")
    parser.add_argument("--train-mode", choices=FILL_MODES, default="queue")
    parser.add_argument("--episode-len", type=int, default=30)
    parser.add_argument("--trade-unit", type=int, default=100)
    parser.add_argument("--max-bias", type=float, default=0.05)
    parser.add_argument("--max-spread", type=float, default=0.10)
    parser.add_argument("--zeta", type=float, default=0.01)
    parser.add_argument("--reward-scale", type=float, default=1.0)
    parser.add_argument("--latency-us", type=int, default=0)
    parser.add_argument("--inside-spread", action="store_true", help="allow quotes inside touch")
    parser.add_argument("--terminal-close", choices=("touch", "mid"), default="touch")
    parser.add_argument("--maker-rebate", type=float, default=0.0)
    parser.add_argument("--taker-fee", type=float, default=0.0)
    parser.add_argument(
        "--no-crossing-adds",
        action="store_true",
        help="queue rule: do not fill a quote from orders that later rest at or through it",
    )
    parser.add_argument("--test-sessions", type=int, default=0, help="hold out the last N dates")
    parser.add_argument("--val-dates", nargs="*", default=[], help="YYYYMMDD validation dates")
    parser.add_argument("--test-dates", nargs="*", default=[], help="YYYYMMDD test dates")
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--cppo-updates", type=int, default=300)
    parser.add_argument("--ddqn-steps", type=int, default=150_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--baselines-only",
        action="store_true",
        help="train nothing and score only the rule-based policies",
    )
    parser.add_argument(
        "--as-grid",
        action="store_true",
        help="also score the Avellaneda-Stoikov parameter grid (chosen on validation dates)",
    )
    parser.add_argument(
        "--agents", type=Path, help="folder with cppo.pt and ddqn.pt to score instead of training"
    )
    parser.add_argument(
        "--set",
        nargs="*",
        default=None,
        metavar="NAME=VALUE",
        help="train with marketmaker.model.tuning and these settings, e.g. gamma=0.999 "
        "checkpoints=10 (no value: the reference settings through the same code)",
    )
    parser.add_argument(
        "--agents-only", action="store_true", help="score C-PPO and D-DQN and no rule policy"
    )
    parser.add_argument(
        "--fill-modes",
        nargs="+",
        choices=FILL_MODES,
        default=list(FILL_MODES),
        help="fill rules to score under (default: all three)",
    )
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="leave the test dates unscored (runs that only compete for selection)",
    )
    args = parser.parse_args(argv)
    try:
        settings = parse_settings(args.set) if args.set is not None else None
    except ValueError as error:
        parser.error(str(error))

    repo_root = Path(__file__).resolve().parents[3]
    out = args.out.expanduser().resolve()
    if out == repo_root or repo_root in out.parents:
        parser.error("--out must be outside the repository")
    if args.synthetic == bool(args.tapes):
        parser.error("give either --tapes or --synthetic")
    tapes = synthetic_tapes() if args.synthetic else load_tapes(args.tapes)
    if not tapes:
        parser.error("no tapes found")
    config = L3EnvConfig(
        fill_mode=args.train_mode,
        episode_len=args.episode_len,
        trade_unit=args.trade_unit,
        max_bias=args.max_bias,
        max_spread=args.max_spread,
        zeta=args.zeta,
        reward_scale=args.reward_scale,
        latency_ns=args.latency_us * 1_000,
        touch_floor=not args.inside_spread,
        terminal_close=args.terminal_close,
        maker_rebate=args.maker_rebate,
        taker_fee=args.taker_fee,
        crossing_adds=not args.no_crossing_adds,
    )
    summary = run_experiment(
        tapes,
        config,
        out,
        checkpoint=args.checkpoint,
        cppo_updates=args.cppo_updates,
        ddqn_steps=args.ddqn_steps,
        train_frac=args.train_frac,
        test_sessions=args.test_sessions,
        val_dates=tuple(args.val_dates),
        test_dates=tuple(args.test_dates),
        seed=args.seed,
        agents_dir=args.agents,
        baselines_only=args.baselines_only,
        as_grid=args.as_grid,
        settings=settings,
        fill_modes=tuple(args.fill_modes),
        agents_only=args.agents_only,
        validation_only=args.validation_only,
    )
    summary["synthetic"] = bool(args.synthetic)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    compact = {
        mode: {name: round(m["pnl_mean_usd"], 4) for name, m in table.items()}
        for mode, table in summary["results"].items()  # type: ignore[union-attr]
    }
    json.dump(
        {
            "train_episodes": summary["train_episodes"],
            "val_episodes": summary["val_episodes"],
            "test_episodes": summary["test_episodes"],
            "split_dates": summary["split_dates"],
            "backbone": summary["backbone"],
            "synthetic": summary["synthetic"],
            "selected_on_validation": summary["selected_on_validation"],
            "learning_curves": summary["learning_curves"],
            "mean_test_pnl_usd_by_fill_rule": compact,
        },
        sys.stdout,
        indent=2,
    )
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

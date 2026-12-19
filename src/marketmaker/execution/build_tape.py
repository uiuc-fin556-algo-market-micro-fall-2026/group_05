"""Build one instrument's fill tape from Part 1 output.

From the Part 1 Parquet dataset (``marketmaker build-mbo``; needs pyarrow):

    python -m marketmaker.execution.build_tape --mbo-root DATASET_ROOT \
        --symbol SYMBOL --session YYYYMMDD --output OUTSIDE_REPO/tape.json.gz \
        --check-snapshots

From a ``marketmaker replay-itch`` run:

    python -m marketmaker.execution.build_tape --events RUN/events.jsonl \
        --symbol SYMBOL --session YYYYMMDD --output OUTSIDE_REPO/tape.json.gz

The output holds row-level decoded market data. It is refused inside the repository
and must stay on the authorized machine. Only the aggregate summary is printed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path

from marketmaker.execution.mbo import (
    build_tape_from_mbo,
    check_against_snapshots,
    iter_mbo_rows,
    iter_snapshot_rows,
    resolve_session_id,
)
from marketmaker.execution.tape import NS_PER_SECOND, GridSpec, TapeBuilder, TapeError


def iter_rows(path: Path) -> Iterator[dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def check_snapshots(events: Path, snapshots: Path, symbol: str, session: str) -> dict[str, int]:
    """Compare our displayed levels with upstream top-K snapshots at equal sequences.

    Upstream snapshots are taken right after a given message sequence. Agreement means
    two independent replays of the same instrument reached the same book.
    """
    wanted: dict[int, dict[str, object]] = {}
    for row in iter_rows(snapshots):
        if row.get("symbol") == symbol and type(row.get("sequence")) is int:
            wanted[row["sequence"]] = row  # type: ignore[index]
    builder = TapeBuilder(symbol, session)
    result = {"compared": 0, "mismatched": 0, "skipped_invalid": 0}
    for row in iter_rows(events):
        builder.feed(row)
        snap = wanted.get(row.get("sequence"))  # type: ignore[arg-type]
        if snap is None:
            continue
        if not snap.get("valid") or not builder.book_valid:
            result["skipped_invalid"] += 1
            continue
        depth = max(len(snap["bids"]), len(snap["asks"]), 1)  # type: ignore[arg-type]
        bids, asks = builder.top(depth)
        result["compared"] += 1
        if bids != snap["bids"] or asks != snap["asks"]:
            result["mismatched"] += 1
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mbo-root", type=Path, help="Part 1 Parquet dataset root")
    source.add_argument("--events", type=Path, help="normalized events.jsonl from replay-itch")
    parser.add_argument("--session-id", help="Part 1 session key; needed if the date has several")
    parser.add_argument(
        "--check-snapshots",
        action="store_true",
        help="with --mbo-root: compare decision-time levels with Part 1 lob_snapshots",
    )
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--session", required=True, help="YYYYMMDD")
    parser.add_argument("--output", type=Path, required=True, help="tape file outside the repo")
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--sample-seconds", type=float, help="time grid step (default 10)")
    parser.add_argument("--sample-events", type=int, help="decide every N instrument events")
    parser.add_argument("--start-seconds", type=int, default=9 * 3600 + 30 * 60)
    parser.add_argument("--end-seconds", type=int, default=16 * 3600)
    parser.add_argument("--snapshots", type=Path, help="upstream snapshots.jsonl to cross-check")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[3]
    output = args.output.expanduser().resolve()
    if output == repo_root or repo_root in output.parents:
        parser.error("output must be outside the repository")
    if len(args.session) != 8 or not args.session.isdigit():
        parser.error("session must be an eight-digit YYYYMMDD value")
    if args.sample_seconds is not None and args.sample_events is not None:
        parser.error("choose --sample-seconds or --sample-events, not both")
    if args.check_snapshots and args.sample_events is not None:
        # Part 1 snapshots sit on a fixed time grid; an event grid shares no decision
        # times with it, so nothing would be compared. Check a time-grid tape of the
        # same symbol-session instead: both grids use the same replay.
        parser.error("--check-snapshots needs a time grid; it cannot check --sample-events")
    try:
        if args.sample_events is not None:
            interval, every = None, args.sample_events
        else:
            interval, every = round((args.sample_seconds or 10) * NS_PER_SECOND), None
        grid = GridSpec(
            interval_ns=interval,
            every_events=every,
            start_ns=args.start_seconds * NS_PER_SECOND,
            end_ns=args.end_seconds * NS_PER_SECOND,
        )
        check: dict[str, int] | None = None
        if args.mbo_root is not None:
            session_id = resolve_session_id(
                args.mbo_root, args.session, args.symbol, args.session_id
            )
            rows = iter_mbo_rows(args.mbo_root, args.session, args.symbol, session_id)
            tape = build_tape_from_mbo(rows, args.symbol, args.session, grid, depth=args.depth)
            if args.check_snapshots:
                check = check_against_snapshots(
                    tape, iter_snapshot_rows(args.mbo_root, args.session, args.symbol, session_id)
                )
        else:
            builder = TapeBuilder(args.symbol, args.session, grid, depth=args.depth)
            tape = builder.feed_all(iter_rows(args.events)).finish()
    except (OSError, TapeError, json.JSONDecodeError) as exc:
        detail = f": {exc}" if isinstance(exc, TapeError) else ""
        parser.error(f"tape build failed ({type(exc).__name__}{detail})")
    summary: dict[str, object] = {"symbol": tape.symbol, "session": tape.session, **tape.meta}
    if check is not None:
        summary["snapshot_check"] = check
        if check["mismatched"] or check["validity_differs"] or not check["compared"]:
            # Fail closed: a tape whose book disagrees with Part 1, or that could not be
            # compared at all, is not written.
            summary["written"] = False
            json.dump(summary, sys.stdout, indent=2, sort_keys=True)
            print()
            print("snapshot check failed; tape not written", file=sys.stderr)
            return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    tape.save(output)
    if args.snapshots is not None and args.events is not None:
        summary["snapshot_check"] = check_snapshots(
            args.events, args.snapshots, args.symbol, args.session
        )
    json.dump(summary, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

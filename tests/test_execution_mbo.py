"""Part 1 ``mbo_events`` adapter. All inputs are invented synthetic order flow."""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from marketmaker.data.mbo_book import MboBook
from marketmaker.data.normalization import itch_price_to_1e9, itch_time_to_unix_ns
from marketmaker.execution import ASK, BID, GridSpec, QueueFillModel, TapeBuilder, TapeError
from marketmaker.execution import build_tape as build_tape_cli
from marketmaker.execution.mbo import (
    build_tape_from_mbo,
    check_against_snapshots,
    mbo_to_tape_rows,
)
from marketmaker.execution.synthetic import synthetic_session

SECOND = 1_000_000_000
OPEN = 34_200 * SECOND
SESSION = "20250102"
DAY = date(2025, 1, 2)
SESSION_ID = "2025-01-02-session-01"
SYMBOL = "TEST"
MIDNIGHT = itch_time_to_unix_ns(DAY, 0)
PX = 1_000_000


def to_mbo(itch_rows: Iterable[dict[str, object]], *, nonprintable: frozenset[int] = frozenset()):
    """Re-encode ITCH-style rows the way Part 1 stores them (A / C / T-F-C / C-A groups).

    ``nonprintable`` holds match ids to encode as non-printable executions (F-C).
    """
    orders: dict[int, list[Any]] = {}  # id -> [side, price, remaining]
    out: list[dict[str, Any]] = []
    index = 0
    group = 0

    def emit(rows: list[dict[str, Any]], time_ns: int) -> None:
        nonlocal index, group
        group += 1
        for record, row in enumerate(rows):
            index += 1
            out.append(
                {
                    "date": DAY.isoformat(),
                    "session_id": SESSION_ID,
                    "symbol": SYMBOL,
                    "instrument_id": 7,
                    "event_group_id": f"{SESSION_ID}:{group}",
                    "event_index": index,
                    "record_index": record,
                    "sequence": group,
                    "ts_event_ns": MIDNIGHT + time_ns,
                    "ts_recv_ns": MIDNIGHT + time_ns,
                    "price_1e9": itch_price_to_1e9(row.get("price_1e4")),
                    "event_valid": True,
                    "book_valid_before": True,
                    "book_valid_after": True,
                    **row,
                }
            )

    def reduction(order_id: int, size: int) -> dict[str, Any]:
        side, price, _ = orders[order_id]
        orders[order_id][2] -= size
        if orders[order_id][2] == 0:
            del orders[order_id]
        return {"action": "C", "side": side, "price_1e4": price, "size": size, "order_id": order_id}

    for row in itch_rows:
        kind, t, oid = row["message_type"], row["exchange_time_ns"], row["order_id"]
        if kind == "A":
            side = "B" if row["side"] == "B" else "A"
            orders[oid] = [side, row["price_1e4"], row["quantity"]]
            add = {"action": "A", "side": side, "price_1e4": row["price_1e4"]}
            emit([{**add, "size": row["quantity"], "order_id": oid}], t)
        elif kind == "E":
            side, price, _ = orders[oid]
            qty = row["quantity"]
            fill = {"side": side, "price_1e4": price, "size": qty}
            rows = [
                {"action": "T", "order_id": 0, **fill, "side": "N"},
                {"action": "F", "order_id": oid, **fill},
                reduction(oid, qty),
            ]
            emit(rows[1:] if row["match_id"] in nonprintable else rows, t)
        elif kind == "X":
            emit([reduction(oid, row["quantity"])], t)
        elif kind == "D":
            emit([reduction(oid, orders[oid][2])], t)
        elif kind == "U":
            old = row["replacement_id"]
            side = orders[old][0]
            gone = reduction(old, orders[old][2])
            orders[oid] = [side, row["price_1e4"], row["quantity"]]
            add = {"action": "A", "side": side, "price_1e4": row["price_1e4"]}
            emit([gone, {**add, "size": row["quantity"], "order_id": oid}], t)
    return out


def grid(seconds: int = 10, span: int = 600) -> GridSpec:
    return GridSpec(interval_ns=seconds * SECOND, start_ns=OPEN, end_ns=OPEN + span * SECOND)


def one(action: str, index: int, t: int, **fields: Any) -> dict[str, Any]:
    base = {
        "session_id": SESSION_ID,
        "symbol": SYMBOL,
        "instrument_id": 7,
        "event_group_id": fields.pop("group", f"g{index}"),
        "event_index": index,
        "ts_event_ns": MIDNIGHT + t,
        "action": action,
        "side": "N",
        "price_1e4": None,
        "size": 0,
        "order_id": 0,
        "event_valid": True,
        "book_valid_before": True,
        "book_valid_after": True,
    }
    base.update(fields)
    return base


def seeded(start: int = 1) -> list[dict[str, Any]]:
    """Bid 99.99 x 300 (order 1) and ask 100.01 x 300 (order 2) before the open."""
    t = OPEN - SECOND
    return [
        one("A", start, t, side="B", price_1e4=PX - 100, size=300, order_id=1),
        one("A", start + 1, t, side="A", price_1e4=PX + 100, size=300, order_id=2),
    ]


@pytest.mark.parametrize("seed", range(6))
def test_same_tape_and_same_fills_as_the_itch_path(seed: int) -> None:
    itch = synthetic_session(seed, seconds=600, start_ns=OPEN, symbol=SYMBOL)
    direct = TapeBuilder(SYMBOL, SESSION, grid()).feed_all(itch).finish()
    adapted = build_tape_from_mbo(to_mbo(itch), SYMBOL, SESSION, grid())

    assert adapted.n_rows == direct.n_rows > 10
    for name in (
        "grid_time_ns",
        "grid_valid",
        "bid_price",
        "bid_size",
        "ask_price",
        "ask_size",
        "grid_exec_lo",
        "grid_add_lo",
        "exec_time_ns",
        "exec_side",
        "exec_price",
        "exec_trade_price",
        "exec_qty",
        "add_time_ns",
        "add_side",
        "add_price",
        "add_qty",
        "add_order_id",
        "add_replaces",
    ):
        assert getattr(adapted, name) == getattr(direct, name), name
    assert sum(direct.exec_qty) > 0 and len(direct.add_replaces) > sum(
        1 for r in direct.add_replaces if not r
    )

    # Sequences differ (event_index vs message sequence) but order every event the same
    # way, so the queue rule must return identical fills for identical quotes.
    ours, theirs = QueueFillModel(adapted), QueueFillModel(direct)
    filled = 0
    for row in range(0, direct.n_rows - 3, 2):
        if not direct.grid_valid[row]:
            continue
        bids, asks = direct.levels(row)
        for side, price in ((BID, bids[0][0]), (ASK, asks[0][0]), (BID, bids[0][0] + 100)):
            a, b = ours.place(row, side, price, 500), theirs.place(row, side, price, 500)
            assert a.queue_ahead == b.queue_ahead
            for step in (row, row + 1, row + 2):
                got, want = ours.advance(a, step), theirs.advance(b, step)
                assert got == want
                filled += got
    assert filled > 0


def test_nonprintable_groups_keep_the_book_identical() -> None:
    itch = synthetic_session(2, seconds=600, start_ns=OPEN, symbol=SYMBOL)
    direct = TapeBuilder(SYMBOL, SESSION, grid()).feed_all(itch).finish()
    marked = frozenset(
        row["match_id"] for row in itch if row["message_type"] == "E" and row["match_id"] % 2
    )
    adapted = build_tape_from_mbo(to_mbo(itch, nonprintable=marked), SYMBOL, SESSION, grid())
    assert adapted.bid_size == direct.bid_size and adapted.ask_size == direct.ask_size
    assert adapted.grid_valid == direct.grid_valid
    assert adapted.meta["mbo"]["nonprintable_executions_excluded"] == len(marked) > 0
    assert 0 < len(adapted.exec_qty) < len(direct.exec_qty)


def test_decision_levels_match_part1_book_snapshots() -> None:
    """Cross-check against the Part 1 book class, an independent implementation."""
    itch = synthetic_session(3, seconds=600, start_ns=OPEN, symbol=SYMBOL)
    rows = to_mbo(itch)
    tape = build_tape_from_mbo(rows, SYMBOL, SESSION, grid())

    book = MboBook(SYMBOL)
    book.initialize()
    step = 10 * SECOND
    cutoff = MIDNIGHT + OPEN
    snapshots = []
    for row in rows:
        while cutoff <= row["ts_event_ns"]:
            snap = book.snapshot(
                depth=10,
                date=DAY.isoformat(),
                session_id=SESSION_ID,
                instrument_id=7,
                cutoff_ns=cutoff,
                last_event_ns=None,
                last_recv_ns=None,
                sequence=None,
            )
            snapshots.append(snap)
            cutoff += step
        book.apply({**row, "price": row["price_1e9"]})
    book.assert_aggregates_match_orders()

    result = check_against_snapshots(tape, snapshots)
    assert result["compared"] > 30
    assert result["mismatched"] == 0 and result["validity_differs"] == 0

    snapshots[5]["bid_levels"][0]["size"] += 1
    assert check_against_snapshots(tape, snapshots)["mismatched"] == 1


def test_printable_execution_is_one_fill_and_one_reduction() -> None:
    t = OPEN + SECOND
    rows = seeded() + [
        one("T", 3, t, group="x", price_1e4=PX - 100, size=120),
        one("F", 4, t, group="x", side="B", price_1e4=PX - 100, size=120, order_id=1),
        one("C", 5, t, group="x", side="B", price_1e4=PX - 100, size=120, order_id=1),
        one("A", 6, OPEN + 11 * SECOND, side="B", price_1e4=PX - 200, size=10, order_id=3),
    ]
    tape = build_tape_from_mbo(rows, SYMBOL, SESSION, grid())
    assert tape.exec_qty == [120] and tape.exec_side == [BID] and tape.exec_price == [PX - 100]
    assert tape.levels(1)[0] == [(PX - 100, 180)]
    assert tape.meta["source"] == "part1-mbo-events"
    assert tape.meta["mbo"]["groups"] == 4 and tape.meta["mbo"]["rows"] == 6


def test_nonprintable_execution_reduces_the_book_but_is_not_a_fill() -> None:
    t = OPEN + SECOND
    rows = seeded() + [
        one("F", 3, t, group="x", side="B", price_1e4=PX - 100, size=120, order_id=1),
        one("C", 4, t, group="x", side="B", price_1e4=PX - 100, size=120, order_id=1),
        one("T", 5, t, price_1e4=PX - 100, size=5000),
        one("A", 6, OPEN + 11 * SECOND, side="B", price_1e4=PX - 200, size=10, order_id=3),
    ]
    tape = build_tape_from_mbo(rows, SYMBOL, SESSION, grid())
    assert tape.exec_qty == []
    assert tape.levels(1)[0] == [(PX - 100, 180)]
    assert tape.hidden_qty == [5000]
    assert tape.meta["mbo"]["nonprintable_executions_excluded"] == 1
    assert tape.meta["mbo"]["unattributed_trade_prints"] == 1
    # A quote behind the resting bid must not be filled by the auction reduction.
    model = QueueFillModel(tape)
    quote = model.place(0, BID, PX - 100, 100)
    assert model.advance(quote, 0) == 0


def test_replace_is_a_new_order_at_the_back() -> None:
    t = OPEN + SECOND
    rows = seeded() + [
        one("C", 3, t, group="r", side="B", price_1e4=PX - 100, size=300, order_id=1),
        one("A", 4, t, group="r", side="B", price_1e4=PX - 200, size=250, order_id=9),
        one("A", 5, OPEN + 11 * SECOND, side="B", price_1e4=PX - 300, size=10, order_id=3),
    ]
    tape = build_tape_from_mbo(rows, SYMBOL, SESSION, grid())
    assert tape.add_order_id == [9, 3] and tape.add_replaces == [1, 0]
    assert tape.levels(1)[0] == [(PX - 200, 250)]


def test_unknown_group_and_upstream_invalid_fail_closed() -> None:
    late = one("A", 9, OPEN + 21 * SECOND, side="B", price_1e4=PX - 300, size=10, order_id=3)
    odd = [
        one("T", 3, OPEN + SECOND, group="o", price_1e4=PX, size=1),
        one("T", 4, OPEN + SECOND, group="o", price_1e4=PX, size=1),
    ]
    tape = build_tape_from_mbo(seeded() + odd + [late], SYMBOL, SESSION, grid())
    assert tape.grid_valid[:3] == [1, 0, 0] and tape.meta["mbo"]["unknown_groups"] == 1

    bad = one("A", 3, OPEN + SECOND, side="B", price_1e4=PX - 200, size=10, order_id=5)
    bad["book_valid_after"] = False
    bad["event_valid"] = False
    tape = build_tape_from_mbo(seeded() + [bad, late], SYMBOL, SESSION, grid())
    assert tape.grid_valid[:3] == [1, 0, 0]

    cold = [dict(row, book_valid_before=False) for row in seeded()]
    tape = build_tape_from_mbo(cold + [late], SYMBOL, SESSION, grid())
    assert not any(tape.grid_valid)


def test_stream_shape_errors() -> None:
    rows = seeded()
    with pytest.raises(TapeError):
        list(mbo_to_tape_rows([rows[1], rows[0]], SESSION))
    with pytest.raises(TapeError):
        list(mbo_to_tape_rows([rows[0], dict(rows[1], session_id="other")], SESSION))
    with pytest.raises(TapeError):
        list(mbo_to_tape_rows([rows[0], dict(rows[1], instrument_id=8)], SESSION))
    with pytest.raises(TapeError):
        list(mbo_to_tape_rows(rows, "20250103"))  # a different trading date
    with pytest.raises(TapeError):
        list(mbo_to_tape_rows(rows, "2025-01-02"))
    with pytest.raises(TapeError):
        build_tape_from_mbo(rows, "OTHER", SESSION, grid())


def test_cli_reads_part1_parquet_layout(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    itch = synthetic_session(1, seconds=300, start_ns=OPEN, symbol=SYMBOL)
    rows = to_mbo(itch)
    other = [dict(row, symbol="ZZZ", instrument_id=9) for row in rows[:50]]
    root = tmp_path / "dataset"
    events_dir = root / f"date={DAY.isoformat()}" / "mbo_events"
    snaps_dir = root / f"date={DAY.isoformat()}" / "lob_snapshots"
    events_dir.mkdir(parents=True)
    snaps_dir.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(other + rows), events_dir / "part-000.parquet")

    expected = build_tape_from_mbo(rows, SYMBOL, SESSION, grid(span=300))
    snapshots = []
    for row in range(expected.n_rows):
        bids, asks = expected.levels(row)
        snapshots.append(
            {
                "date": DAY.isoformat(),
                "session_id": SESSION_ID,
                "symbol": SYMBOL,
                "observation_ts_event_ns": MIDNIGHT + expected.grid_time_ns[row],
                "bid_levels": [{"price_1e4": p, "size": q} for p, q in bids],
                "ask_levels": [{"price_1e4": p, "size": q} for p, q in asks],
                "observation_suitable": bool(expected.grid_valid[row]),
            }
        )
    pq.write_table(pa.Table.from_pylist(snapshots), snaps_dir / "part-000.parquet")

    out = tmp_path / "tapes" / "tape.json.gz"
    args = ["--mbo-root", str(root), "--symbol", SYMBOL, "--session", SESSION]
    args += ["--output", str(out), "--end-seconds", str(34_200 + 300), "--check-snapshots"]
    assert build_tape_cli.main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["snapshot_check"]["compared"] == sum(expected.grid_valid) > 5
    assert summary["snapshot_check"]["mismatched"] == 0
    assert summary["mbo"]["rows"] == len(rows)

    from marketmaker.execution import DayTape

    assert DayTape.load(out).exec_qty == expected.exec_qty

    with pytest.raises(SystemExit):
        build_tape_cli.main(args + ["--session-id", "2025-01-02-session-09"])

    # An event grid shares no decision times with the snapshots: refuse, do not pass.
    with pytest.raises(SystemExit):
        build_tape_cli.main(args + ["--sample-events", "50"])
    events = tmp_path / "tapes" / "events.json.gz"
    no_check = [a for a in args if a != "--check-snapshots"]
    no_check[no_check.index(str(out))] = str(events)
    capsys.readouterr()
    assert build_tape_cli.main(no_check + ["--sample-events", "50"]) == 0
    assert json.loads(capsys.readouterr().out)["grid_rows"] > 20

    # A book that disagrees with Part 1 is an error and leaves no tape behind.
    bad = [dict(snap) for snap in snapshots]
    for snap in bad:
        snap["bid_levels"] = [dict(lv, size=lv["size"] + 1) for lv in snap["bid_levels"]]
    pq.write_table(pa.Table.from_pylist(bad), snaps_dir / "part-000.parquet")
    refused = tmp_path / "tapes" / "refused.json.gz"
    args[args.index(str(out))] = str(refused)
    assert build_tape_cli.main(args) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out)["snapshot_check"]["mismatched"] > 5
    assert "not written" in captured.err
    assert not refused.exists()

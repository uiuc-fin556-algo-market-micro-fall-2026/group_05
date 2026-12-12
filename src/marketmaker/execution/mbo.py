"""Adapt Part 1 ``mbo_events`` rows to the fill-tape builder.

Part 1 (``docs/PART1_HANDOFF.md``) stores pcapmbo-normalized market-by-order rows. One
exchange message becomes an ``F_LAST``-terminated group of ``A`` (add), ``C`` (resting
quantity removed), ``T`` (trade print) and ``F`` (fill, informational) rows. This module
turns each group back into the single message the tape builder consumes:

    A      order add                    -> add
    C      cancel or delete             -> reduction (a delete removes what was left)
    C A    replace                      -> replace: new order, new priority
    T F C  printable execution          -> execution against the resting order
    F C    non-printable execution      -> reduction only (see below)
    T      trade without a book change  -> non-displayed print (see below)

Two things the normalized rows no longer say, and how they are handled:

* A non-printable execution is, in the source protocol, the part of an auction cross
  that is reported again in the cross print. It still removes resting quantity, but it
  is not counted as a fill opportunity for a continuous-market quote.
* A lone ``T`` group is either a non-displayed trade or an auction cross print; the
  origin is not preserved. Both are stored as non-displayed prints, so the optional
  ``hidden_through`` fill rule must stay off for tapes built from this source.

The row order key is ``event_index`` (unique and increasing within a date), used as the
tape sequence. Time is converted from UTC epoch nanoseconds to nanoseconds since
Eastern midnight with integer arithmetic. Reading Parquet needs ``pyarrow``; the
conversion itself is standard library only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from datetime import date
from pathlib import Path
from typing import Any

from marketmaker.data.normalization import itch_time_to_unix_ns
from marketmaker.execution.tape import DayTape, GridSpec, TapeBuilder, TapeError

NS_PER_DAY = 86_400 * 1_000_000_000
SOURCE = "part1-mbo-events"
_SIDE = {"B": "B", "A": "S"}
EVENT_COLUMNS = (
    "session_id",
    "symbol",
    "instrument_id",
    "event_group_id",
    "event_index",
    "ts_event_ns",
    "action",
    "side",
    "price_1e4",
    "size",
    "order_id",
    "event_valid",
    "book_valid_before",
    "book_valid_after",
)
SNAPSHOT_COLUMNS = (
    "session_id",
    "symbol",
    "observation_ts_event_ns",
    "bid_levels",
    "ask_levels",
    "observation_suitable",
)


def session_date(session: str) -> date:
    """``YYYYMMDD`` -> date; the tape's session label is the trading date."""
    if len(session) != 8 or not session.isdigit():
        raise TapeError("session must be an eight-digit YYYYMMDD value")
    try:
        return date(int(session[:4]), int(session[4:6]), int(session[6:]))
    except ValueError as exc:
        raise TapeError("session is not a calendar date") from exc


def _groups(rows: Iterable[Mapping[str, Any]]) -> Iterator[list[Mapping[str, Any]]]:
    group: list[Mapping[str, Any]] = []
    for row in rows:
        if group and row["event_group_id"] != group[0]["event_group_id"]:
            yield group
            group = []
        group.append(row)
    if group:
        yield group


def mbo_to_tape_rows(
    rows: Iterable[Mapping[str, Any]],
    session: str,
    counts: Counter[str] | None = None,
) -> Iterator[dict[str, object]]:
    """Yield tape-builder rows for one symbol and one Part 1 session, in file order.

    ``rows`` must hold a single ``(symbol, session_id, instrument_id)`` from the session's
    first event on; anything else raises, because a queue cannot be seeded mid-stream.
    """
    counts = counts if counts is not None else Counter()
    midnight = itch_time_to_unix_ns(session_date(session), 0)
    key: tuple[Any, Any, Any] | None = None
    last_index = -1
    for group in _groups(rows):
        head = group[0]
        index = head["event_index"]
        if type(index) is not int or index <= last_index:
            raise TapeError("mbo rows are not in increasing event_index order")
        last_index = group[-1]["event_index"]
        group_key = (head["symbol"], head["session_id"], head["instrument_id"])
        if any((r["symbol"], r["session_id"], r["instrument_id"]) != group_key for r in group):
            raise TapeError("mbo group mixes symbols, sessions or instruments")
        time_ns = head["ts_event_ns"] - midnight
        if not 0 <= time_ns < NS_PER_DAY:
            raise TapeError("mbo event time is outside the session date")
        locate = head["instrument_id"]
        if key is None:
            key = group_key
            # Part 1 clears and validates every book at a verified session start.
            yield {
                "message_type": "S",
                "system_event": "O",
                "sequence": index - 1,
                "book_valid_after_event": bool(head["book_valid_before"]),
            }
            yield {
                "message_type": "R",
                "symbol": head["symbol"],
                "locate": locate,
                "sequence": index - 1,
            }
        elif group_key != key:
            raise TapeError("mbo rows span more than one symbol, session or instrument")

        actions = "".join(row["action"] for row in group)
        counts["groups"] += 1
        counts["rows"] += len(group)
        out: dict[str, object] = {
            "sequence": index,
            "exchange_time_ns": time_ns,
            "locate": locate,
            "book_valid_after_event": bool(head["book_valid_after"]),
            "event_valid": all(bool(r["event_valid"]) for r in group if r["action"] in "AC"),
        }
        if actions == "A":
            out.update(
                message_type="A",
                order_id=head["order_id"],
                side=_SIDE.get(head["side"]),
                price_1e4=head["price_1e4"],
                quantity=head["size"],
            )
        elif actions == "C":
            out.update(message_type="X", order_id=head["order_id"], quantity=head["size"])
        elif actions == "CA":
            old, new = group
            if new["side"] != old["side"]:
                out["event_valid"] = False
            out.update(
                message_type="U",
                order_id=new["order_id"],
                replacement_id=old["order_id"],
                price_1e4=new["price_1e4"],
                quantity=new["size"],
            )
        elif actions == "TFC":
            trade, _, reduction = group
            if trade["size"] != reduction["size"]:
                counts["execution_size_mismatches"] += 1
            out.update(
                message_type="E",
                order_id=reduction["order_id"],
                quantity=reduction["size"],
                price_1e4=trade["price_1e4"],
            )
        elif actions == "FC":
            counts["nonprintable_executions_excluded"] += 1
            reduction = group[1]
            out.update(message_type="X", order_id=reduction["order_id"], quantity=reduction["size"])
        elif actions == "T":
            counts["unattributed_trade_prints"] += 1
            out.update(message_type="P", price_1e4=head["price_1e4"], quantity=head["size"])
        else:
            # Unknown shape: an order row the builder rejects, so the book fails closed.
            counts["unknown_groups"] += 1
            out.update(message_type="A", order_id=0, event_valid=False)
        yield out


def build_tape_from_mbo(
    rows: Iterable[Mapping[str, Any]],
    symbol: str,
    session: str,
    grid: GridSpec | None = None,
    *,
    depth: int = 10,
) -> DayTape:
    """Fill tape for one symbol-session of Part 1 ``mbo_events`` rows."""
    counts: Counter[str] = Counter()
    builder = TapeBuilder(symbol, session, grid, depth=depth)
    builder.feed_all(mbo_to_tape_rows(rows, session, counts))
    if counts["groups"] and builder.locate is None:
        raise TapeError("mbo rows belong to another symbol")
    tape = builder.finish()
    tape.meta["source"] = SOURCE
    tape.meta["mbo"] = dict(sorted(counts.items()))
    return tape


def check_against_snapshots(
    tape: DayTape, snapshots: Iterable[Mapping[str, Any]]
) -> dict[str, int]:
    """Compare the tape's decision-time levels with Part 1 ``lob_snapshots`` rows.

    Both use the same cutoff rule (events strictly before the boundary), so on a shared
    time grid the two independently built books must agree level by level.
    """
    midnight = itch_time_to_unix_ns(session_date(tape.session), 0)
    wanted = {row["observation_ts_event_ns"]: row for row in snapshots}
    result = {"compared": 0, "mismatched": 0, "validity_differs": 0, "no_snapshot": 0}
    for row in range(tape.n_rows):
        snap = wanted.get(tape.grid_time_ns[row] + midnight)
        if snap is None:
            result["no_snapshot"] += 1
            continue
        if bool(tape.grid_valid[row]) != bool(snap["observation_suitable"]):
            result["validity_differs"] += 1
            continue
        if not tape.grid_valid[row]:
            continue
        bids, asks = tape.levels(row)
        theirs_bids = [(lv["price_1e4"], lv["size"]) for lv in snap["bid_levels"]]
        theirs_asks = [(lv["price_1e4"], lv["size"]) for lv in snap["ask_levels"]]
        depth = min(tape.depth, max(len(theirs_bids), len(theirs_asks)))
        result["compared"] += 1
        if bids[:depth] != theirs_bids[:depth] or asks[:depth] != theirs_asks[:depth]:
            result["mismatched"] += 1
    return result


# -- Parquet access (needs pyarrow) ---------------------------------------------------
def _dataset(root: Path, session: str, table: str) -> tuple[Any, Any]:
    try:
        import pyarrow.dataset as ds
    except ModuleNotFoundError as exc:
        raise TapeError("reading Part 1 Parquet needs pyarrow (the market-data extra)") from exc
    day = session_date(session).isoformat()
    path = Path(root) / f"date={day}" / table
    if not path.is_dir():
        raise TapeError(f"no {table} directory for that date under the dataset root")
    return ds, ds.dataset(str(path), format="parquet", partitioning="hive")


def _iter(
    dataset: Any, columns: tuple[str, ...], symbol: str, session_id: str, batch_size: int
) -> Iterator[dict[str, Any]]:
    """Rows of one symbol-session, read one row group at a time, in file order.

    A filtered ``Dataset.to_batches`` scan reads ahead and decodes many row groups of
    the whole date file at once: about 4.5 GB peak to stream one symbol out of a 0.6 GB
    file. Reading each file's row groups in turn and filtering in Arrow keeps the peak
    near one row group (1.4 GB for the largest date, 47.5M rows of one symbol). Files
    are read in sorted path order and the caller still checks that ``event_index``
    increases. ``symbol`` and ``session_id`` must be stored columns, as Part 1 writes
    them, not only hive partition keys.
    """
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    for path in sorted(dataset.files):
        reader = pq.ParquetFile(path)
        batches = reader.iter_batches(
            batch_size=batch_size, columns=list(columns), use_threads=False
        )
        for batch in batches:
            mask = pc.and_(
                pc.equal(batch.column("symbol"), symbol),
                pc.equal(batch.column("session_id"), session_id),
            )
            batch = batch.filter(mask)
            if not batch.num_rows:
                continue
            names = batch.schema.names
            lists = [batch.column(i).to_pylist() for i in range(batch.num_columns)]
            for values in zip(*lists, strict=True):
                yield dict(zip(names, values, strict=True))


def list_session_ids(root: Path, session: str, symbol: str) -> list[str]:
    """Initialized Part 1 session keys for one symbol-date, from the snapshot table."""
    ds, dataset = _dataset(root, session, "lob_snapshots")
    table = dataset.to_table(columns=["session_id"], filter=ds.field("symbol") == symbol)
    found = {value for value in table["session_id"].to_pylist() if value is not None}
    return sorted(value for value in found if not value.endswith("-uninitialized"))


def resolve_session_id(root: Path, session: str, symbol: str, session_id: str | None) -> str:
    found = list_session_ids(root, session, symbol)
    if session_id is not None:
        if session_id not in found:
            raise TapeError("that session id has no snapshots for this symbol and date")
        return session_id
    if len(found) != 1:
        raise TapeError(f"expected one initialized session, found {len(found)}: pass one")
    return found[0]


def iter_mbo_rows(
    root: Path, session: str, symbol: str, session_id: str, *, batch_size: int = 100_000
) -> Iterator[dict[str, Any]]:
    _, dataset = _dataset(root, session, "mbo_events")
    return _iter(dataset, EVENT_COLUMNS, symbol, session_id, batch_size)


def iter_snapshot_rows(
    root: Path, session: str, symbol: str, session_id: str, *, batch_size: int = 10_000
) -> Iterator[dict[str, Any]]:
    _, dataset = _dataset(root, session, "lob_snapshots")
    return _iter(dataset, SNAPSHOT_COLUMNS, symbol, session_id, batch_size)

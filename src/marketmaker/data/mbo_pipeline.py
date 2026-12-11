"""Streaming pcapmbo MBO, trade tape, order book, and causal snapshot pipeline."""

from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from marketmaker.data.itch import decode_mold
from marketmaker.data.mbo_book import MboBook
from marketmaker.data.network import extract_udp
from marketmaker.data.normalization import price_1e9_to_itch
from marketmaker.data.pcap import PcapReader
from marketmaker.data.pcapmbo_adapter import read_pcap_batches, require_pcapmbo

_DEFAULT_DATES = ("20250318", "20250319", "20250321", "20250407", "20250425")
_DEFAULT_SYMBOLS = ("AAPL", "NVDA", "TSLA")


class MboPipelineError(ValueError):
    """Unsafe invocation or inconsistent upstream MBO stream."""


def _date_integrity_is_clean(counts: Counter[str]) -> bool:
    return bool(counts["input_complete"]) and all(
        counts[key] == 0
        for key in (
            "sequence_gap_sessions",
            "duplicate_packets",
            "partial_duplicate_packets",
            "malformed_packets_total",
            "oversized_reductions_total",
            "unknown_orders_total",
            "maybe_bad_book_groups",
            "bad_capture_timestamp_groups",
            "capture_clock_reversals",
            "exchange_clock_reversals",
            "unterminated_event_groups",
        )
    )


def default_dates() -> tuple[str, ...]:
    return _DEFAULT_DATES


def default_symbols() -> tuple[str, ...]:
    return _DEFAULT_SYMBOLS


def _arrow_modules() -> tuple[Any, Any]:
    try:
        import pyarrow as arrow
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise MboPipelineError("build-mbo requires PyArrow from pcapmbo[arrow]") from exc
    return arrow, parquet


def _event_schema() -> Any:
    pa, _ = _arrow_modules()
    return pa.schema(
        [
            ("date", pa.string()),
            ("session_id", pa.string()),
            ("symbol", pa.string()),
            ("instrument_id", pa.uint32()),
            ("event_group_id", pa.string()),
            ("event_index", pa.uint64()),
            ("record_index", pa.uint16()),
            ("sequence", pa.uint32()),
            ("ts_event_ns", pa.int64()),
            ("ts_recv_ns", pa.int64()),
            ("publisher_id", pa.uint16()),
            ("channel_id", pa.uint8()),
            ("action", pa.string()),
            ("side", pa.string()),
            ("price_1e9", pa.int64()),
            ("price_1e4", pa.int64()),
            ("price_scale_compatible", pa.bool_()),
            ("size", pa.uint32()),
            ("order_id", pa.uint64()),
            ("flags", pa.uint8()),
            ("ts_in_delta", pa.int32()),
            ("event_semantics", pa.string()),
            ("event_valid", pa.bool_()),
            ("book_valid_before", pa.bool_()),
            ("book_valid_after", pa.bool_()),
            ("validity_reason", pa.string()),
            ("event_source", pa.string()),
        ]
    )


def _trade_schema() -> Any:
    pa, _ = _arrow_modules()
    return pa.schema(
        [
            ("date", pa.string()),
            ("session_id", pa.string()),
            ("symbol", pa.string()),
            ("instrument_id", pa.uint32()),
            ("trade_event_id", pa.string()),
            ("event_index", pa.uint64()),
            ("sequence", pa.uint32()),
            ("ts_event_ns", pa.int64()),
            ("ts_recv_ns", pa.int64()),
            ("price_1e9", pa.int64()),
            ("price_1e4", pa.int64()),
            ("price_scale_compatible", pa.bool_()),
            ("size", pa.uint32()),
            ("aggressor_side", pa.string()),
            ("aggressor_side_known", pa.bool_()),
            ("trade_origin", pa.string()),
            ("trade_id_available", pa.bool_()),
            ("flags", pa.uint8()),
            ("book_valid", pa.bool_()),
        ]
    )


def _snapshot_schema() -> Any:
    pa, _ = _arrow_modules()
    level = pa.struct(
        [
            ("price_1e9", pa.int64()),
            ("price_1e4", pa.int64()),
            ("size", pa.uint64()),
            ("order_count", pa.uint32()),
        ]
    )
    return pa.schema(
        [
            ("date", pa.string()),
            ("session_id", pa.string()),
            ("symbol", pa.string()),
            ("instrument_id", pa.uint32()),
            ("observation_ts_event_ns", pa.int64()),
            ("last_event_ts_event_ns", pa.int64()),
            ("last_event_ts_recv_ns", pa.int64()),
            ("last_sequence", pa.uint32()),
            ("bid_levels", pa.list_(level)),
            ("ask_levels", pa.list_(level)),
            ("best_bid_1e9", pa.int64()),
            ("best_ask_1e9", pa.int64()),
            ("spread_1e9", pa.int64()),
            ("midpoint_1e9_x2", pa.int64()),
            ("total_bid_depth", pa.uint64()),
            ("total_ask_depth", pa.uint64()),
            ("imbalance", pa.float64()),
            ("market_state", pa.string()),
            ("reconstruction_valid", pa.bool_()),
            ("observation_suitable", pa.bool_()),
            ("validity_reason", pa.string()),
            ("staleness_ns", pa.int64()),
        ]
    )


def _paths_for_date(root: Path, yyyymmdd: str) -> list[Path]:
    directory = root / "xnas_pcaps" / yyyymmdd
    return sorted(p for p in directory.glob("*.pcap.zst") if p.is_file())


def _scan_start_markers(
    paths: list[Path], *, packet_limit_per_file: int = 1000
) -> tuple[list[dict[str, Any]], int]:
    """Inspect only packet prefixes for ITCH O markers; pcapmbo decodes all MBO."""
    starts: dict[tuple[bytes, int], dict[str, Any]] = {}
    scanned = 0
    for path in paths:
        with PcapReader(path) as reader:
            if reader.metadata is None or reader.metadata.link_type != 1:
                continue
            for index, packet in enumerate(reader):
                if index >= packet_limit_per_file:
                    break
                scanned += 1
                udp = extract_udp(packet.data, reader.metadata.link_type)
                if udp is None:
                    continue
                try:
                    mold = decode_mold(udp.payload)
                except ValueError:
                    continue
                for offset, message in enumerate(mold.messages):
                    if len(message) < 12 or message[0] != ord("S") or message[11] != ord("O"):
                        continue
                    sequence = mold.first_sequence + offset
                    key = (mold.session, sequence)
                    starts.setdefault(
                        key,
                        {
                            "transport_session": mold.session,
                            "sequence": sequence,
                            "capture_ns": packet.capture_ns,
                            "verified": sequence == 1,
                        },
                    )
    ordered = sorted(starts.values(), key=lambda x: (x["capture_ns"], x["sequence"]))
    for index, start in enumerate(ordered):
        start["session_id"] = f"{start['capture_ns']}-{index + 1}"
    return ordered, scanned


def _semantics(group: list[dict[str, Any]]) -> str:
    actions = "".join(row["action"] for row in group)
    if actions == "TFC":
        return "displayed_execution"
    if actions == "FC":
        return "nonprintable_execution"
    if actions == "CA":
        return "order_replacement"
    if actions == "A":
        return "order_add"
    if actions == "C":
        return "cancel_or_delete"
    if actions == "T":
        return "trade_origin_not_preserved"
    return "mbo_group:" + actions


class MboEventGrouper:
    """Hold rows until upstream F_LAST, including across Arrow batch edges."""

    def __init__(self, last_flag: int) -> None:
        self.pending: list[dict[str, Any]] = []
        self.last_flag = last_flag

    def append(self, row: dict[str, Any]) -> list[dict[str, Any]] | None:
        if self.pending and row["sequence"] != self.pending[0]["sequence"]:
            raise MboPipelineError("F_LAST missing before next pcapmbo sequence")
        self.pending.append(row)
        if row["flags"] & self.last_flag:
            complete = self.pending
            self.pending = []
            return complete
        return None


def _to_row(batch: Any, column: dict[str, list[Any]], idx: int) -> dict[str, Any]:
    row = {name: values[idx] for name, values in column.items()}
    row["ts_event_ns"] = int(row.pop("ts_event"))
    row["ts_recv_ns"] = int(row.pop("ts_recv"))
    row["price_1e9"] = None if row["price"] is None else int(row["price"])
    row["price"] = row["price_1e9"]
    try:
        row["price_1e4"] = None if row["price_1e9"] is None else price_1e9_to_itch(row["price_1e9"])
        row["price_scale_compatible"] = True
    except ValueError:
        row["price_1e4"] = None
        row["price_scale_compatible"] = False
    row["instrument_id"] = int(row["instrument_id"])
    row["sequence"] = int(row["sequence"])
    row["order_id"] = int(row["order_id"])
    row["size"] = int(row["size"])
    row["flags"] = int(row["flags"])
    row["publisher_id"] = int(row["publisher_id"])
    row["channel_id"] = int(row["channel_id"])
    row["ts_in_delta"] = int(row["ts_in_delta"])
    return row


def _column_lists(batch: Any) -> dict[str, list[Any]]:
    pa, _ = _arrow_modules()
    columns: dict[str, list[Any]] = {}
    for index, field in enumerate(batch.schema):
        array = batch.column(index)
        if field.name in ("ts_event", "ts_recv"):
            array = array.cast(pa.int64())
        columns[field.name] = array.to_pylist()
    return columns


def _write_rows(writer: Any | None, rows: list[dict[str, Any]], schema: Any) -> int:
    if not rows:
        return 0
    pa, _ = _arrow_modules()
    assert writer is not None
    table = pa.Table.from_pylist(rows, schema=schema)
    writer.write_table(table, row_group_size=len(rows))
    return len(rows)


def replay_date(
    root: Path,
    output: Path,
    *,
    yyyymmdd: str,
    symbols: list[str],
    depth: int = 10,
    sample_seconds: int = 10,
    batch_size: int = 100_000,
    file_limit: int | None = None,
) -> dict[str, Any]:
    """Stream one date into partitioned Parquet outputs and a private validation JSON."""
    if len(yyyymmdd) != 8 or not yyyymmdd.isdigit():
        raise MboPipelineError("date must have YYYYMMDD form")
    try:
        date.fromisoformat(f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:]}")
    except ValueError as exc:
        raise MboPipelineError("invalid trading date") from exc
    if not symbols or len(set(symbols)) != len(symbols) or any(not s for s in symbols):
        raise MboPipelineError("symbols must be a nonempty unique selection")
    if depth < 1 or sample_seconds < 1 or batch_size < 1:
        raise MboPipelineError("depth, sampling, and batch size must be positive")
    root = root.expanduser().resolve()
    output = output.expanduser().resolve()
    repo = Path(__file__).resolve().parents[3]
    raw_root = root / "xnas_pcaps"
    if output == repo or repo in output.parents or output == raw_root or raw_root in output.parents:
        raise MboPipelineError("output must be outside the repository and raw PCAP tree")
    available_paths = _paths_for_date(root, yyyymmdd)
    if not available_paths:
        raise MboPipelineError("no XNAS .pcap.zst inputs found for date")
    if file_limit is not None and file_limit < 1:
        raise MboPipelineError("file_limit must be positive")
    paths = available_paths[:file_limit] if file_limit is not None else available_paths
    date_iso = f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:]}"
    starts, boundary_packets_scanned = _scan_start_markers(paths)
    if not starts:
        raise MboPipelineError("no start-of-messages marker found in bounded capture prefixes")

    pcapmbo, _ = require_pcapmbo()
    _, pq = _arrow_modules()
    output.mkdir(parents=True, exist_ok=True)
    event_dir = output / "mbo_events" / f"date={date_iso}"
    trade_dir = output / "trades" / f"date={date_iso}"
    snapshot_dir = output / "lob_snapshots" / f"date={date_iso}"
    for directory in (event_dir, trade_dir, snapshot_dir):
        directory.mkdir(parents=True, exist_ok=True)
    event_writer = pq.ParquetWriter(
        event_dir / "part-000.parquet", _event_schema(), compression="zstd", use_dictionary=True
    )
    trade_writer = pq.ParquetWriter(
        trade_dir / "part-000.parquet", _trade_schema(), compression="zstd", use_dictionary=True
    )
    snapshot_writer = pq.ParquetWriter(
        snapshot_dir / "part-000.parquet",
        _snapshot_schema(),
        compression="zstd",
        use_dictionary=True,
    )

    all_books: dict[str, MboBook] = {symbol: MboBook(symbol) for symbol in symbols}
    symbol_instrument: dict[str, int] = {}
    starts.sort(key=lambda x: x["capture_ns"])
    next_start_index = 0
    current_session = f"{date_iso}-uninitialized"
    next_grid: dict[str, int] = {}
    last_event_ns: dict[str, int] = {}
    last_recv_ns: dict[str, int] = {}
    last_sequence: dict[str, int] = {}
    counters: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    last_stats: dict[str, Any] = {}
    prior_fault_counts: dict[str, int] = {}
    prior_gap_keys: set[tuple[Any, ...]] = set()
    global_decoder_fault = False
    grouper = MboEventGrouper(pcapmbo.F_LAST)
    event_index = 0
    group_index = 0
    prior_global_recv: int | None = None
    prior_global_event: int | None = None
    first_recv: int | None = None
    last_recv: int | None = None
    start_valid_transport_ids = {s["transport_session"] for s in starts if s["verified"]}

    def invalidate_session(reason: str) -> None:
        for book in all_books.values():
            book.invalidate(reason)

    def transition_for(capture_ns: int) -> None:
        nonlocal next_start_index, current_session
        while (
            next_start_index < len(starts) and starts[next_start_index]["capture_ns"] <= capture_ns
        ):
            start = starts[next_start_index]
            next_start_index += 1
            if not start["verified"]:
                invalidate_session("unverified_start_sequence")
                continue
            current_session = f"{date_iso}-session-{next_start_index:02d}"
            if not global_decoder_fault:
                for book in all_books.values():
                    book.initialize()
            else:
                invalidate_session("prior_unlocalized_decoder_fault")
            symbol_instrument.clear()
            next_grid.clear()
            last_event_ns.clear()
            last_recv_ns.clear()
            last_sequence.clear()
            counters["verified_session_starts"] += 1

    def emit_snapshot(symbol: str, cutoff: int) -> dict[str, Any]:
        instrument = symbol_instrument.get(symbol, 0)
        return all_books[symbol].snapshot(
            depth=depth,
            date=date_iso,
            session_id=current_session,
            instrument_id=instrument,
            cutoff_ns=cutoff,
            last_event_ns=last_event_ns.get(symbol),
            last_recv_ns=last_recv_ns.get(symbol),
            sequence=last_sequence.get(symbol),
        )

    def process_group(
        group: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        nonlocal event_index, group_index, prior_global_recv, prior_global_event
        if not group:
            return [], [], []
        group_index += 1
        sequence = group[0]["sequence"]
        ts_event = group[0]["ts_event_ns"]
        ts_recv = group[0]["ts_recv_ns"]
        if any(row["sequence"] != sequence for row in group):
            raise MboPipelineError("pcapmbo emitted a mixed-sequence F_LAST group")
        if any(row["ts_event_ns"] != ts_event for row in group):
            counters["mixed_event_timestamp_groups"] += 1
        transition_for(ts_recv)
        if prior_global_recv is not None and ts_recv < prior_global_recv:
            invalidate_session("capture_clock_reversal")
            counters["capture_clock_reversals"] += 1
        if prior_global_event is not None and ts_event < prior_global_event:
            invalidate_session("exchange_clock_reversal")
            counters["exchange_clock_reversals"] += 1
        prior_global_recv, prior_global_event = ts_recv, ts_event

        semantics = _semantics(group)
        symbol = group[0]["symbol"]
        instrument_id = group[0]["instrument_id"]
        if symbol not in all_books:
            raise MboPipelineError("pcapmbo returned a symbol outside the requested filter")
        symbol_instrument[symbol] = instrument_id
        if any(row["symbol"] != symbol or row["instrument_id"] != instrument_id for row in group):
            raise MboPipelineError("pcapmbo emitted a mixed-instrument message group")
        book = all_books[symbol]
        step_ns = sample_seconds * 1_000_000_000
        snapshots: list[dict[str, Any]] = []
        for observed_symbol in symbols:
            if observed_symbol not in symbol_instrument:
                continue
            if observed_symbol not in next_grid:
                next_grid[observed_symbol] = ((ts_event + step_ns - 1) // step_ns) * step_ns
            while next_grid[observed_symbol] <= ts_event:
                snapshots.append(emit_snapshot(observed_symbol, next_grid[observed_symbol]))
                counters["snapshots"] += 1
                counters["suitable_snapshots"] += int(snapshots[-1]["observation_suitable"])
                next_grid[observed_symbol] += step_ns

        before = book.reconstruction_valid
        bad_flag = any(row["flags"] & pcapmbo.F_MAYBE_BAD_BOOK for row in group)
        bad_recv = any(row["flags"] & pcapmbo.F_BAD_TS_RECV for row in group)
        if bad_flag:
            book.invalidate("pcapmbo_maybe_bad_book")
            counters["maybe_bad_book_groups"] += 1
        elif bad_recv:
            book.invalidate("pcapmbo_bad_capture_timestamp")
            counters["bad_capture_timestamp_groups"] += 1
        elif not global_decoder_fault:
            for row in group:
                book.apply(row)
                if not book.reconstruction_valid:
                    break
        after = book.reconstruction_valid
        group_id = f"{current_session}:{group_index}"
        event_rows: list[dict[str, Any]] = []
        trade_rows: list[dict[str, Any]] = []
        for record_index, row in enumerate(group):
            event_index += 1
            action_counts[row["action"]] += 1
            valid_price = row["price_1e4"]
            event_rows.append(
                {
                    "date": date_iso,
                    "session_id": current_session,
                    "symbol": symbol,
                    "instrument_id": instrument_id,
                    "event_group_id": group_id,
                    "event_index": event_index,
                    "record_index": record_index,
                    "sequence": sequence,
                    "ts_event_ns": row["ts_event_ns"],
                    "ts_recv_ns": row["ts_recv_ns"],
                    "publisher_id": row["publisher_id"],
                    "channel_id": row["channel_id"],
                    "action": row["action"],
                    "side": row["side"],
                    "price_1e9": row["price_1e9"],
                    "price_1e4": valid_price,
                    "price_scale_compatible": row["price_scale_compatible"],
                    "size": row["size"],
                    "order_id": row["order_id"],
                    "flags": row["flags"],
                    "ts_in_delta": row["ts_in_delta"],
                    "event_semantics": semantics,
                    "event_valid": (
                        not bad_flag and not bad_recv and row["price_scale_compatible"] and after
                    ),
                    "book_valid_before": before,
                    "book_valid_after": after,
                    "validity_reason": book.invalid_reason,
                    "event_source": "pcapmbo-0.1.0",
                }
            )
            if row["action"] == "T":
                trade_rows.append(
                    {
                        "date": date_iso,
                        "session_id": current_session,
                        "symbol": symbol,
                        "instrument_id": instrument_id,
                        "trade_event_id": group_id,
                        "event_index": event_index,
                        "sequence": sequence,
                        "ts_event_ns": row["ts_event_ns"],
                        "ts_recv_ns": row["ts_recv_ns"],
                        "price_1e9": row["price_1e9"],
                        "price_1e4": valid_price,
                        "price_scale_compatible": row["price_scale_compatible"],
                        "size": row["size"],
                        "aggressor_side": row["side"] if row["side"] in ("B", "A") else None,
                        "aggressor_side_known": row["side"] in ("B", "A"),
                        "trade_origin": semantics,
                        "trade_id_available": False,
                        "flags": row["flags"],
                        "book_valid": before,
                    }
                )
        last_event_ns[symbol] = ts_event
        last_recv_ns[symbol] = ts_recv
        last_sequence[symbol] = sequence
        counters["mbo_rows"] += len(group)
        counters["event_groups"] += 1
        return event_rows, trade_rows, snapshots

    start_time = time.monotonic()
    try:
        iterator = read_pcap_batches(paths, symbols=symbols, date=date_iso, batch_size=batch_size)
        for batch, stats in iterator:
            last_stats = stats
            counters["packets_processed"] = int(stats.get("packets", 0))
            counters["messages_processed"] = int(stats.get("messages", 0))
            counters["files_processed"] = int(stats.get("files", 0))
            if batch is None:
                continue
            counters["arrow_batches"] += 1
            current_gaps = {tuple(gap) for gap in stats.get("gaps", [])}
            new_gaps = current_gaps - prior_gap_keys
            prior_gap_keys = current_gaps
            if new_gaps:
                counters["sequence_gap_records"] += len(new_gaps)
                bad_sessions = {
                    gap[0] for gap in new_gaps if gap and gap[0] in start_valid_transport_ids
                }
                if bad_sessions:
                    invalidate_session("pcapmbo_sequence_gap")
            for key in ("malformed_packets", "wrong_length", "oversized", "unknown_orders"):
                current = int(stats.get(key, 0))
                if current > prior_fault_counts.get(key, 0):
                    counters[f"{key}_increments"] += current - prior_fault_counts.get(key, 0)
                    if key in ("malformed_packets", "wrong_length", "oversized"):
                        global_decoder_fault = True
                        invalidate_session(f"pcapmbo_{key}")
                prior_fault_counts[key] = current
            if stats.get("sequence_overflow", 0):
                counters["sequence_overflow_seen"] = int(stats["sequence_overflow"])
            columns = _column_lists(batch)
            rows = [_to_row(batch, columns, index) for index in range(batch.num_rows)]
            event_buffer: list[dict[str, Any]] = []
            trade_buffer: list[dict[str, Any]] = []
            snapshot_buffer: list[dict[str, Any]] = []
            for row in rows:
                if first_recv is None:
                    first_recv = row["ts_recv_ns"]
                last_recv = row["ts_recv_ns"]
                complete_group = grouper.append(row)
                if complete_group is None:
                    continue
                events, trades, snapshots = process_group(complete_group)
                event_buffer.extend(events)
                trade_buffer.extend(trades)
                snapshot_buffer.extend(snapshots)
            counters["mbo_rows_written"] += _write_rows(event_writer, event_buffer, _event_schema())
            counters["trade_rows_written"] += _write_rows(
                trade_writer, trade_buffer, _trade_schema()
            )
            counters["snapshots_written"] += _write_rows(
                snapshot_writer, snapshot_buffer, _snapshot_schema()
            )
            if counters["arrow_batches"] % 20 == 0:
                (output / f"progress-{date_iso}.json").write_text(
                    json.dumps({"date": date_iso, "counts": dict(counters)}, indent=2) + "\n",
                    encoding="utf-8",
                )
        if prior_global_event is not None:
            tail_rows = []
            for symbol in symbols:
                while (
                    symbol in symbol_instrument
                    and next_grid.get(symbol, prior_global_event + 1) <= prior_global_event
                ):
                    tail_rows.append(emit_snapshot(symbol, next_grid[symbol]))
                    counters["snapshots"] += 1
                    counters["suitable_snapshots"] += int(tail_rows[-1]["observation_suitable"])
                    next_grid[symbol] += sample_seconds * 1_000_000_000
            counters["snapshots_written"] += _write_rows(
                snapshot_writer, tail_rows, _snapshot_schema()
            )
    finally:
        event_writer.close()
        trade_writer.close()
        snapshot_writer.close()

    if grouper.pending:
        counters["unterminated_event_groups"] += 1
    stats_sessions = {item[0] for item in last_stats.get("sessions", [])}
    observed_sessions = {start["transport_session"] for start in starts if start["verified"]}
    uninitialized_sessions = stats_sessions - observed_sessions
    counters["transport_sessions"] = len(stats_sessions)
    counters["verified_start_sessions"] = len(observed_sessions & stats_sessions)
    counters["uninitialized_transport_sessions"] = len(uninitialized_sessions)
    counters["end_of_session_markers"] = int(last_stats.get("end_of_session", 0))
    counters["duplicate_packets"] = int(last_stats.get("duplicate_packets", 0))
    counters["partial_duplicate_packets"] = int(last_stats.get("partial_duplicates", 0))
    counters["malformed_packets_total"] = int(last_stats.get("malformed_packets", 0))
    counters["unknown_orders_total"] = int(last_stats.get("unknown_orders", 0))
    counters["oversized_reductions_total"] = int(last_stats.get("oversized", 0))
    counters["sequence_gap_sessions"] = len(last_stats.get("gaps", []))
    counters["reported_trading_dates"] = len(last_stats.get("dates", []))
    counters["source_files_selected"] = len(paths)
    counters["source_files_available"] = len(available_paths)
    counters["source_files_processed"] = int(last_stats.get("files", 0))
    counters["initialization_boundary_scan_packets"] = boundary_packets_scanned
    counters["initialization_markers_found"] = len(starts)
    counters["event_types"] = dict(sorted(action_counts.items()))
    counters["elapsed_seconds"] = round(time.monotonic() - start_time, 3)
    if first_recv is not None:
        counters["first_capture_ns"] = first_recv
    if last_recv is not None:
        counters["last_capture_ns"] = last_recv
    counters["input_complete"] = file_limit is None and counters["source_files_processed"] == len(
        available_paths
    )
    counters["session_initialization_verified"] = counters["verified_start_sessions"] > 0
    counters["date_integrity_clean"] = _date_integrity_is_clean(counters)
    counters["session_coverage_complete"] = (
        counters["input_complete"]
        and counters["session_initialization_verified"]
        and counters["end_of_session_markers"] > 0
        and counters["uninitialized_transport_sessions"] <= 1
    )
    report = {
        "schema_version": "fin556-pcapmbo-v1",
        "backend": "pcapmbo",
        "backend_version": pcapmbo.__version__,
        "date": date_iso,
        "symbols_requested": symbols,
        "depth": depth,
        "sample_seconds": sample_seconds,
        "price_unit": "integer 1e-9 USD; price_1e4 exact only when divisible by 100000",
        "time_unit": (
            "integer UTC Unix-epoch nanoseconds; exchange ts_event and capture ts_recv separate"
        ),
        "input_files": len(paths),
        "input_files_available": len(available_paths),
        "decoder_stats_api": "pcapmbo._MboStream.stats via version-pinned adapter",
        "counts": dict(counters),
        "upstream_stats": last_stats,
        "outputs": {
            "mbo_events": str(event_dir),
            "trades": str(trade_dir),
            "lob_snapshots": str(snapshot_dir),
        },
        "limitations": [
            "Public MBO rows omit raw ITCH administrative messages, match IDs, "
            "and transport session IDs.",
            "Synthetic session IDs use verified raw start-of-messages boundaries and capture time.",
            "Trade IDs and exact P/Q/C source type are unavailable in the selected MBO schema.",
            "F_MAYBE_BAD_BOOK invalidates the affected symbol until a verified O boundary.",
            "Sequence numbers are low 32 bits; event_group_id uses a date-local monotonic index.",
            "Only MBO action T is emitted as a trade; Trade and Fill never mutate the book.",
        ],
    }
    report_path = output / f"validation-{date_iso}.json"
    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            default=lambda value: (
                value.decode("ascii", errors="replace")
                if isinstance(value, bytes)
                else list(value)
                if isinstance(value, tuple)
                else str(value)
            ),
        )
        + "\n",
        encoding="utf-8",
    )
    (output / f"progress-{date_iso}.json").unlink(missing_ok=True)
    return report


def replay_dates(
    root: Path,
    output: Path,
    *,
    dates: list[str] | None = None,
    symbols: list[str] | None = None,
    depth: int = 10,
    sample_seconds: int = 10,
    batch_size: int = 100_000,
    file_limit: int | None = None,
    workers: int = 1,
) -> list[dict[str, Any]]:
    if workers < 1:
        raise MboPipelineError("workers must be positive")
    selected_dates = dates if dates is not None else list(_DEFAULT_DATES)
    selected_symbols = symbols if symbols is not None else list(_DEFAULT_SYMBOLS)
    if not selected_dates or len(set(selected_dates)) != len(selected_dates):
        raise MboPipelineError("dates must be a nonempty unique selection")

    output = output.expanduser().resolve()
    repository = Path(__file__).resolve().parents[3]
    raw_root = root.expanduser().resolve() / "xnas_pcaps"
    if (
        output == repository
        or repository in output.parents
        or output == raw_root
        or raw_root in output.parents
    ):
        raise MboPipelineError("output must be outside the repository and raw PCAP tree")
    output.mkdir(parents=True, exist_ok=True)
    date_outputs = {
        trading_date: output / f"date={trading_date[:4]}-{trading_date[4:6]}-{trading_date[6:]}"
        for trading_date in selected_dates
    }
    existing = [path for path in date_outputs.values() if path.exists()]
    if existing:
        raise MboPipelineError(
            "selected date output directories must be new; choose a fresh output directory"
        )
    pcapmbo, _ = require_pcapmbo()
    jobs = [
        (
            root,
            date_outputs[trading_date],
            trading_date,
            selected_symbols,
            depth,
            sample_seconds,
            batch_size,
            file_limit,
        )
        for trading_date in selected_dates
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as executor:
            futures = [executor.submit(_replay_date_job, job) for job in jobs]
            reports = [future.result() for future in futures]
    else:
        reports = [_replay_date_job(job) for job in jobs]
    manifest_reports = [
        json.loads(report_path.read_text(encoding="utf-8"))
        for report_path in sorted(output.glob("date=*/validation-*.json"))
    ]
    manifest_dates = [item["date"].replace("-", "") for item in manifest_reports]
    manifest = {
        "schema_version": "fin556-pcapmbo-v1",
        "backend": "pcapmbo",
        "backend_version": pcapmbo.__version__,
        "symbols": selected_symbols,
        "dates": manifest_dates,
        "depth": depth,
        "sample_seconds": sample_seconds,
        "time_unit": "UTC Unix-epoch nanoseconds, integer",
        "price_unit": "integer 1e-9 USD; compatibility 1e-4 integer retained when exact",
        "output_datasets": ["mbo_events", "trades", "lob_snapshots"],
        "date_status": [
            {
                "date": item["date"],
                "input_complete": item["counts"]["input_complete"],
                "integrity_clean": item["counts"]["date_integrity_clean"],
                "session_coverage_complete": item["counts"]["session_coverage_complete"],
                "mbo_rows": item["counts"]["mbo_rows_written"],
                "trade_rows": item["counts"]["trade_rows_written"],
                "snapshot_rows": item["counts"]["snapshots_written"],
            }
            for item in manifest_reports
        ],
        "reproduction": (
            "marketmaker build-mbo --root <authorized-data-root> --output "
            "<private-output> --dates "
            + " ".join(manifest_dates)
            + " --symbols "
            + " ".join(selected_symbols)
        ),
        "limitations": [
            "See docs/PART1_HANDOFF.md for event grouping and unsupported raw fields.",
            "A date is model-ready only when validation verifies initialized session coverage.",
        ],
    }
    (output / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return reports


def _replay_date_job(job: tuple[Any, ...]) -> dict[str, Any]:
    root, output, trading_date, symbols, depth, sample_seconds, batch_size, file_limit = job
    report = replay_date(
        Path(root),
        Path(output),
        yyyymmdd=trading_date,
        symbols=symbols,
        depth=depth,
        sample_seconds=sample_seconds,
        batch_size=batch_size,
        file_limit=file_limit,
    )
    (Path(output) / "dataset_manifest.json").write_text(
        json.dumps(_date_manifest(report), indent=2) + "\n", encoding="utf-8"
    )
    return report


def _date_manifest(report: dict[str, Any]) -> dict[str, Any]:
    counts = report["counts"]
    return {
        "schema_version": report["schema_version"],
        "backend": report["backend"],
        "backend_version": report["backend_version"],
        "date": report["date"],
        "symbols": report["symbols_requested"],
        "depth": report["depth"],
        "sample_seconds": report["sample_seconds"],
        "date_status": {
            "input_complete": counts["input_complete"],
            "integrity_clean": counts["date_integrity_clean"],
            "session_coverage_complete": counts["session_coverage_complete"],
            "mbo_rows": counts["mbo_rows_written"],
            "trade_rows": counts["trade_rows_written"],
            "snapshot_rows": counts["snapshots_written"],
        },
        "output_datasets": ["mbo_events", "trades", "lob_snapshots"],
    }

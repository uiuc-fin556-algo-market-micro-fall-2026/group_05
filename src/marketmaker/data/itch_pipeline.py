"""Bounded file-to-events/snapshots/trades pipeline for one XNAS ITCH session."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from marketmaker.data.itch import ItchEvent, decode_itch, decode_mold
from marketmaker.data.itch_book import ItchBook
from marketmaker.data.network import extract_udp
from marketmaker.data.pcap import PcapReader

_EXCHANGE_TIME_KEY = "exchange_time_ns_since_midnight"


class PipelineError(ValueError):
    """Invalid invocation or unsafe output placement."""


def _jsonable(event: ItchEvent) -> dict[str, object]:
    row = asdict(event)
    row["side"] = event.side.value if event.side else None
    return row


def _outside(output: Path, forbidden: Path) -> bool:
    try:
        output.resolve().relative_to(forbidden.resolve())
    except ValueError:
        return True
    return False


def replay_itch(
    root: Path,
    output: Path,
    *,
    session: str,
    symbol: str,
    depth: int = 10,
    sample_ns: int = 10_000_000_000,
    packet_limit: int | None = None,
    expected_first_sequence: int = 1,
) -> dict[str, object]:
    """Replay selected source files and create only user-directed local output.

    Output is rejected inside either the checkout or the source root. The packet
    limit bounds work for smoke checks; a capped run is explicitly incomplete.
    """
    if len(session) != 8 or not session.isdigit():
        raise PipelineError("session must be an eight-digit YYYYMMDD value")
    if not symbol or symbol.strip() != symbol:
        raise PipelineError("symbol must be a nonempty exact ITCH directory symbol")
    if depth < 1 or sample_ns < 1:
        raise PipelineError("depth and sample interval must be positive")
    if packet_limit is not None and packet_limit < 1:
        raise PipelineError("packet_limit must be positive when supplied")
    source_root = Path(root).expanduser().resolve()
    out = Path(output).expanduser().resolve()
    repo_root = Path(__file__).resolve().parents[3]
    if not _outside(out, source_root) or not _outside(out, repo_root):
        raise PipelineError("output must be outside both the data root and repository")
    session_root = source_root / "xnas_pcaps" / session
    files = sorted(
        path for path in session_root.glob("*.pcap*") if path.is_file() and not path.is_symlink()
    )
    if not files:
        raise PipelineError("no XNAS capture files found for this session")
    out.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    books: dict[bytes, ItchBook] = {}
    locates_by_session: dict[bytes, dict[str, int]] = {}
    snapshot_buckets: dict[bytes, int] = {}
    exchange_clock_by_session: dict[bytes, int] = {}
    last_exchange_ns: int | None = None
    last_mold: dict[bytes, int] = {}
    ended_sessions: set[bytes] = set()
    itch_ended_sessions: set[bytes] = set()
    start = time.monotonic()
    stopped_at_limit = False
    tape: list[dict[str, object]] = []
    with (
        (out / "events.jsonl").open("w", encoding="utf-8") as event_file,
        (out / "snapshots.jsonl").open("w", encoding="utf-8") as snapshot_file,
    ):
        for file_path in files:
            with PcapReader(file_path) as reader:
                assert reader.metadata is not None
                if reader.metadata.link_type != 1:
                    counts["unsupported_link_type_packets"] += 1
                    continue
                for packet in reader:
                    counts["packets"] += 1
                    if packet_limit is not None and counts["packets"] > packet_limit:
                        stopped_at_limit = True
                        break
                    datagram = extract_udp(packet.data, reader.metadata.link_type)
                    if datagram is None:
                        continue
                    counts["udp_datagrams"] += 1
                    try:
                        mold = decode_mold(datagram.payload)
                    except ValueError:
                        counts["non_mold_or_malformed_datagrams"] += 1
                        continue
                    book = books.setdefault(mold.session, ItchBook(expected_first_sequence))
                    locate_by_symbol = locates_by_session.setdefault(mold.session, {})
                    transport_session = mold.session.decode("ascii", errors="replace")
                    counts["mold_packets"] += 1
                    if mold.heartbeat:
                        counts["mold_heartbeats"] += 1
                    if mold.end_of_session:
                        counts["mold_end_of_session"] += 1
                        ended_sessions.add(mold.session)
                    elif mold.session in ended_sessions and mold.messages:
                        counts["messages_after_mold_end"] += len(mold.messages)
                        book.valid = False
                        continue
                    previous = last_mold.get(mold.session)
                    if previous is not None:
                        expected = previous + 1
                        if mold.first_sequence > expected:
                            book.valid = False
                            counts["sequence_gaps"] += mold.first_sequence - expected
                        elif mold.first_sequence <= previous:
                            counts["duplicate_or_reversed_packets"] += 1
                            book.valid = False
                            continue
                    last_snapshot_bucket = snapshot_buckets.get(mold.session)
                    last_mold[mold.session] = mold.first_sequence + len(mold.messages) - 1
                    for offset, message in enumerate(mold.messages):
                        counts["itch_messages"] += 1
                        sequence = mold.first_sequence + offset
                        try:
                            event = decode_itch(message, sequence)
                        except (ValueError, IndexError):
                            counts["malformed_itch_messages"] += 1
                            book.valid = False
                            continue
                        counts[f"itch_{event.message_type}"] += 1
                        if event.message_type == "S" and event.system_event:
                            counts[f"system_event_{event.system_event}"] += 1
                            if event.system_event == "C":
                                itch_ended_sessions.add(mold.session)
                        normalized = _jsonable(event)
                        normalized["transport_session"] = transport_session
                        normalized["capture_time_ns"] = packet.capture_ns
                        if event.message_type == "R" and event.symbol:
                            locate_by_symbol[event.symbol] = event.locate or 0
                        if event.exchange_time_ns is not None:
                            last_exchange_ns = event.exchange_time_ns
                        selected_locate = locate_by_symbol.get(symbol)
                        if (
                            event.message_type in ("E", "C", "P")
                            and selected_locate is not None
                            and event.locate == selected_locate
                        ):
                            price = event.price_1e4
                            order = book.orders.get(event.order_id or -1)
                            trade_order_valid = event.message_type == "P" or (
                                order is not None
                                and event.quantity is not None
                                and 0 < event.quantity <= order.remaining
                            )
                            if event.message_type in ("E", "C") and order is not None:
                                price = (
                                    event.price_1e4 if event.price_1e4 is not None else order.price
                                )
                            if event.message_type == "P":
                                counts["non_display_trade_messages"] += 1
                            tape.append(
                                {
                                    "kind": "trade",
                                    "message_type": event.message_type,
                                    "sequence": sequence,
                                    _EXCHANGE_TIME_KEY: event.exchange_time_ns,
                                    "capture_time_ns": packet.capture_ns,
                                    "transport_session": transport_session,
                                    "locate": event.locate,
                                    "trade_id": event.match_id,
                                    "order_id": event.order_id
                                    if event.message_type == "P"
                                    else None,
                                    "price_1e4": price,
                                    "quantity": event.quantity,
                                    "aggressor_side": None,
                                    "book_valid_before_event": book.valid,
                                    "referenced_order_valid": trade_order_valid,
                                }
                            )
                            counts["trade_rows"] += 1
                        elif (
                            event.message_type == "B"
                            and selected_locate is not None
                            and event.locate == selected_locate
                        ):
                            counts["trade_breaks"] += 1
                            tape.append(
                                {
                                    "kind": "correction",
                                    "message_type": "B",
                                    "sequence": sequence,
                                    "exchange_time_ns_since_midnight": event.exchange_time_ns,
                                    "capture_time_ns": packet.capture_ns,
                                    "transport_session": transport_session,
                                    "trade_id": event.broken_match_id,
                                    "book_valid_before_event": book.valid,
                                }
                            )
                        invalid_events_before = book.invalid_events
                        book.apply(event)
                        if event.exchange_time_ns is not None:
                            previous_clock = exchange_clock_by_session.get(mold.session)
                            if (
                                previous_clock is not None
                                and event.exchange_time_ns < previous_clock
                                and not (event.message_type == "S" and event.system_event == "O")
                            ):
                                counts["exchange_clock_reversals"] += 1
                                book.valid = False
                            exchange_clock_by_session[mold.session] = event.exchange_time_ns
                        normalized["event_valid"] = book.invalid_events == invalid_events_before
                        normalized["book_valid_after_event"] = book.valid
                        event_file.write(json.dumps(normalized, separators=(",", ":")) + "\n")
                        if event.message_type == "Q":
                            counts["cross_trade_messages"] += 1
                        if event.exchange_time_ns is not None and event.locate is not None:
                            if event.exchange_time_ns >= 0:
                                bucket = event.exchange_time_ns // sample_ns
                                locate = locate_by_symbol.get(symbol)
                                if (
                                    locate is not None
                                    and locate == event.locate
                                    and bucket != last_snapshot_bucket
                                ):
                                    row = book.snapshot(locate, depth=depth)
                                    row.update(
                                        {
                                            "session": session,
                                            "symbol": symbol,
                                            _EXCHANGE_TIME_KEY: event.exchange_time_ns,
                                            "capture_time_ns": packet.capture_ns,
                                            "sample_interval_ns": sample_ns,
                                            "transport_session": transport_session,
                                        }
                                    )
                                    snapshot_file.write(
                                        json.dumps(row, separators=(",", ":")) + "\n"
                                    )
                                    counts["snapshots"] += 1
                                    counts["valid_snapshots"] += int(bool(row["valid"]))
                                    snapshot_buckets[mold.session] = bucket
                                    last_snapshot_bucket = bucket
                    if packet_limit is not None and counts["packets"] >= packet_limit:
                        stopped_at_limit = True
                        break
            if stopped_at_limit:
                break
    tape.sort(key=lambda row: (int(row.get("capture_time_ns", 0)), int(row["sequence"])))
    with (out / "trades.jsonl").open("w", encoding="utf-8") as trade_file:
        for trade in tape:
            trade_file.write(json.dumps(trade, separators=(",", ":")) + "\n")
    summary: dict[str, object] = {
        "format": "marketmaker-itch-replay-v1",
        "source": "XNAS TotalView-ITCH 5.0 candidate",
        "session": session,
        "symbol": symbol,
        "complete_input": not stopped_at_limit,
        "complete_session": (
            not stopped_at_limit
            and bool(books)
            and counts.get("messages_after_mold_end", 0) == 0
            and all(session_id in ended_sessions for session_id in books)
            and all(session_id in itch_ended_sessions for session_id in books)
        ),
        "packets_limit": packet_limit,
        "packets_processed": counts["packets"],
        "messages_processed": counts["itch_messages"],
        "message_types": {k[5:]: v for k, v in sorted(counts.items()) if k.startswith("itch_")},
        "counts": dict(sorted(counts.items())),
        "sequence_gap_messages": sum(book.sequence_gaps for book in books.values()),
        "book_valid_at_end": bool(books) and all(book.valid for book in books.values()),
        "mold_sessions_ended": counts.get("mold_end_of_session", 0),
        "system_events": {
            key.removeprefix("system_event_"): value
            for key, value in sorted(counts.items())
            if key.startswith("system_event_")
        },
        "book_order_count_at_end": sum(len(book.orders) for book in books.values()),
        "unknown_order_references": sum(book.unknown_references for book in books.values()),
        "invalid_book_events": sum(book.invalid_events for book in books.values()),
        "duplicate_or_reversed_messages": sum(
            book.duplicate_or_reversed for book in books.values()
        ),
        "last_exchange_time_ns_since_midnight": last_exchange_ns,
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "limitations": [
            "Capture timestamp is distinct from ITCH nanoseconds since midnight.",
            "Aggressor side is unknown; ITCH order side is not copied into that field.",
            "Trade breaks are emitted as correction rows referencing the match ID.",
            "Cross trades are counted but excluded from continuous trade tape.",
            "An uninitialized or gap-invalidated book never yields valid snapshots.",
        ],
    }
    (out / "validation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary

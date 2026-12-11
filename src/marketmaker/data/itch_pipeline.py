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


def _action(message_type: str) -> str:
    return {
        "A": "add",
        "F": "add",
        "E": "execution",
        "C": "execution",
        "X": "cancel",
        "D": "delete",
        "U": "replace",
        "P": "non_displayed_trade",
        "Q": "cross_trade",
        "B": "trade_break",
        "R": "directory",
        "S": "system",
    }.get(message_type, "other")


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
    next_snapshot_ns: dict[bytes, int] = {}
    exchange_clock_by_session: dict[bytes, int] = {}
    last_capture_by_session: dict[bytes, int] = {}
    last_exchange_ns: int | None = None
    first_capture_ns: int | None = None
    last_capture_ns: int | None = None
    previous_capture_ns: int | None = None
    last_mold: dict[bytes, int] = {}
    recent_messages: dict[bytes, dict[int, bytes]] = {}
    ended_sessions: set[bytes] = set()
    itch_ended_sessions: set[bytes] = set()
    start = time.monotonic()
    stopped_at_limit = False
    files_processed = 0
    with (
        (out / "events.jsonl").open("w", encoding="utf-8") as event_file,
        (out / "snapshots.jsonl").open("w", encoding="utf-8") as snapshot_file,
        (out / "trades.jsonl").open("w", encoding="utf-8") as trade_file,
    ):
        for file_path in files:
            files_processed += 1
            with PcapReader(file_path) as reader:
                assert reader.metadata is not None
                if reader.metadata.link_type != 1:
                    counts["unsupported_link_type_packets"] += 1
                    continue
                for packet in reader:
                    counts["packets"] += 1
                    if first_capture_ns is None:
                        first_capture_ns = packet.capture_ns
                    if previous_capture_ns is not None and packet.capture_ns < previous_capture_ns:
                        counts["capture_clock_reversals"] += 1
                    previous_capture_ns = packet.capture_ns
                    last_capture_ns = packet.capture_ns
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
                        book.invalidate("messages_after_end_of_session")
                        continue
                    if not mold.messages:
                        # Heartbeats and end markers carry no ITCH sequence range.
                        continue
                    first_offset = 0
                    previous = last_mold.get(mold.session)
                    if previous is not None:
                        expected = previous + 1
                        if mold.first_sequence > expected:
                            book.invalidate("sequence_gap")
                            counts["sequence_gaps"] += mold.first_sequence - expected
                        elif mold.first_sequence <= previous:
                            overlap = min(previous - mold.first_sequence + 1, len(mold.messages))
                            known = recent_messages.setdefault(mold.session, {})
                            identical = all(
                                known.get(mold.first_sequence + offset) == message
                                for offset, message in enumerate(mold.messages[:overlap])
                            )
                            if not identical:
                                counts["out_of_order_or_conflicting_packets"] += 1
                                book.invalidate("conflicting_or_out_of_order_packet")
                                continue
                            first_offset = overlap
                            if first_offset == len(mold.messages):
                                counts["duplicate_packets"] += 1
                                continue
                            counts["partial_duplicate_messages"] += overlap
                    last_mold[mold.session] = mold.first_sequence + len(mold.messages) - 1
                    known = recent_messages.setdefault(mold.session, {})
                    for offset, message in enumerate(mold.messages):
                        known[mold.first_sequence + offset] = message
                    # Amortize trimming; pruning on every packet after 10k entries
                    # turns duplicate detection into quadratic work on long captures.
                    if len(known) > 20_000:
                        cutoff = last_mold[mold.session] - 10_000
                        recent_messages[mold.session] = {
                            sequence: message
                            for sequence, message in known.items()
                            if sequence > cutoff
                        }
                    for offset, message in enumerate(mold.messages):
                        if offset < first_offset:
                            continue
                        counts["itch_messages"] += 1
                        sequence = mold.first_sequence + offset
                        try:
                            event = decode_itch(message, sequence)
                        except (ValueError, IndexError):
                            counts["malformed_itch_messages"] += 1
                            book.invalidate("malformed_itch_message")
                            continue
                        counts[f"itch_{event.message_type}"] += 1
                        if event.message_type == "S" and event.system_event:
                            counts[f"system_event_{event.system_event}"] += 1
                            if event.system_event == "C":
                                itch_ended_sessions.add(mold.session)
                        normalized = _jsonable(event)
                        normalized["transport_session"] = transport_session
                        normalized["session"] = session
                        normalized["instrument_id"] = event.locate
                        normalized["symbol"] = (
                            symbol if event.locate == locate_by_symbol.get(symbol) else None
                        )
                        normalized["record_index"] = 0
                        normalized["event_group_id"] = f"{transport_session}:{sequence}"
                        normalized["action"] = _action(event.message_type)
                        normalized["event_source"] = "python_itch"
                        normalized["capture_time_ns"] = packet.capture_ns
                        if event.message_type == "R" and event.symbol:
                            locate_by_symbol[event.symbol] = event.locate or 0
                        if event.exchange_time_ns is not None:
                            last_exchange_ns = event.exchange_time_ns
                            next_grid = next_snapshot_ns.get(mold.session)
                            if next_grid is None:
                                next_grid = (event.exchange_time_ns // sample_ns + 1) * sample_ns
                                next_snapshot_ns[mold.session] = next_grid
                            locate = locate_by_symbol.get(symbol)
                            if locate is not None:
                                while next_grid <= event.exchange_time_ns:
                                    row = book.snapshot(locate, depth=depth)
                                    row.update(
                                        {
                                            "session": session,
                                            "symbol": symbol,
                                            "observation_time_ns_since_midnight": next_grid,
                                            _EXCHANGE_TIME_KEY: next_grid,
                                            "sampling_clock": "exchange_time",
                                            "last_applied_message_sequence": book.last_sequence,
                                            "capture_time_cutoff_ns": last_capture_by_session.get(
                                                mold.session
                                            ),
                                            "capture_time_ns": last_capture_by_session.get(
                                                mold.session
                                            ),
                                            "last_applied_exchange_time_ns": (
                                                exchange_clock_by_session.get(mold.session)
                                            ),
                                            "staleness_ns": (
                                                next_grid - exchange_clock_by_session[mold.session]
                                                if mold.session in exchange_clock_by_session
                                                else None
                                            ),
                                            "sample_interval_ns": sample_ns,
                                            "transport_session": transport_session,
                                        }
                                    )
                                    snapshot_file.write(
                                        json.dumps(row, separators=(",", ":")) + "\n"
                                    )
                                    counts["snapshots"] += 1
                                    counts["valid_snapshots"] += int(bool(row["valid"]))
                                    next_grid += sample_ns
                                next_snapshot_ns[mold.session] = next_grid
                        selected_locate = locate_by_symbol.get(symbol)
                        if (
                            event.message_type in ("E", "C", "P")
                            and selected_locate is not None
                            and event.locate == selected_locate
                        ):
                            order = book.get_order(event.locate, event.order_id)
                            trade_order_valid = event.message_type == "P" or (
                                order is not None
                                and event.quantity is not None
                                and 0 < event.quantity <= order.remaining
                            )
                            if event.message_type == "E":
                                price = order.price if order is not None else None
                                price_source = (
                                    "inferred_from_resting_order"
                                    if order is not None
                                    else "unavailable"
                                )
                            else:
                                price = event.price_1e4
                                price_source = "observed" if price is not None else "unavailable"
                            if event.message_type == "P":
                                counts["non_display_trade_messages"] += 1
                            if event.message_type == "C" and event.printable is False:
                                counts["nonprintable_execution_messages"] += 1
                            else:
                                resting_side = (
                                    order.side.value
                                    if order is not None and event.message_type in ("E", "C")
                                    else None
                                )
                                aggressor_side = (
                                    ("S" if resting_side == "B" else "B")
                                    if resting_side is not None
                                    else None
                                )
                                trade_file.write(
                                    json.dumps(
                                        {
                                            "kind": "trade",
                                            "trade_class": (
                                                "non_displayed"
                                                if event.message_type == "P"
                                                else "displayed_execution"
                                            ),
                                            "message_type": event.message_type,
                                            "session": session,
                                            "transport_session": transport_session,
                                            "instrument_id": event.locate,
                                            "symbol": symbol,
                                            "sequence": sequence,
                                            "record_index": 0,
                                            "event_group_id": f"{transport_session}:{sequence}",
                                            _EXCHANGE_TIME_KEY: event.exchange_time_ns,
                                            "capture_time_ns": packet.capture_ns,
                                            "trade_id": event.match_id,
                                            "order_id": event.order_id
                                            if event.message_type == "P"
                                            else None,
                                            "resting_side": resting_side,
                                            "resting_side_provenance": (
                                                "inferred_from_order_book"
                                                if resting_side is not None
                                                else "unavailable"
                                            ),
                                            "aggressor_side": aggressor_side,
                                            "aggressor_side_provenance": (
                                                "inferred_opposite_resting_side"
                                                if aggressor_side is not None
                                                else "unknown"
                                            ),
                                            "price_1e4": price,
                                            "price_provenance": price_source,
                                            "quantity": event.quantity,
                                            "printable": event.printable,
                                            "book_valid_before_event": book.valid,
                                            "referenced_order_valid": trade_order_valid,
                                        },
                                        separators=(",", ":"),
                                    )
                                    + "\n"
                                )
                                counts["trade_rows"] += 1
                        elif (
                            event.message_type == "B"
                            and selected_locate is not None
                            and event.locate == selected_locate
                        ):
                            counts["trade_breaks"] += 1
                            trade_file.write(
                                json.dumps(
                                    {
                                        "kind": "correction",
                                        "message_type": "B",
                                        "session": session,
                                        "sequence": sequence,
                                        "record_index": 0,
                                        "event_group_id": f"{transport_session}:{sequence}",
                                        "instrument_id": event.locate,
                                        "symbol": symbol,
                                        "exchange_time_ns_since_midnight": event.exchange_time_ns,
                                        "capture_time_ns": packet.capture_ns,
                                        "transport_session": transport_session,
                                        "trade_id": event.broken_match_id,
                                        "book_valid_before_event": book.valid,
                                    },
                                    separators=(",", ":"),
                                )
                                + "\n"
                            )
                        elif (
                            event.message_type == "Q"
                            and selected_locate is not None
                            and event.locate == selected_locate
                        ):
                            trade_file.write(
                                json.dumps(
                                    {
                                        "kind": "auction",
                                        "trade_class": "cross",
                                        "message_type": "Q",
                                        "session": session,
                                        "transport_session": transport_session,
                                        "instrument_id": event.locate,
                                        "symbol": symbol,
                                        "sequence": sequence,
                                        "record_index": 0,
                                        "event_group_id": f"{transport_session}:{sequence}",
                                        _EXCHANGE_TIME_KEY: event.exchange_time_ns,
                                        "capture_time_ns": packet.capture_ns,
                                        "trade_id": event.match_id,
                                        "price_1e4": event.price_1e4,
                                        "quantity": event.quantity,
                                        "cross_type": event.cross_type,
                                        "aggressor_side": None,
                                        "book_valid_before_event": book.valid,
                                        "volume_included_as_continuous_trade": False,
                                    },
                                    separators=(",", ":"),
                                )
                                + "\n"
                            )
                            counts["auction_rows"] += 1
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
                                book.invalidate("exchange_clock_reversal")
                            exchange_clock_by_session[mold.session] = event.exchange_time_ns
                        normalized["event_valid"] = book.invalid_events == invalid_events_before
                        normalized["book_valid_after_event"] = book.valid
                        if event.locate is None or event.locate == locate_by_symbol.get(symbol):
                            event_file.write(json.dumps(normalized, separators=(",", ":")) + "\n")
                            counts["normalized_event_rows_written"] += 1
                        else:
                            counts["normalized_event_rows_filtered"] += 1
                        if event.message_type == "Q":
                            counts["cross_trade_messages"] += 1
                        if event.exchange_time_ns is not None:
                            last_capture_by_session[mold.session] = packet.capture_ns
                    if packet_limit is not None and counts["packets"] >= packet_limit:
                        stopped_at_limit = True
                        break
            if stopped_at_limit:
                break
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
        "book_invalid_reasons": sorted(
            {reason for book in books.values() for reason in book.invalid_reasons}
        ),
        "duplicate_or_reversed_messages": sum(
            book.duplicate_or_reversed for book in books.values()
        ),
        "last_exchange_time_ns_since_midnight": last_exchange_ns,
        "first_capture_time_ns": first_capture_ns,
        "last_capture_time_ns": last_capture_ns,
        "capture_clock_order_valid": counts.get("capture_clock_reversals", 0) == 0,
        "source_files_processed": files_processed,
        "source_files_available": len(files),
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

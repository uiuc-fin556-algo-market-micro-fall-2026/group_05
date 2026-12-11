from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from marketmaker.cli import main
from marketmaker.data.itch import DecodeError, decode_itch, decode_mold
from marketmaker.data.itch_book import ItchBook
from marketmaker.data.network import extract_udp


def message(kind: str, length: int) -> bytearray:
    data = bytearray(length)
    data[0] = ord(kind)
    return data


def assert_aggregates_match_orders(book: ItchBook) -> None:
    bids: dict[int, dict[int, int]] = {}
    asks: dict[int, dict[int, int]] = {}
    for order in book.orders.values():
        levels = bids if order.side.value == "B" else asks
        by_price = levels.setdefault(order.locate, {})
        by_price[order.price] = by_price.get(order.price, 0) + order.remaining
    assert book.bid_levels == bids
    assert book.ask_levels == asks


def test_mold_framing_and_sequence() -> None:
    packet = b"0123456789" + struct.pack("!QH", 41, 2)
    packet += struct.pack("!H", 2) + b"AB" + struct.pack("!H", 1) + b"C"
    parsed = decode_mold(packet)
    assert parsed.session == b"0123456789"
    assert parsed.first_sequence == 41
    assert parsed.messages == (b"AB", b"C")
    with pytest.raises(DecodeError):
        decode_mold(packet + b"x")


def test_mold_heartbeat_and_end_of_session_controls() -> None:
    heartbeat = decode_mold(b"0123456789" + struct.pack("!QH", 99, 0))
    end = decode_mold(b"0123456789" + struct.pack("!QH", 99, 0xFFFF))
    assert heartbeat.heartbeat and heartbeat.messages == ()
    assert end.end_of_session and end.messages == ()
    with pytest.raises(DecodeError):
        decode_mold(b"0123456789" + struct.pack("!QH", 99, 0xFFFF) + b"x")


@pytest.mark.parametrize(("flag", "expected"), [("Y", True), ("N", False)])
def test_execute_with_price_preserves_printable_flag(flag: str, expected: bool) -> None:
    data = message("C", 36)
    data[1:3] = (4).to_bytes(2, "big")
    data[11:19] = (123).to_bytes(8, "big")
    data[19:23] = (7).to_bytes(4, "big")
    data[23:31] = (456).to_bytes(8, "big")
    data[31] = ord(flag)
    data[32:36] = (10125).to_bytes(4, "big")
    event = decode_itch(bytes(data), 9)
    assert event.printable is expected
    assert event.price_1e4 == 10125
    with pytest.raises(DecodeError, match="printable flag"):
        malformed = bytearray(data)
        malformed[31] = ord("?")
        decode_itch(bytes(malformed), 9)


def test_cross_trade_decodes_documented_field_offsets() -> None:
    data = message("Q", 40)
    data[1:3] = (7).to_bytes(2, "big")
    data[11:19] = (900_000).to_bytes(8, "big")
    data[19:27] = b"ABC     "
    data[27:31] = (12345).to_bytes(4, "big")
    data[31:39] = (987654).to_bytes(8, "big")
    data[39] = ord("O")
    event = decode_itch(bytes(data), 10)
    assert event.quantity == 900_000
    assert event.symbol == "ABC"
    assert event.price_1e4 == 12345
    assert event.match_id == 987654
    assert event.cross_type == "O"


def test_itch_execution_price_and_match_offsets() -> None:
    data = message("C", 36)
    data[1:3] = (9).to_bytes(2, "big")
    data[5:11] = (123).to_bytes(6, "big")
    data[11:19] = (1001).to_bytes(8, "big")
    data[19:23] = (4).to_bytes(4, "big")
    data[23:31] = (2001).to_bytes(8, "big")
    data[31] = ord("Y")
    data[32:36] = (1234500).to_bytes(4, "big")
    event = decode_itch(bytes(data), 77)
    assert (event.locate, event.order_id, event.quantity) == (9, 1001, 4)
    assert (event.match_id, event.price_1e4) == (2001, 1234500)
    assert event.exchange_time_ns == 123


def test_book_requires_explicit_session_start_and_validates_order_lifecycle() -> None:
    book = ItchBook(expected_first_sequence=5)
    start = message("S", 12)
    start[11] = ord("O")
    book.apply(decode_itch(bytes(start), 5))
    assert book.valid

    for seq, side, price, order_id in ((6, "B", 10000, 1), (7, "S", 10100, 2)):
        data = message("A", 36)
        data[1:3] = (3).to_bytes(2, "big")
        data[5:11] = (seq * 10).to_bytes(6, "big")
        data[11:19] = order_id.to_bytes(8, "big")
        data[19] = ord(side)
        data[20:24] = (5).to_bytes(4, "big")
        data[32:36] = price.to_bytes(4, "big")
        book.apply(decode_itch(bytes(data), seq))
    assert book.snapshot(3)["valid"] is True

    execution = message("E", 31)
    execution[1:3] = (3).to_bytes(2, "big")
    execution[5:11] = (80).to_bytes(6, "big")
    execution[11:19] = (1).to_bytes(8, "big")
    execution[19:23] = (2).to_bytes(4, "big")
    book.apply(decode_itch(bytes(execution), 8))
    assert book.get_order(3, 1).remaining == 3
    assert book.snapshot(3)["bids"] == [[10000, 3]]

    book.apply(decode_itch(bytes(execution), 10))
    assert not book.valid
    assert book.sequence_gaps == 1


def test_unknown_order_invalidates_book_and_unknown_type_preserves_sequence() -> None:
    book = ItchBook(expected_first_sequence=1)
    start = message("S", 12)
    start[11] = ord("O")
    book.apply(decode_itch(bytes(start), 1))
    unknown = decode_itch(b"?opaque", 2)
    assert unknown.message_type == "?"
    book.apply(unknown)
    delete = message("D", 19)
    delete[1:3] = (1).to_bytes(2, "big")
    delete[11:19] = (999).to_bytes(8, "big")
    book.apply(decode_itch(bytes(delete), 3))
    assert book.unknown_references == 1
    assert not book.valid


def test_later_start_event_cannot_reinitialize_after_sequence_gap() -> None:
    book = ItchBook(expected_first_sequence=1)
    start = message("S", 12)
    start[11] = ord("O")
    book.apply(decode_itch(bytes(start), 1))
    book.apply(decode_itch(b"?opaque", 3))
    book.apply(decode_itch(bytes(start), 1))
    assert book.sequence_gaps == 1
    assert not book.valid


def test_order_references_are_scoped_to_instrument() -> None:
    book = ItchBook(expected_first_sequence=1)
    start = message("S", 12)
    start[11] = ord("O")
    book.apply(decode_itch(bytes(start), 1))
    for sequence, locate, side, price in (
        (2, 10, "B", 10000),
        (3, 11, "S", 10100),
    ):
        add = message("A", 36)
        add[1:3] = locate.to_bytes(2, "big")
        add[11:19] = (99).to_bytes(8, "big")
        add[19] = ord(side)
        add[20:24] = (5).to_bytes(4, "big")
        add[32:36] = price.to_bytes(4, "big")
        book.apply(decode_itch(bytes(add), sequence))

    assert book.valid
    assert book.get_order(10, 99).price == 10000
    assert book.get_order(11, 99).price == 10100
    assert book.snapshot(10)["bids"] == [[10000, 5]]
    assert book.snapshot(11)["asks"] == [[10100, 5]]
    assert_aggregates_match_orders(book)


def test_incremental_levels_aggregate_multiple_orders_at_one_price() -> None:
    book = ItchBook(expected_first_sequence=1)
    start = message("S", 12)
    start[11] = ord("O")
    book.apply(decode_itch(bytes(start), 1))
    for sequence, order_id, quantity in ((2, 1, 5), (3, 2, 3)):
        add = message("A", 36)
        add[1:3] = (7).to_bytes(2, "big")
        add[11:19] = order_id.to_bytes(8, "big")
        add[19] = ord("B")
        add[20:24] = quantity.to_bytes(4, "big")
        add[32:36] = (10000).to_bytes(4, "big")
        book.apply(decode_itch(bytes(add), sequence))
    assert book.snapshot(7)["bids"] == [[10000, 8]]

    cancel = message("X", 23)
    cancel[1:3] = (7).to_bytes(2, "big")
    cancel[11:19] = (1).to_bytes(8, "big")
    cancel[19:23] = (2).to_bytes(4, "big")
    book.apply(decode_itch(bytes(cancel), 4))
    delete = message("D", 19)
    delete[1:3] = (7).to_bytes(2, "big")
    delete[11:19] = (2).to_bytes(8, "big")
    book.apply(decode_itch(bytes(delete), 5))

    assert book.snapshot(7)["bids"] == [[10000, 3]]
    assert_aggregates_match_orders(book)


def test_snapshot_separates_reconstruction_integrity_from_market_state() -> None:
    book = ItchBook(expected_first_sequence=1)
    start = message("S", 12)
    start[11] = ord("O")
    book.apply(decode_itch(bytes(start), 1))
    empty = book.snapshot(7)
    assert empty["reconstruction_valid"] is True
    assert empty["market_state"] == "empty"
    assert empty["valid"] is False

    for sequence, side, price, order_id in (
        (2, "B", 10000, 1),
        (3, "S", 10000, 2),
    ):
        add = message("A", 36)
        add[1:3] = (7).to_bytes(2, "big")
        add[11:19] = order_id.to_bytes(8, "big")
        add[19] = ord(side)
        add[20:24] = (5).to_bytes(4, "big")
        add[32:36] = price.to_bytes(4, "big")
        book.apply(decode_itch(bytes(add), sequence))
    locked = book.snapshot(7)
    assert locked["reconstruction_valid"] is True
    assert locked["market_state"] == "locked"
    assert locked["valid"] is False

    crossed_add = message("A", 36)
    crossed_add[1:3] = (7).to_bytes(2, "big")
    crossed_add[11:19] = (3).to_bytes(8, "big")
    crossed_add[19] = ord("S")
    crossed_add[20:24] = (2).to_bytes(4, "big")
    crossed_add[32:36] = (9999).to_bytes(4, "big")
    book.apply(decode_itch(bytes(crossed_add), 4))
    crossed = book.snapshot(7)
    assert crossed["reconstruction_valid"] is True
    assert crossed["market_state"] == "crossed"
    assert crossed["valid"] is False


def test_replace_cancel_delete_and_trade_break_fields() -> None:
    book = ItchBook(expected_first_sequence=1)
    start = message("S", 12)
    start[11] = ord("O")
    book.apply(decode_itch(bytes(start), 1))
    add = message("A", 36)
    add[1:3] = (2).to_bytes(2, "big")
    add[11:19] = (40).to_bytes(8, "big")
    add[19] = ord("S")
    add[20:24] = (8).to_bytes(4, "big")
    add[32:36] = (10000).to_bytes(4, "big")
    book.apply(decode_itch(bytes(add), 2))

    replace = message("U", 35)
    replace[1:3] = (2).to_bytes(2, "big")
    replace[11:19] = (40).to_bytes(8, "big")
    replace[19:27] = (41).to_bytes(8, "big")
    replace[27:31] = (6).to_bytes(4, "big")
    replace[31:35] = (10100).to_bytes(4, "big")
    book.apply(decode_itch(bytes(replace), 3))
    assert_aggregates_match_orders(book)
    assert book.get_order(2, 40) is None
    assert book.get_order(2, 41).remaining == 6
    assert book.get_order(2, 41).price == 10100

    cancel = message("X", 23)
    cancel[1:3] = (2).to_bytes(2, "big")
    cancel[11:19] = (41).to_bytes(8, "big")
    cancel[19:23] = (2).to_bytes(4, "big")
    book.apply(decode_itch(bytes(cancel), 4))
    assert book.get_order(2, 41).remaining == 4
    assert_aggregates_match_orders(book)
    delete = message("D", 19)
    delete[1:3] = (2).to_bytes(2, "big")
    delete[11:19] = (41).to_bytes(8, "big")
    book.apply(decode_itch(bytes(delete), 5))
    assert book.get_order(2, 41) is None
    assert_aggregates_match_orders(book)

    broken = message("B", 19)
    broken[1:3] = (2).to_bytes(2, "big")
    broken[5:11] = (55).to_bytes(6, "big")
    broken[11:19] = (1234).to_bytes(8, "big")
    event = decode_itch(bytes(broken), 6)
    assert event.locate == 2
    assert event.broken_match_id == 1234


def test_ethernet_vlan_ipv4_udp_extraction() -> None:
    payload = b"market"
    udp = struct.pack("!HHHH", 10, 20, 8 + len(payload), 0) + payload
    ip = bytearray(20)
    ip[0] = 0x45
    ip[2:4] = (20 + len(udp)).to_bytes(2, "big")
    ip[9] = 17
    ip[12:16] = bytes((192, 0, 2, 1))
    ip[16:20] = bytes((239, 1, 2, 3))
    vlan = b"\x00" * 12 + b"\x81\x00\x00\x01\x08\x00" + bytes(ip) + udp
    result = extract_udp(vlan, 1)
    assert result is not None
    assert result.payload == payload
    assert result.destination == "239.1.2.3"
    assert extract_udp(vlan, 101) is None


def _wire_packet(session: bytes, sequence: int, message_bytes: bytes) -> bytes:
    return _wire_packet_batch(session, sequence, [message_bytes])


def _wire_packet_batch(session: bytes, sequence: int, messages: list[bytes]) -> bytes:
    mold = session + struct.pack("!QH", sequence, len(messages))
    for message_bytes in messages:
        mold += struct.pack("!H", len(message_bytes)) + message_bytes
    udp = struct.pack("!HHHH", 100, 200, 8 + len(mold), 0) + mold
    ip = bytearray(20)
    ip[0] = 0x45
    ip[2:4] = (20 + len(udp)).to_bytes(2, "big")
    ip[9] = 17
    ip[12:16] = bytes((192, 0, 2, 1))
    ip[16:20] = bytes((239, 1, 2, 3))
    return b"\x00" * 12 + b"\x08\x00" + bytes(ip) + udp


def _write_capture(
    path: Path, packets: list[bytes], packet_seconds: list[int] | None = None
) -> None:
    capture = bytearray(bytes.fromhex("4d3cb2a1"))
    capture.extend(struct.pack("<HHIIII", 2, 4, 0, 0, 262144, 1))
    for index, packet in enumerate(packets, 1):
        seconds = packet_seconds[index - 1] if packet_seconds is not None else index
        capture.extend(struct.pack("<IIII", seconds, 0, len(packet), len(packet)))
        capture.extend(packet)
    path.write_bytes(capture)


def test_bounded_replay_writes_separate_outputs_and_valid_snapshot(tmp_path, capsys) -> None:
    source = tmp_path / "source"
    session_dir = source / "xnas_pcaps" / "20250102"
    session_dir.mkdir(parents=True)
    output = tmp_path / "results"
    session_id = b"SYNTHETIC1"
    start = message("S", 12)
    start[11] = ord("O")
    directory = message("R", 39)
    directory[1:3] = (7).to_bytes(2, "big")
    directory[11:19] = b"ABC     "
    bid = message("A", 36)
    bid[1:3] = (7).to_bytes(2, "big")
    bid[5:11] = (100_000_000).to_bytes(6, "big")
    bid[11:19] = (1).to_bytes(8, "big")
    bid[19] = ord("B")
    bid[20:24] = (5).to_bytes(4, "big")
    bid[32:36] = (10000).to_bytes(4, "big")
    ask = bytearray(bid)
    ask[5:11] = (200_000_000).to_bytes(6, "big")
    ask[11:19] = (2).to_bytes(8, "big")
    ask[19] = ord("S")
    ask[32:36] = (10100).to_bytes(4, "big")
    execution = message("E", 31)
    execution[1:3] = (7).to_bytes(2, "big")
    execution[5:11] = (1_000_000_001).to_bytes(6, "big")
    execution[11:19] = (1).to_bytes(8, "big")
    execution[19:23] = (1).to_bytes(4, "big")
    execution[23:31] = (900).to_bytes(8, "big")
    nonprintable = message("C", 36)
    nonprintable[1:3] = (7).to_bytes(2, "big")
    nonprintable[5:11] = (1_100_000_000).to_bytes(6, "big")
    nonprintable[11:19] = (1).to_bytes(8, "big")
    nonprintable[19:23] = (1).to_bytes(4, "big")
    nonprintable[23:31] = (901).to_bytes(8, "big")
    nonprintable[31] = ord("N")
    nonprintable[32:36] = (10000).to_bytes(4, "big")
    printable = bytearray(nonprintable)
    printable[5:11] = (1_200_000_000).to_bytes(6, "big")
    printable[31] = ord("Y")
    printable[32:36] = (10025).to_bytes(4, "big")
    cross = message("Q", 40)
    cross[1:3] = (7).to_bytes(2, "big")
    cross[5:11] = (1_300_000_000).to_bytes(6, "big")
    cross[11:19] = (25).to_bytes(8, "big")
    cross[19:27] = b"ABC     "
    cross[27:31] = (10100).to_bytes(4, "big")
    cross[31:39] = (902).to_bytes(8, "big")
    cross[39] = ord("O")
    broken = message("B", 19)
    broken[1:3] = (7).to_bytes(2, "big")
    broken[5:11] = (1_400_000_000).to_bytes(6, "big")
    broken[11:19] = (901).to_bytes(8, "big")
    other_instrument = bytearray(bid)
    other_instrument[1:3] = (8).to_bytes(2, "big")
    other_instrument[5:11] = (1_500_000_000).to_bytes(6, "big")
    other_instrument[11:19] = (3).to_bytes(8, "big")

    packets = [
        _wire_packet(session_id, i, item)
        for i, item in enumerate(
            (
                bytes(start),
                bytes(directory),
                bytes(bid),
                bytes(ask),
                bytes(execution),
                bytes(nonprintable),
                bytes(printable),
                bytes(cross),
                bytes(broken),
                bytes(other_instrument),
            ),
            1,
        )
    ]
    _write_capture(session_dir / "synthetic.pcap", packets)

    exit_code = main(
        [
            "--config",
            str(Path(__file__).resolve().parents[1] / "configs/default.toml"),
            "replay-itch",
            "--root",
            str(source),
            "--output",
            str(output),
            "--session",
            "20250102",
            "--symbol",
            "ABC",
            "--sample-seconds",
            "1",
            "--expected-first-sequence",
            "1",
        ]
    )
    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["messages_processed"] == 10
    assert summary["counts"]["valid_snapshots"] == 1
    assert summary["counts"]["trade_rows"] == 2
    assert summary["counts"]["nonprintable_execution_messages"] == 1
    assert summary["counts"]["auction_rows"] == 1
    assert summary["counts"]["trade_breaks"] == 1
    assert summary["counts"]["normalized_event_rows_filtered"] == 1
    event_rows = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    assert all(row["locate"] in (None, 7) for row in event_rows)
    snapshot_lines = (output / "snapshots.jsonl").read_text().splitlines()
    snapshot = json.loads(snapshot_lines[-1])
    assert snapshot["valid"] is True
    assert snapshot["bids"] == [[10000, 5]]
    assert snapshot["asks"] == [[10100, 5]]
    assert snapshot["sampling_clock"] == "exchange_time"
    assert snapshot["observation_time_ns_since_midnight"] == 1_000_000_000
    assert snapshot["last_applied_message_sequence"] == 4
    tape = [json.loads(line) for line in (output / "trades.jsonl").read_text().splitlines()]
    execution_trade, printable_trade, auction, correction = tape
    assert execution_trade["price_1e4"] == 10000
    assert execution_trade["price_provenance"] == "inferred_from_resting_order"
    assert execution_trade["resting_side"] == "B"
    assert execution_trade["aggressor_side"] == "S"
    assert printable_trade["price_1e4"] == 10025
    assert printable_trade["printable"] is True
    assert auction["kind"] == "auction" and auction["cross_type"] == "O"
    assert auction["volume_included_as_continuous_trade"] is False
    assert correction["kind"] == "correction" and correction["trade_id"] == 901


def test_replay_trims_verified_partial_mold_overlap(tmp_path) -> None:
    source = tmp_path / "source"
    session_dir = source / "xnas_pcaps" / "20250102"
    session_dir.mkdir(parents=True)
    output = tmp_path / "results"
    session_id = b"SYNTHETIC1"
    start = message("S", 12)
    start[11] = ord("O")
    directory = message("R", 39)
    directory[1:3] = (7).to_bytes(2, "big")
    directory[11:19] = b"ABC     "
    bid = message("A", 36)
    bid[1:3] = (7).to_bytes(2, "big")
    bid[5:11] = (100).to_bytes(6, "big")
    bid[11:19] = (1).to_bytes(8, "big")
    bid[19] = ord("B")
    bid[20:24] = (5).to_bytes(4, "big")
    bid[32:36] = (10000).to_bytes(4, "big")
    ask = bytearray(bid)
    ask[5:11] = (1_500_000_000).to_bytes(6, "big")
    ask[11:19] = (2).to_bytes(8, "big")
    ask[19] = ord("S")
    ask[32:36] = (10100).to_bytes(4, "big")
    better_bid = bytearray(bid)
    better_bid[5:11] = (2_500_000_000).to_bytes(6, "big")
    better_bid[11:19] = (3).to_bytes(8, "big")
    better_bid[32:36] = (10050).to_bytes(4, "big")
    packets = [
        _wire_packet(session_id, 1, bytes(start)),
        _wire_packet(session_id, 2, bytes(directory)),
        _wire_packet_batch(session_id, 3, [bytes(bid), bytes(ask)]),
        _wire_packet_batch(session_id, 4, [bytes(ask), bytes(better_bid)]),
    ]
    _write_capture(session_dir / "overlap.pcap", packets)

    from marketmaker.data.itch_pipeline import replay_itch

    summary = replay_itch(source, output, session="20250102", symbol="ABC", sample_ns=1_000_000_000)

    assert summary["counts"]["partial_duplicate_messages"] == 1
    assert summary["sequence_gap_messages"] == 0
    assert summary["book_order_count_at_end"] == 3
    snapshot = json.loads((output / "snapshots.jsonl").read_text().splitlines()[-1])
    assert snapshot["valid"] is True
    assert snapshot["bids"] == [[10000, 5]]


def test_replay_reports_capture_clock_reversal(tmp_path) -> None:
    source = tmp_path / "source"
    session_dir = source / "xnas_pcaps" / "20250102"
    session_dir.mkdir(parents=True)
    output = tmp_path / "results"
    session_id = b"SYNTHETIC1"
    start = message("S", 12)
    start[11] = ord("O")
    directory = message("R", 39)
    directory[1:3] = (7).to_bytes(2, "big")
    directory[11:19] = b"ABC     "
    _write_capture(
        session_dir / "reversed.pcap",
        [_wire_packet(session_id, 1, bytes(start)), _wire_packet(session_id, 2, bytes(directory))],
        [2, 1],
    )

    from marketmaker.data.itch_pipeline import replay_itch

    summary = replay_itch(source, output, session="20250102", symbol="ABC")
    assert summary["counts"]["capture_clock_reversals"] == 1
    assert summary["capture_clock_order_valid"] is False

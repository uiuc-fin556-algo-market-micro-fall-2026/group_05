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


def test_itch_execution_price_and_match_offsets() -> None:
    data = message("C", 36)
    data[1:3] = (9).to_bytes(2, "big")
    data[5:11] = (123).to_bytes(6, "big")
    data[11:19] = (1001).to_bytes(8, "big")
    data[19:23] = (4).to_bytes(4, "big")
    data[23:31] = (2001).to_bytes(8, "big")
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
    assert book.orders[1].remaining == 3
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
    assert 40 not in book.orders
    assert book.orders[41].remaining == 6
    assert book.orders[41].price == 10100

    cancel = message("X", 23)
    cancel[1:3] = (2).to_bytes(2, "big")
    cancel[11:19] = (41).to_bytes(8, "big")
    cancel[19:23] = (2).to_bytes(4, "big")
    book.apply(decode_itch(bytes(cancel), 4))
    assert book.orders[41].remaining == 4
    delete = message("D", 19)
    delete[1:3] = (2).to_bytes(2, "big")
    delete[11:19] = (41).to_bytes(8, "big")
    book.apply(decode_itch(bytes(delete), 5))
    assert 41 not in book.orders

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
    mold = (
        session
        + struct.pack("!QH", sequence, 1)
        + struct.pack("!H", len(message_bytes))
        + message_bytes
    )
    udp = struct.pack("!HHHH", 100, 200, 8 + len(mold), 0) + mold
    ip = bytearray(20)
    ip[0] = 0x45
    ip[2:4] = (20 + len(udp)).to_bytes(2, "big")
    ip[9] = 17
    ip[12:16] = bytes((192, 0, 2, 1))
    ip[16:20] = bytes((239, 1, 2, 3))
    return b"\x00" * 12 + b"\x08\x00" + bytes(ip) + udp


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
    bid[5:11] = (100).to_bytes(6, "big")
    bid[11:19] = (1).to_bytes(8, "big")
    bid[19] = ord("B")
    bid[20:24] = (5).to_bytes(4, "big")
    bid[32:36] = (10000).to_bytes(4, "big")
    ask = bytearray(bid)
    ask[5:11] = (1_000_000_000).to_bytes(6, "big")
    ask[11:19] = (2).to_bytes(8, "big")
    ask[19] = ord("S")
    ask[32:36] = (10100).to_bytes(4, "big")
    execution = message("E", 31)
    execution[1:3] = (7).to_bytes(2, "big")
    execution[5:11] = (1_000_000_001).to_bytes(6, "big")
    execution[11:19] = (1).to_bytes(8, "big")
    execution[19:23] = (1).to_bytes(4, "big")
    execution[23:31] = (900).to_bytes(8, "big")

    packets = [
        _wire_packet(session_id, i, item)
        for i, item in enumerate(
            (bytes(start), bytes(directory), bytes(bid), bytes(ask), bytes(execution)), 1
        )
    ]
    capture = bytearray(bytes.fromhex("4d3cb2a1"))
    capture.extend(struct.pack("<HHIIII", 2, 4, 0, 0, 262144, 1))
    for index, packet in enumerate(packets, 1):
        capture.extend(struct.pack("<IIII", index, 0, len(packet), len(packet)))
        capture.extend(packet)
    (session_dir / "synthetic.pcap").write_bytes(capture)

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
    assert summary["messages_processed"] == 5
    assert summary["counts"]["valid_snapshots"] == 1
    assert summary["counts"]["trade_rows"] == 1
    snapshot_lines = (output / "snapshots.jsonl").read_text().splitlines()
    snapshot = json.loads(snapshot_lines[-1])
    assert snapshot["valid"] is True
    assert snapshot["bids"] == [[10000, 5]]
    assert snapshot["asks"] == [[10100, 5]]
    trade = json.loads((output / "trades.jsonl").read_text().strip())
    assert trade["price_1e4"] == 10000
    assert trade["aggressor_side"] is None

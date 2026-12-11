from __future__ import annotations

import struct
from collections import Counter
from datetime import date, datetime, time, timezone
from pathlib import Path

import pytest

from marketmaker.data.mbo_book import MboBook
from marketmaker.data.mbo_pipeline import (
    MboEventGrouper,
    MboPipelineError,
    _date_integrity_is_clean,
)
from marketmaker.data.pcapmbo_adapter import read_pcap_batches, require_pcapmbo

pcapmbo = pytest.importorskip("pcapmbo")
pa = pytest.importorskip("pyarrow")


def _message(kind: str, length: int, *, locate: int = 7, seconds: int = 0) -> bytearray:
    data = bytearray(length)
    data[0] = ord(kind)
    data[1:3] = locate.to_bytes(2, "big")
    data[5:11] = (seconds * 1_000_000_000).to_bytes(6, "big")
    return data


def _wire_packet(session: bytes, sequence: int, message: bytes) -> bytes:
    mold = session + struct.pack("!QH", sequence, 1)
    mold += struct.pack("!H", len(message)) + message
    udp = struct.pack("!HHHH", 100, 200, 8 + len(mold), 0) + mold
    ip = bytearray(20)
    ip[0] = 0x45
    ip[2:4] = (20 + len(udp)).to_bytes(2, "big")
    ip[9] = 17
    ip[12:16] = bytes((192, 0, 2, 1))
    ip[16:20] = bytes((239, 1, 2, 3))
    return b"\x00" * 12 + b"\x08\x00" + bytes(ip) + udp


def _write_capture(path: Path, messages: list[bytes]) -> None:
    trading_date = date(2025, 3, 18)
    eastern_midnight_utc = (
        int(datetime.combine(trading_date, time.min, tzinfo=timezone.utc).timestamp()) + 4 * 3600
    )
    data = bytearray(bytes.fromhex("4d3cb2a1"))
    data.extend(struct.pack("<HHIIII", 2, 4, 0, 0, 262144, 1))
    for seq, message in enumerate(messages, 1):
        packet = _wire_packet(b"TESTSESS10", seq, message)
        data.extend(struct.pack("<IIII", eastern_midnight_utc + seq, 0, len(packet), len(packet)))
        data.extend(packet)
    path.write_bytes(data)


def _synthetic_capture(path: Path) -> None:
    start = _message("S", 12)
    start[11] = ord("O")
    directory = _message("R", 39)
    directory[11:19] = b"AAPL    "
    bid = _message("A", 36, seconds=1)
    bid[11:19] = (111).to_bytes(8, "big")
    bid[19] = ord("B")
    bid[20:24] = (10).to_bytes(4, "big")
    bid[32:36] = (10000).to_bytes(4, "big")
    ask = _message("A", 36, seconds=1)
    ask[11:19] = (222).to_bytes(8, "big")
    ask[19] = ord("S")
    ask[20:24] = (12).to_bytes(4, "big")
    ask[32:36] = (10100).to_bytes(4, "big")
    execute = _message("E", 31, seconds=2)
    execute[11:19] = (111).to_bytes(8, "big")
    execute[19:23] = (3).to_bytes(4, "big")
    execute[23:31] = (9001).to_bytes(8, "big")
    cancel = _message("X", 23, seconds=3)
    cancel[11:19] = (111).to_bytes(8, "big")
    cancel[19:23] = (2).to_bytes(4, "big")
    delete = _message("D", 19, seconds=4)
    delete[11:19] = (111).to_bytes(8, "big")
    _write_capture(path, [bytes(x) for x in (start, directory, bid, ask, execute, cancel, delete)])


def _book_row(
    action: str, *, order_id: int, size: int, side: str, price: int, sequence: int
) -> dict[str, object]:
    return {
        "action": action,
        "order_id": order_id,
        "size": size,
        "side": side,
        "price": price,
        "sequence": sequence,
        "flags": 0,
        "ts_event_ns": sequence * 1_000_000_000,
        "ts_recv_ns": sequence * 1_000_000_000,
    }


def test_installed_api_and_pcapmbo_execution_cancellation_semantics(tmp_path: Path) -> None:
    api, arrow = require_pcapmbo()
    assert api.__version__ == "0.1.0"
    assert arrow.__version__ == pa.__version__
    capture = tmp_path / "synthetic.pcap"
    _synthetic_capture(capture)

    batches = list(read_pcap_batches([capture], symbols=["AAPL"], date="2025-03-18", batch_size=1))
    tables = [batch for batch, _ in batches if batch is not None]
    stats = batches[-1][1]
    rows = []
    for batch in tables:
        batch_rows = batch.to_pylist()
        event_times = (
            batch.column(batch.schema.get_field_index("ts_event")).cast(pa.int64()).to_pylist()
        )
        recv_times = (
            batch.column(batch.schema.get_field_index("ts_recv")).cast(pa.int64()).to_pylist()
        )
        for index, row in enumerate(batch_rows):
            row["ts_event_ns"] = event_times[index]
            row["ts_recv_ns"] = recv_times[index]
            rows.append(row)
    execution = [row for row in rows if row["sequence"] == 5]
    assert [row["action"] for row in execution] == ["T", "F", "C"]
    assert execution[-1]["flags"] & pcapmbo.F_LAST
    assert not execution[0]["flags"] & pcapmbo.F_LAST
    assert stats["gaps"] == []
    assert stats["unknown_orders"] == 0

    book = MboBook("AAPL")
    book.initialize()
    for row in rows:
        normalized = {
            "action": row["action"],
            "order_id": row["order_id"],
            "size": row["size"],
            "side": row["side"],
            "price": row["price"],
            "sequence": row["sequence"],
            "ts_event_ns": row["ts_event_ns"],
            "ts_recv_ns": row["ts_recv_ns"],
        }
        book.apply(normalized)
        if row["sequence"] == 5 and row["flags"] & pcapmbo.F_LAST:
            assert book.orders[111].remaining == 7
    assert 111 not in book.orders
    book.assert_aggregates_match_orders()
    assert not book.bids
    assert book.asks == {1_010_000_000: [12, 1]}


def test_mbo_event_grouper_preserves_f_last_across_arrow_batches() -> None:
    grouper = MboEventGrouper(pcapmbo.F_LAST)
    first = _book_row("T", order_id=0, size=3, side="A", price=100, sequence=8)
    fill = _book_row("F", order_id=11, size=3, side="A", price=100, sequence=8)
    cancel = _book_row("C", order_id=11, size=3, side="B", price=100, sequence=8)
    cancel["flags"] = pcapmbo.F_LAST
    assert grouper.append(first) is None
    assert grouper.append(fill) is None
    assert grouper.append(cancel) == [first, fill, cancel]
    assert not grouper.pending

    no_last = _book_row("T", order_id=0, size=1, side="N", price=100, sequence=9)
    assert grouper.append(no_last) is None
    with pytest.raises(MboPipelineError, match="F_LAST"):
        grouper.append(_book_row("A", order_id=22, size=1, side="B", price=100, sequence=10))


def test_mbo_book_applies_execution_quantity_only_on_cancel() -> None:
    book = MboBook("AAPL")
    book.initialize()
    book.apply(_book_row("A", order_id=42, size=10, side="B", price=1_000_000_000, sequence=1))
    book.apply(_book_row("T", order_id=0, size=3, side="A", price=1_000_000_000, sequence=2))
    book.apply(_book_row("F", order_id=42, size=3, side="A", price=1_000_000_000, sequence=2))
    assert book.orders[42].remaining == 10
    book.apply(_book_row("C", order_id=42, size=3, side="B", price=1_000_000_000, sequence=2))
    assert book.orders[42].remaining == 7
    book.apply(_book_row("C", order_id=42, size=7, side="B", price=1_000_000_000, sequence=3))
    assert not book.orders
    assert not book.bids
    book.assert_aggregates_match_orders()


@pytest.mark.parametrize(
    "fault",
    [
        "sequence_gap_sessions",
        "partial_duplicate_packets",
        "bad_capture_timestamp_groups",
        "capture_clock_reversals",
        "exchange_clock_reversals",
        "unterminated_event_groups",
    ],
)
def test_integrity_clean_rejects_each_invalidity_indicator(fault: str) -> None:
    counts = Counter(input_complete=True)
    assert _date_integrity_is_clean(counts)
    counts[fault] = 1
    assert not _date_integrity_is_clean(counts)

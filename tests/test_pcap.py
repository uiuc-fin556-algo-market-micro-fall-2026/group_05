import gzip
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from marketmaker.data.pcap import PcapError, PcapReader, PcapTruncatedError

_MAGIC = {
    ("little", "microsecond"): bytes.fromhex("d4c3b2a1"),
    ("big", "microsecond"): bytes.fromhex("a1b2c3d4"),
    ("little", "nanosecond"): bytes.fromhex("4d3cb2a1"),
    ("big", "nanosecond"): bytes.fromhex("a1b23c4d"),
}


def make_pcap(
    *,
    byte_order="little",
    resolution="nanosecond",
    records=((1, 123_456_789, b"synthetic"),),
    snaplen=65_535,
):
    endian = "<" if byte_order == "little" else ">"
    data = bytearray(_MAGIC[(byte_order, resolution)])
    data.extend(struct.pack(endian + "HHIIII", 2, 4, 0, 0, snaplen, 1))
    for seconds, fraction, payload in records:
        data.extend(struct.pack(endian + "IIII", seconds, fraction, len(payload), len(payload)))
        data.extend(payload)
    return bytes(data)


@pytest.mark.parametrize(
    ("byte_order", "resolution", "fraction", "expected_ns"),
    [
        ("little", "microsecond", 123_456, 1_123_456_000),
        ("big", "microsecond", 123_456, 1_123_456_000),
        ("little", "nanosecond", 123_456_789, 1_123_456_789),
        ("big", "nanosecond", 123_456_789, 1_123_456_789),
    ],
)
def test_classic_pcap_endianness_and_integer_timestamp_conversion(
    tmp_path: Path, byte_order: str, resolution: str, fraction: int, expected_ns: int
) -> None:
    path = tmp_path / "generated.pcap"
    path.write_bytes(
        make_pcap(
            byte_order=byte_order,
            resolution=resolution,
            records=((1, fraction, b"synthetic-packet"),),
        )
    )

    with PcapReader(path) as reader:
        assert reader.metadata.byte_order == byte_order
        assert reader.metadata.timestamp_resolution == resolution
        packet = next(iter(reader))

    assert packet.capture_ns == expected_ns
    assert packet.data == b"synthetic-packet"
    assert packet.captured_length == packet.original_length == len(packet.data)


def test_gzip_stream_and_packet_limit(tmp_path: Path) -> None:
    path = tmp_path / "generated.pcap.gz"
    content = make_pcap(records=((1, 1, b"first"), (2, 2, b"second")))
    path.write_bytes(gzip.compress(content))

    with PcapReader(path, packet_limit=1) as reader:
        packets = list(reader)

    assert [packet.data for packet in packets] == [b"first"]


@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd executable is unavailable")
def test_zstd_streaming_capture(tmp_path: Path) -> None:
    path = tmp_path / "generated.pcap.zst"
    content = make_pcap(records=((7, 9, b"synthetic"),))
    compressed = subprocess.run(
        [shutil.which("zstd"), "-q", "-c"], input=content, capture_output=True, check=True
    ).stdout
    path.write_bytes(compressed)

    with PcapReader(path) as reader:
        packets = list(reader)

    packet = packets[0]
    assert packet.capture_ns == 7_000_000_009
    assert packet.data == b"synthetic"


@pytest.mark.parametrize(
    "content",
    [
        b"short",
        b"\x0a\x0d\x0d\x0a" + bytes(20),  # PCAPNG is explicitly unsupported.
        b"BAD!" + bytes(20),
    ],
)
def test_rejects_truncated_or_unsupported_global_header(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "generated.pcap"
    path.write_bytes(content)

    with pytest.raises(PcapError):
        with PcapReader(path):
            pass


def test_rejects_truncated_record_header_and_payload(tmp_path: Path) -> None:
    path = tmp_path / "generated.pcap"
    global_header = make_pcap(records=())
    path.write_bytes(global_header + bytes(8))
    with pytest.raises(PcapTruncatedError):
        with PcapReader(path) as reader:
            list(reader)

    path.write_bytes(global_header + struct.pack("<IIII", 1, 2, 4, 4) + b"abc")
    with pytest.raises(PcapTruncatedError):
        with PcapReader(path) as reader:
            list(reader)


@pytest.mark.parametrize(
    ("record", "snaplen"),
    [
        (struct.pack("<IIII", 1, 0, 8, 8) + b"12345678", 4),  # Exceeds snaplen.
        (struct.pack("<IIII", 1, 0, 4, 3) + b"1234", 65_535),  # Invalid original length.
        (struct.pack("<IIII", 1, 1_000_000_000, 1, 1) + b"x", 65_535),  # Invalid fraction.
    ],
)
def test_rejects_invalid_record_lengths_and_timestamp(
    tmp_path: Path, record: bytes, snaplen: int
) -> None:
    path = tmp_path / "generated.pcap"
    path.write_bytes(make_pcap(records=(), snaplen=snaplen) + record)

    with pytest.raises(PcapError):
        with PcapReader(path) as reader:
            list(reader)


def test_configured_packet_size_limit(tmp_path: Path) -> None:
    path = tmp_path / "generated.pcap"
    path.write_bytes(make_pcap(records=((1, 0, b"four"),)))

    with pytest.raises(PcapError, match="configured limit"):
        with PcapReader(path, max_packet_bytes=3) as reader:
            list(reader)

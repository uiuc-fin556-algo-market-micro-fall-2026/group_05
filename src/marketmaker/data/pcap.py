"""Streaming classic-PCAP reader with integer nanosecond capture timestamps."""

from __future__ import annotations

import gzip
import os
import shutil
import struct
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO


class PcapError(ValueError):
    """Invalid or unsupported capture container."""


class PcapTruncatedError(PcapError):
    """Capture ends within a global header, record header, or packet body."""


class PcapCompressionError(PcapError):
    """Compressed capture could not be decoded completely."""


@dataclass(frozen=True)
class PcapMetadata:
    byte_order: str
    timestamp_resolution: str
    version_major: int
    version_minor: int
    snaplen: int
    link_type: int


@dataclass(frozen=True)
class PcapPacket:
    capture_ns: int
    captured_length: int
    original_length: int
    data: bytes


_MAGIC = {
    bytes.fromhex("d4c3b2a1"): ("<", "little", "microsecond"),
    bytes.fromhex("a1b2c3d4"): (">", "big", "microsecond"),
    bytes.fromhex("4d3cb2a1"): ("<", "little", "nanosecond"),
    bytes.fromhex("a1b23c4d"): (">", "big", "nanosecond"),
}
_ZSTD_MAGIC = bytes.fromhex("28b52ffd")
_GZIP_MAGIC = bytes.fromhex("1f8b")
_DEFAULT_MAX_PACKET_BYTES = 16 * 1024 * 1024


class _ZstdReader:
    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        if process.stdout is None:
            raise PcapCompressionError("zstd decoder has no output stream")
        self._process = process
        self._stream = process.stdout
        self.exhausted = False

    def read(self, size: int) -> bytes:
        data = self._stream.read(size)
        if not data:
            self.exhausted = True
        return data

    def close(self) -> None:
        if self._process.poll() is None:
            if self.exhausted:
                return_code = self._process.wait()
            else:
                try:
                    self._process.terminate()
                except ProcessLookupError:
                    pass
                return_code = self._process.wait()
        else:
            return_code = self._process.returncode
        self._stream.close()
        if self.exhausted and return_code != 0:
            raise PcapCompressionError("zstd decompression failed")


@contextmanager
def _open_stream(path: Path) -> Iterator[BinaryIO | _ZstdReader]:
    with path.open("rb") as probe:
        signature = probe.read(4)
    if signature.startswith(_GZIP_MAGIC):
        with gzip.open(path, "rb") as stream:
            yield stream
        return
    if signature == _ZSTD_MAGIC:
        executable = shutil.which("zstd")
        if executable is None:
            raise PcapCompressionError("zstd executable is required for this capture")
        process = subprocess.Popen(
            [executable, "-dcq", os.fspath(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        reader = _ZstdReader(process)
        try:
            yield reader
        finally:
            reader.close()
        return
    with path.open("rb") as stream:
        yield stream


def _read_exact(stream: BinaryIO | _ZstdReader, length: int, *, allow_eof: bool = False) -> bytes:
    data = bytearray()
    while len(data) < length:
        chunk = stream.read(length - len(data))
        if not chunk:
            if allow_eof and not data:
                return b""
            raise PcapTruncatedError("capture ended before the expected bytes were read")
        data.extend(chunk)
    return bytes(data)


class PcapReader:
    """Context-managed, bounded reader for uncompressed, gzip, and zstd classic PCAP.

    zstd support uses the local ``zstd`` executable and never creates a full
    decompressed copy. Packet bytes are returned to the caller but never logged.
    """

    def __init__(
        self,
        path: Path,
        *,
        packet_limit: int | None = None,
        max_packet_bytes: int = _DEFAULT_MAX_PACKET_BYTES,
    ) -> None:
        self.path = Path(path).expanduser()
        if packet_limit is not None and (type(packet_limit) is not int or packet_limit < 0):
            raise ValueError("packet_limit must be a nonnegative integer or None")
        if type(max_packet_bytes) is not int or max_packet_bytes < 1:
            raise ValueError("max_packet_bytes must be a positive integer")
        self.packet_limit = packet_limit
        self.max_packet_bytes = max_packet_bytes
        self.metadata: PcapMetadata | None = None
        self._stream_context = None
        self._stream: BinaryIO | _ZstdReader | None = None
        self._iterated = False

    def __enter__(self) -> PcapReader:
        if self._stream is not None:
            raise RuntimeError("reader is already open")
        self._stream_context = _open_stream(self.path)
        self._stream = self._stream_context.__enter__()
        try:
            self.metadata = self._read_global_header()
        except BaseException as exc:
            self._stream_context.__exit__(type(exc), exc, exc.__traceback__)
            self._stream_context = None
            self._stream = None
            raise
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._stream_context is not None:
            self._stream_context.__exit__(exc_type, exc, traceback)
        self._stream_context = None
        self._stream = None

    def _read_global_header(self) -> PcapMetadata:
        assert self._stream is not None
        header = _read_exact(self._stream, 24)
        encoding = _MAGIC.get(header[:4])
        if encoding is None:
            raise PcapError("unsupported PCAP magic or PCAPNG container")
        endian, byte_order, resolution = encoding
        major, minor, _, _, snaplen, link_type = struct.unpack(endian + "HHIIII", header[4:])
        if (major, minor) != (2, 4):
            raise PcapError("only classic PCAP version 2.4 is supported")
        if snaplen < 1:
            raise PcapError("PCAP snaplen must be positive")
        return PcapMetadata(byte_order, resolution, major, minor, snaplen, link_type)

    def __iter__(self) -> Iterator[PcapPacket]:
        if self._stream is None or self.metadata is None:
            raise RuntimeError("open the reader with a with statement before iterating")
        if self._iterated:
            raise RuntimeError("a PCAP reader can be iterated only once")
        self._iterated = True
        return self._read_packets()

    def _read_packets(self) -> Iterator[PcapPacket]:
        assert self._stream is not None and self.metadata is not None
        endian = "<" if self.metadata.byte_order == "little" else ">"
        count = 0
        while self.packet_limit is None or count < self.packet_limit:
            record = _read_exact(self._stream, 16, allow_eof=True)
            if not record:
                return
            seconds, fraction, captured_length, original_length = struct.unpack(
                endian + "IIII", record
            )
            if captured_length > self.metadata.snaplen:
                raise PcapError("captured packet length exceeds PCAP snaplen")
            if captured_length > self.max_packet_bytes:
                raise PcapError("captured packet length exceeds configured limit")
            if original_length < captured_length:
                raise PcapError("original packet length is smaller than captured length")
            fraction_limit = (
                1_000_000_000 if self.metadata.timestamp_resolution == "nanosecond" else 1_000_000
            )
            if fraction >= fraction_limit:
                raise PcapError("packet timestamp fraction exceeds its declared resolution")
            data = _read_exact(self._stream, captured_length)
            fractional_ns = (
                fraction if self.metadata.timestamp_resolution == "nanosecond" else fraction * 1_000
            )
            yield PcapPacket(
                capture_ns=seconds * 1_000_000_000 + fractional_ns,
                captured_length=captured_length,
                original_length=original_length,
                data=data,
            )
            count += 1

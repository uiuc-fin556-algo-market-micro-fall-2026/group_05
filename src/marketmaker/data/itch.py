"""Small, schema-checked decoder for Nasdaq TotalView-ITCH 5.0 over MoldUDP64.

The decoder deliberately preserves raw integer prices and source timestamps. It
does not infer aggressor side from ITCH order side or packet timestamps.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum


class DecodeError(ValueError):
    """A transport or message violates the documented wire framing."""


class ItchSide(str, Enum):
    BUY = "B"
    SELL = "S"


@dataclass(frozen=True)
class MoldPacket:
    session: bytes
    first_sequence: int
    messages: tuple[bytes, ...]
    heartbeat: bool = False
    end_of_session: bool = False


@dataclass(frozen=True)
class ItchEvent:
    message_type: str
    sequence: int
    exchange_time_ns: int | None
    locate: int | None = None
    order_id: int | None = None
    side: ItchSide | None = None
    quantity: int | None = None
    price_1e4: int | None = None
    match_id: int | None = None
    replacement_id: int | None = None
    symbol: str | None = None
    system_event: str | None = None
    broken_match_id: int | None = None
    printable: bool | None = None
    cross_type: str | None = None


# Fixed message lengths from TotalView-ITCH 5.0. Unknown types remain skippable
# because MoldUDP64 carries each message's length independently.
ITCH_LENGTHS = {
    "S": 12,
    "R": 39,
    "H": 25,
    "Y": 20,
    "L": 26,
    "V": 35,
    "W": 12,
    "K": 28,
    "J": 35,
    "h": 21,
    "A": 36,
    "F": 40,
    "E": 31,
    "C": 36,
    "X": 23,
    "D": 19,
    "U": 35,
    "P": 44,
    "Q": 40,
    "B": 19,
    "I": 50,
    "N": 20,
}


def decode_mold(payload: bytes) -> MoldPacket:
    """Decode one MoldUDP64 downstream datagram without reordering messages."""
    if len(payload) < 20:
        raise DecodeError("MoldUDP64 datagram is shorter than its header")
    session = payload[:10]
    first_sequence, count = struct.unpack_from("!QH", payload, 10)
    if count in (0, 0xFFFF):
        if len(payload) != 20:
            raise DecodeError("MoldUDP64 control datagram must contain only its header")
        return MoldPacket(
            session,
            first_sequence,
            (),
            heartbeat=count == 0,
            end_of_session=count == 0xFFFF,
        )
    pos = 20
    messages: list[bytes] = []
    for _ in range(count):
        if pos + 2 > len(payload):
            raise DecodeError("truncated MoldUDP64 message length")
        length = struct.unpack_from("!H", payload, pos)[0]
        pos += 2
        if length == 0 or pos + length > len(payload):
            raise DecodeError("invalid MoldUDP64 message length")
        messages.append(payload[pos : pos + length])
        pos += length
    if pos != len(payload):
        raise DecodeError("trailing bytes after MoldUDP64 messages")
    return MoldPacket(session, first_sequence, tuple(messages))


def _u(data: bytes, start: int, size: int) -> int:
    return int.from_bytes(data[start : start + size], "big", signed=False)


def decode_itch(data: bytes, sequence: int) -> ItchEvent:
    """Decode documented ITCH 5.0 messages relevant to MBO/trade reconstruction.

    Administrative messages without a normalized field mapping and unknown
    message types are preserved by type and sequence.
    """
    if not data:
        raise DecodeError("empty ITCH message")
    kind = chr(data[0])
    expected = ITCH_LENGTHS.get(kind)
    if expected is None:
        return ItchEvent(kind, sequence, None)
    if len(data) != expected:
        raise DecodeError(f"invalid length for ITCH {kind} message")
    if kind in "SARH":
        timestamp = _u(data, 5, 6) if kind != "R" else None
    else:
        timestamp = _u(data, 5, 6)
    locate = _u(data, 1, 2) if kind not in "SK" else None

    if kind == "S":
        return ItchEvent(kind, sequence, timestamp, system_event=chr(data[11]))
    if kind == "R":
        symbol = data[11:19].decode("ascii").strip()
        return ItchEvent(kind, sequence, None, locate=locate, symbol=symbol)
    if kind in "AF":
        return ItchEvent(
            kind,
            sequence,
            timestamp,
            locate,
            _u(data, 11, 8),
            ItchSide(chr(data[19])),
            _u(data, 20, 4),
            _u(data, 32, 4),
        )
    if kind in "EC":
        price = _u(data, 32, 4) if kind == "C" else None
        printable = None
        if kind == "C":
            printable_flag = chr(data[31])
            if printable_flag not in ("Y", "N"):
                raise DecodeError("invalid printable flag in ITCH C message")
            printable = printable_flag == "Y"
        return ItchEvent(
            kind,
            sequence,
            timestamp,
            locate,
            _u(data, 11, 8),
            quantity=_u(data, 19, 4),
            price_1e4=price,
            match_id=_u(data, 23, 8),
            printable=printable,
        )
    if kind == "X":
        return ItchEvent(
            kind, sequence, timestamp, locate, _u(data, 11, 8), quantity=_u(data, 19, 4)
        )
    if kind == "D":
        return ItchEvent(kind, sequence, timestamp, locate, _u(data, 11, 8))
    if kind == "U":
        return ItchEvent(
            kind,
            sequence,
            timestamp,
            locate,
            _u(data, 19, 8),
            quantity=_u(data, 27, 4),
            price_1e4=_u(data, 31, 4),
            replacement_id=_u(data, 11, 8),
        )
    if kind == "P":
        return ItchEvent(
            kind,
            sequence,
            timestamp,
            locate,
            _u(data, 11, 8),
            ItchSide(chr(data[19])),
            _u(data, 20, 4),
            _u(data, 32, 4),
            _u(data, 36, 8),
        )
    if kind == "Q":
        return ItchEvent(
            kind,
            sequence,
            timestamp,
            locate,
            quantity=_u(data, 11, 8),
            price_1e4=_u(data, 27, 4),
            match_id=_u(data, 31, 8),
            symbol=data[19:27].decode("ascii").strip(),
            cross_type=chr(data[39]),
        )
    if kind == "B":
        return ItchEvent(
            kind,
            sequence,
            timestamp,
            locate=locate,
            broken_match_id=_u(data, 11, 8),
        )
    return ItchEvent(kind, sequence, timestamp, locate=locate)


def iter_mold_itch(payload: bytes) -> Iterator[ItchEvent]:
    packet = decode_mold(payload)
    for offset, message in enumerate(packet.messages):
        event = decode_itch(message, packet.first_sequence + offset)
        yield event

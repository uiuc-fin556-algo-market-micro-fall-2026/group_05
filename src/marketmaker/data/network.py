"""Minimal Ethernet/VLAN/IPv4/UDP extraction for supported PCAP link type 1."""

from __future__ import annotations

import ipaddress
import struct
from dataclasses import dataclass


@dataclass(frozen=True)
class UdpDatagram:
    source: str
    destination: str
    source_port: int
    destination_port: int
    payload: bytes


def extract_udp(frame: bytes, link_type: int) -> UdpDatagram | None:
    if link_type != 1 or len(frame) < 14:
        return None
    offset = 14
    ethertype = struct.unpack_from("!H", frame, 12)[0]
    while ethertype in (0x8100, 0x88A8, 0x9100):
        if len(frame) < offset + 4:
            return None
        ethertype = struct.unpack_from("!H", frame, offset + 2)[0]
        offset += 4
    if ethertype != 0x0800 or len(frame) < offset + 20:
        return None
    version_ihl = frame[offset]
    ihl = (version_ihl & 15) * 4
    if version_ihl >> 4 != 4 or ihl < 20 or len(frame) < offset + ihl:
        return None
    total_length = struct.unpack_from("!H", frame, offset + 2)[0]
    fragment = struct.unpack_from("!H", frame, offset + 6)[0]
    if frame[offset + 9] != 17 or fragment & 0x1FFF or total_length < ihl + 8:
        return None
    udp_offset = offset + ihl
    if len(frame) < udp_offset + 8:
        return None
    src_port, dst_port, udp_length = struct.unpack_from("!HHH", frame, udp_offset)
    if udp_length < 8 or udp_length > total_length - ihl:
        return None
    end = min(len(frame), udp_offset + udp_length)
    return UdpDatagram(
        str(ipaddress.IPv4Address(frame[offset + 12 : offset + 16])),
        str(ipaddress.IPv4Address(frame[offset + 16 : offset + 20])),
        src_port,
        dst_port,
        frame[udp_offset + 8 : end],
    )

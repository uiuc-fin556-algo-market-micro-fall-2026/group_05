# Data sources and verified adapter contract

Never publish raw captures, actual packet/message payloads, row-level decoded records,
bulk datasets, historical snapshots/trades or credentials. Code, source descriptions,
schemas, permitted metadata, aggregate findings, validation statistics, summary figures
and reproduction instructions may be published when allowed by university and license
rules. Actual data and generated row-level datasets stay outside Git. Detailed private
inventories remain in an authorized local location. External-AI transmission requires
separate authorization even when findings may be published.

## Container and XNAS adapter

The bounded `marketmaker inventory` command records filesystem metadata only and reads
no file contents. Its output belongs outside the checkout. `PcapReader` streams
uncompressed, gzip, and zstd classic PCAP, supports all four byte-order and
microsecond/nanosecond encodings, and preserves capture time as integer nanoseconds.
Zstd uses the local `zstd` executable. PCAPNG is unsupported. A packet-limited read does
not validate the unread remainder of a compressed stream.

The XNAS adapter supports Ethernet with VLAN tags, IPv4 UDP, MoldUDP64 and documented
TotalView-ITCH 5.0 messages. It preserves message sequence and ITCH exchange time
(integer nanoseconds since midnight Eastern) separately from capture time. Prices remain
integer units of 1e-4; quantities remain integer shares. Symbol-to-locate mapping comes
from Stock Directory messages; locate codes are session/day-specific and must not be
carried across sessions. Mold sequence numbers count messages, not packets; the adapter
checks continuity per transport session and recognizes zero-count heartbeats and the
0xFFFF end-of-session marker. Aggressor side stays unknown.

The market-by-order book handles add (A/F), execute (E/C), cancel (X), delete (D), and
replace (U). It becomes valid only after the configured initial message sequence and
ITCH start-of-messages event. Gaps, malformed events, unknown references and crossed or
one-sided books prevent valid snapshots. A midstream reconstruction is never marked
valid. The separate tape records displayed executions (E/C), non-displayed trades (P),
and breaks (B); cross trades (Q) are counted separately and omitted from the continuous
tape. ITCH order side is not treated as aggressor side.

The `replay-itch` CLI writes `events.jsonl`, `snapshots.jsonl`, `trades.jsonl`, and
`validation.json` only under a caller-selected directory outside both repository and
source root. It defaults to 10 levels and 10-second buckets. A snapshot is taken at the
first observed update in a bucket and stores the message sequence and capture-time
cutoff. Trade rows remain separate; downstream execution intervals must use only later
sequence rows before the next cutoff, scoped to the same transport session. This is an
event-order cutoff, not proof that capture time equals actual availability time. Resolve
clock alignment before making real-time causality claims. Trade breaks are explicit
correction rows keyed by match ID. Normalized events include `event_valid`,
`book_valid_after_event`, capture time and transport session. Trade rows include
`book_valid_before_event` and `referenced_order_valid`; trade IDs and correction IDs stay
separate. Packet-limited output is marked incomplete.

## GLBX status

The GLBX packet candidate has CME MDP/SBE-like framing: a 12-byte UDP technical header
contains a channel packet sequence and sending time, followed by length-prefixed messages
with an 8-byte SBE header (block length, template ID, schema ID, and version). CME
documents the packet sequence as per-channel and reset weekly, and `SendingTime` as UTC
Unix-epoch nanoseconds. CME schemas are XML templates; the matching schema ID, version,
channel configuration and session artifacts must be available before fields can be
decoded. The authorized local workspace did not contain that matched schema/config set.

Current CME documentation distinguishes MBP aggregate levels from MBOFD individual
orders, and describes separate incremental refresh templates for those book semantics.
Those current template IDs cannot safely be applied to the historical packet candidate
until its schema/version is matched. No CME payload is decoded and no offsets, sequence
recovery rules or order-book model are guessed. Obtain the historical schema and channel
configuration through an authorized CME source, then verify instrument definitions,
price/quantity scales, incremental updates, recovery snapshots and session boundaries.

The current primary implementation candidate is XNAS because documented ITCH 5.0
messages provide market-by-order events. Selection of an actual instrument/session still
depends on a bounded, initialized, continuous real-data replay and useful depth/trades.
Do not infer research suitability from a few packets or filenames.

## Official protocol references

- [Nasdaq TotalView-ITCH 5.0 interface specification](https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHSpecification_5.0.pdf)
- [Nasdaq MoldUDP64 protocol specification](https://nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/moldudp64.pdf)
- [CME MDP 3.0 SBE technical headers](https://cmegroupclientsite.atlassian.net/wiki/spaces/EPICSANDBOX/pages/457638617/MDP+3.0+-+SBE+Technical+Headers)
- [CME MDP 3.0 message and supported-template specification](https://cmegroupclientsite.atlassian.net/wiki/spaces/EPICSANDBOX/pages/457323107/MDP+3.0+-+Message+Specification)
- [CME MDP 3.0 SBE schema and template versioning](https://cmegroupclientsite.atlassian.net/wiki/spaces/EPICSANDBOX/pages/457225459/MDP+3.0+-+Message+Schema)
- [CME MDP 3.0 incremental refresh book processing](https://cmegroupclientsite.atlassian.net/wiki/spaces/EPICSANDBOX/pages/457095907/MDP+3.0+-+Incremental+Refresh+SBE+Template+Book+Processing)
- [CME Globex market data channel guide](https://cmegroupclientsite.atlassian.net/wiki/spaces/EPICSANDBOX/pages/457323048/MDP+3.0+-+CME+Globex+Market+Data+Channel+Guide)

## Remaining local verification

Before supporting another source or claiming empirical validity, verify authorization,
historical schema/version, session boundaries, capture/exchange/availability clocks,
sequence scope and reset behavior, instrument definitions and units, complete
initialization, depth, unknown references, corrections, and an independent validation
source. Use bounded local diagnostics; do not scan the whole VM or run full-archive
processing before a selected session passes these checks.

Database access remains unimplemented. Do not create speculative credentials or DSNs.

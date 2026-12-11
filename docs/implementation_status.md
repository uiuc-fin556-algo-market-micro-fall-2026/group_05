# Implementation status

Part 1 XNAS market-data pipeline finalized 2026-12-10.

## Implemented

- Installable Python >=3.10 package; conditional `tomli` on Python 3.10.
- Strict TOML configuration, domain types, Decimal arithmetic, setup diagnostics and
  bounded metadata-only inventory command.
- Streaming classic-PCAP reader for uncompressed, gzip and zstd sources, with integer
  nanosecond timestamps and bounded packet reads.
- Ethernet/VLAN/IPv4/UDP extraction, MoldUDP64 framing and fixed-length ITCH 5.0
  decoding for message types relevant to market-by-order reconstruction, trades,
  corrections and symbol mapping.
- Order lifecycle replay: add, partial execution, execution with price, cancel, delete
  and replace. Sequence gaps, duplicates, malformed messages and unknown order
  references fail closed. The book is not valid until the configured initial sequence
  and ITCH start-of-messages event are observed.
- Local `replay-itch` CLI writes normalized events, top-K snapshots, a separate
  chronological trade/correction tape, and aggregate validation JSON. It refuses output
  inside the repository or input data root. Defaults are 10 levels and 10-second
  sampling; packet-limited runs are marked incomplete.
- Primary `build-mbo` path uses version-pinned `pcapmbo[arrow]==0.1.0`, reconstructs
  per-symbol displayed order state, and writes MBO events, a distinct trade tape, and
  causal 10-second snapshots as per-date Parquet datasets. Date-level worker processes
  preserve independent chronological streams and order books. Existing five-date
  outputs have independently checked row counts, schemas, symbols, and snapshot
  causality. See [the Part 1 handoff](PART1_HANDOFF.md) and
  [aggregate validation](PART1_VALIDATION.md).
- Selected date outputs are guarded against overwrite in both serial and worker modes;
  interrupted runs require a fresh output root.
- Synthetic parser, book, network and end-to-end integration tests.

## Not implemented

GLBX/CME SBE decoding remains blocked on matching historical schemas and verified
template semantics. Feature engineering, representation training, simulator,
accounting, trading strategies, C-PPO, RL training and empirical policy evaluation are
out of scope for the current handoff.

## Data discovery and empirical boundary

The five selected XNAS dates and AAPL/NVDA/TSLA outputs have completed local validation.
April 7 has clean reported book integrity and all files processed, but lacks an
end-of-session marker; its session coverage remains incomplete. Exchange/capture clock
alignment to actual policy availability is not verified. GLBX is unsupported until the
exact SBE schema/version is available.

An adjacent personal parser was inspected read-only and is not confirmed as a course
provided or licensed tool. No teammate source was copied.

## Future work

After the team validates and selects a source/session: features and causal windows,
execution assumptions, environment accounting, baseline strategies, RL architecture,
training, chronological evaluation, uncertainty analysis, report and presentation.
No strategy or performance result is claimed.

## Open course and research questions

Formal proposal/rubric, approved course tools and their licenses, exact C-PPO definition,
pretrained model rights, independent book validation, availability-clock alignment,
quote timing, fill assumptions, costs and liquidation treatment.

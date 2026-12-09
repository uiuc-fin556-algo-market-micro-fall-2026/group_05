# Implementation status

Foundation and Phase 2/3 XNAS market-data pipeline. Updated 2026-12-09.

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
- Synthetic parser, book, network and end-to-end integration tests. See validation.md
  for checks actually run and real-data validation status.

## Not implemented

GLBX/CME SBE decoding remains blocked on matching historical schemas and verified
template semantics. Feature engineering, representation training, simulator,
accounting, trading strategies, C-PPO, RL training and empirical policy evaluation are
out of scope for the current handoff.

## Data discovery and empirical boundary

Prior bounded local checks identified XNAS as MoldUDP64/ITCH 5.0-like and GLBX as
CME MDP/SBE-like. XNAS is the primary implementation candidate because its documented
messages define MBO changes. Actual instrument/session selection requires the bounded
real-data validation recorded in validation.md. Do not treat sample framing as proof of
full-session integrity, initialization, sequence continuity, useful depth, or trade
availability. GLBX is investigated but unsupported until the exact SBE schema/version
is available.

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

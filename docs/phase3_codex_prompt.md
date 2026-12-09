# Phase 3 implementation status

The Phase 3 adapter and book-replay work is implemented for XNAS ITCH 5.0. Follow
README.md, AGENTS.md, docs/data_sources.md and docs/validation.md for the live usage and
handoff. This document records the original phase boundary and is not a separate prompt.

Current support includes classic PCAP/gzip/zstd, Ethernet/VLAN/IPv4/UDP, MoldUDP64,
ITCH normalization, MBO order lifecycle, validity-gated snapshots, a separate
trade/correction tape, and a local aggregate report. Synthetic integration tests pass;
one bounded real prefix passed initialization, sequence, unknown-reference and depth
checks. It was not a full session. GLBX remains unsupported until the exact CME SBE
schema and message semantics are verified.

Do not implement the simulator, strategy or RL training as part of this phase. Never
commit raw captures, payloads, row-level events, bulk datasets, snapshots/trades or
credentials. Publish only allowed code, source format descriptions, metadata and
aggregates. Keep actual records and outputs outside Git; external-AI access requires
separate authorization.

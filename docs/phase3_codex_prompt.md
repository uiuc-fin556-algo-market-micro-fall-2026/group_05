# Phase 3 Codex handoff

Continue the existing FIN 556 Group 5 repository. Before changing code, read the
README, `AGENTS.md`, architecture, data source, research methodology, implementation
status, validation and VM setup documents. Inspect Git state and preserve all existing
work. Run the available checks in the active project environment.

The owner has a private Phase 2 inventory and bounded probe reports outside this
checkout. Ask the owner to locate or provide the local handoff if it is not available in
the active environment. Do not search unrelated directories or transmit private
contents to an external AI service without explicit authorization. Recheck local source
documentation and permissions before implementation. The repository contains only a
generic streaming classic-PCAP reader; it does not contain a verified exchange decoder.

Implement only adapters whose protocol version and semantics are supported by verified
local evidence or approved course tools. Preserve distinct exchange and capture clocks
as integer nanoseconds, and keep unknown fields unknown. Track sequence gaps, malformed
records and initialization/recovery state explicitly. Use synthetic fixtures for
automated tests; do not add real captures, real messages, source filenames or private
metadata to Git.

Do not call a partial stream a valid historical book unless initialization and
continuity have been established. If justified, proceed in bounded steps: transport
reader, selected event decoding, normalized local output, integrity counters, then
book reconstruction. Keep all data-derived outputs and detailed findings outside the
checkout. Keep causal observation snapshots separate from subsequent execution trades;
policy features must not include future execution information.

Before any publication, inspect every staged file and every commit to be transmitted.
Never push financial data, source-specific metadata, paths, results or derived artifacts,
even to a private repository. Do not access or modify the official university repository.

Do not implement feature training, a trading environment, C-PPO or strategy evaluation
until reliable source semantics, book validity and both data paths are established.

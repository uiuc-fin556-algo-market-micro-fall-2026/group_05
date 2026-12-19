# Agent and contributor handoff

This is UIUC FIN 556 Fall 2026 Group 5: inventory-aware reinforcement learning
market making. Read these before substantive development: README.md, AGENTS.md,
docs/architecture.md, docs/data_sources.md, docs/roadmap.md and
docs/implementation_status.md. Also read docs/course_requirements.md for missing
formal requirements. The approved group proposal and syllabus were not supplied.

## Current boundary

Part 1 is implemented for pcapmbo 0.1.0 with five validated XNAS dates and AAPL,
NVDA, and TSLA order-level events, reconstructed LOBs, separate trade tapes, causal
snapshots, and aggregate manifests. The Python ITCH implementation remains a
reference/fallback. April 7 has clean book checks and all files processed but no
observed end-of-session marker; do not claim verified session closure. Exact Parquet
contracts and results are in `docs/PART1_HANDOFF.md` and `docs/PART1_VALIDATION.md`.

Since that handoff, Part 2 (queue-aware execution, `docs/execution_model.md`,
`docs/queue_analysis.md`) and Part 3 (model, training and evaluation,
`docs/model_alignment.md`, `docs/results/final_tables.md`) have been implemented; the
README summarizes the empirical results. The original design reference described a BTC/USDT market maker; preserve its separation
of book observations from later trades used for execution, its provisional CNN/attention
features, inventory state and two normalized quoting actions. Its exact C-PPO and model
code are unverified. Settings remain research assumptions, not market constants.

Intended layers: Market Data → Order Book → Features → Environment → Policy →
Evaluation, with a distinct future-trade execution path into the environment.
Environment owns accounting and fills; policy owns quote choices. Source-specific
readers and reconstruction must preserve differences in event semantics and depth.
No universal schema or dummy component implementation is needed yet.

Do not infer exact instruments, clock availability, completeness or research suitability
from a filename, a public project or a few representative packets. GLBX/CME SBE support
requires matching the historical schema and message semantics.

## Non-negotiable project rules

1. Never commit or push raw university financial data.
2. Never expose credentials, including in commands, URLs, logs or chat.
3. Use only authorized data sources and explicitly permitted directories/servers.
4. Preserve nanosecond precision with integers, never floating-point timestamp conversion.
5. Do not guess undocumented exchange message semantics.
6. Do not assume samples represent the full dataset or valid initialized sessions.
7. Avoid look-ahead bias; fit transforms and supervised models on training data only.
8. Keep observations separate from future execution information.
9. Keep dataset paths configurable and local; never publish actual machine paths.
10. Distinguish exchange, capture and availability time; verify clock domains locally.
11. Verify data integrity before empirical analysis.
12. Never fabricate research results or transfer reference performance claims here.
13. Clearly distinguish synthetic unit tests from empirical experiments.
14. Do not overwrite teammate work; inspect Git state before edits.
15. Run tests and lint after modifying implemented components.
16. Document important generic architectural decisions and their uncertainties.
17. Follow course academic-integrity and data-use policies; public code is not automatic
    permission to copy, and no repository license has been chosen yet.
18. Before transmitting restricted data OR metadata to an external AI service, verify
    authorization. Local file access does not establish transmission permission.
19. Do not access or modify the official course repository without a new explicit
    instruction. Phase 1's read-only review does not authorize future writes.
20. Implement incrementally; do not attempt every remaining phase simultaneously.
21. Never commit or push raw PCAPs, actual packet/message payloads, row-level decoded
    records, bulk processed datasets, historical snapshot/trade files or credentials.
    Code, format descriptions, schemas, permitted metadata, aggregate findings,
    validation statistics, summary figures and reproduction instructions may be
    published when allowed by university and data-license rules. Keep actual data and
    generated datasets outside Git; review metadata for private paths and identifiers.
    Permission to publish findings does not authorize transmitting restricted records
    to an external AI service. Use authorized local scripts and approved diagnostics;
    verify permission before sending any restricted data or metadata to an AI service.
22. Review every staged file and its content before any push; ignore rules alone cannot
    prevent leaks. Never use Git LFS for restricted information or force-push.

## Coding and checks

Python >=3.10, src layout, standard-library runtime (plus tomli on Python 3.10), frozen
dataclasses and explicit validation. Decimal prices/quantities are reference arithmetic;
verified exchange wire values remain exact integers in the data layer. Missing information
stays None. TOML uses
quoted decimal strings, strict keys and config-relative paths. Only the three documented
path variables override it. No automatic .env loading or database connection exists.

Activate an approved environment, then run `make lint`, `make test`, `make doctor`.
Use `make format` for Ruff fixes/formatting. Test actual boundary behavior with small
invented fixtures, not implementation-mirroring or private-data fixtures. CI is configured
for Linux/macOS and Python 3.11–3.13; report which checks actually ran. Never state that
remote CI passed without inspecting its result. Add dependencies only when necessary;
future data, ML and visualization packages are documented candidates, not installed extras.

## Guacamole handoff

Guacamole is remote access, not a dataset specification. Clone the personal repository,
create an isolated environment, install permitted dependencies, run checks and read
docs/vm_setup.md. Run `marketmaker replay-itch --help` for the implemented XNAS
pipeline. Inspect only authorized roots, do not infer semantics from filenames, and
keep actual datasets outside the checkout. GLBX decoding remains unsupported until a
matching CME SBE schema and template set is available.

# Agent and contributor handoff

This is UIUC FIN 556 Fall 2026 Group 5: inventory-aware reinforcement learning
market making. Read these before substantive development: README.md, AGENTS.md,
docs/architecture.md, docs/data_sources.md, docs/roadmap.md and
docs/implementation_status.md. Also read docs/course_requirements.md for missing
formal requirements. The approved group proposal and syllabus were not supplied.

## Current boundary

The foundation implements configuration, value types, arithmetic, setup CLI and a
generic bounded metadata inventory command, with synthetic tests and tooling. The
inventory does not read file contents. There is no exchange data ingestion,
reconstructed book, feature model, simulator, strategy, training or empirical
evaluation. The original design reference described a BTC/USDT market maker; preserve its separation
of book observations from later trades used for execution, its frozen CNN/attention
features, inventory state and two normalized quoting actions. Its exact C-PPO and
model code are unverified. Settings remain provisional, not market constants.

Intended layers: Market Data → Order Book → Features → Environment → Policy →
Evaluation, with a distinct future-trade execution path into the environment.
Environment owns accounting and fills; policy owns quote choices. Source-specific
readers and reconstruction must preserve differences in event semantics and depth.
No universal schema or dummy component implementation is needed yet.

Future authorized sources may include compressed exchange packet captures,
structured tick exports and financial databases. Exact representative source
identities and observed metadata are private and absent from this repository.
Do not infer the actual research dataset, clocks, message templates or available
instruments from a filename, a public project or prior example.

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
21. The owner's latest privacy instruction is stricter than ordinary Git hygiene:
    **nothing about the private financial data may be pushed to GitHub, even privately.**
    This includes records, excerpts, filenames, dates, symbols, observed metadata,
    inventories, private paths, derived artifacts, results and model checkpoints.
    Store detailed inventories and discovery notes outside this checkout locally.
    Publish only code, independently generated synthetic fixtures, generic configuration
    and generic project documentation. No GitHub issues/PRs/comments containing data.
22. Review every staged file and its content before any push; ignore rules alone cannot
    prevent leaks. Never use Git LFS for restricted information or force-push.

## Coding and checks

Python >=3.11, src layout, standard-library runtime, frozen dataclasses, explicit
validation. Decimal prices/quantities are reference arithmetic; source-specific units
and performance choices require evidence. Missing information stays None. TOML uses
quoted decimal strings, strict keys and config-relative paths. Only the three documented
path variables override it. No automatic .env loading or database connection exists.

Activate an approved environment, then run `make lint`, `make test`, `make doctor`.
Use `make format` for Ruff fixes/formatting. Test actual boundary behavior with small
invented fixtures, not implementation-mirroring or private-data fixtures. CI is configured
for Linux/macOS and Python 3.11–3.13; report which checks actually ran. Never state that
remote CI passed without inspecting its result. Add dependencies only when necessary;
future data, ML and visualization packages are documented candidates, not installed extras.

## Next session on Guacamole

Guacamole is remote access, not a dataset specification. Clone the private personal
repository using approved authentication, create an isolated Python environment,
install permitted dependencies, run checks and read docs/vm_setup.md. Use
docs/phase2_codex_prompt.md for Phase 2. Confirm authorized directories and external-AI
permissions first; then inspect environment and locally inventory actual datasets,
protocols, databases, parsers, timestamps, sides, completeness and initialization.
Do not start large-scale ingestion before selecting and validating a suitable source.
Keep all source-specific findings outside GitHub. The VM, resources and paths remain
unverified; no VM access occurred in Phase 1.

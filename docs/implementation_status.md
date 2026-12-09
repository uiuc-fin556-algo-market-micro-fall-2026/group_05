# Implementation status

Foundation and bounded Phase 2 tooling. Updated 2026-12-09.

## Implemented and tested

- Installable Python >=3.10 package; Python 3.10 uses conditional `tomli`, while
  Python 3.11+ uses standard-library TOML parsing.
- Strict validated TOML config; configurable paths, seed, logging, device request,
  timing, feature dimensions and optional instrument/risk metadata; path overrides.
- Immutable instrument, separate optional nanosecond clocks, trade and top-of-book
  value types with validation. Missing aggressor/sequence/clock values remain absent.
- Midpoint, spread, relative spread, imbalance and microprice reference calculations.
- Read-only `doctor`, `show-config` and help CLI; configurable standard logging.
- Synthetic pytest suite and Ruff lint/format checks. See validation.md for executed
  checks and actual environment; do not interpret CI configuration as a successful run.
- Makefile, bootstrap/preflight scripts and data/credential ignore safeguards.
- Bounded metadata-only inventory command for an explicitly supplied directory;
  details go to an explicit destination outside the checkout. It does not read file
  contents or interpret exchange formats.
- Synthetic-tested streaming classic-PCAP reader for uncompressed, gzip, and zstd
  inputs, with integer nanosecond timestamps and bounded packet reads. It does not
  decode network or exchange protocols.

## Documented but not implemented

Source adapters, normalized exchange-event contracts, book reconstruction, snapshot
production, feature pipeline, encoder/pretraining, environment, quote lifecycle, fills,
position/cash accounting, strategies, C-PPO, evaluation and experiment tracking.
No empty component packages are counted as implemented features.
CI passed all six macOS/Linux jobs on Python 3.11–3.13 for foundation commit
75038db; see validation.md. The private personal remote is created on main and
that commit was independently verified through GitHub. No official course writes occurred.

## Phase 2 discovery boundary

A bounded private inventory and representative packet/container checks were run after
the owner identified an authorized data root. The generic reader was also exercised
against a small local sample. Detailed source-specific results remain in the owner's
private workspace and are not part of this repository. No full-session integrity check,
validated instrument selection, exchange event decoder, initialized book, normalized
event output, or research-ready observation/execution dataset has been established.
An existing local parser candidate was inspected read-only; it is not established as an
approved course tool or reusable licensed dependency.

## Future research work

Causal labels and splits, feature normalization/backbone training, cached embeddings,
execution realism, reward calibration, baselines, RL training, statistical comparisons,
sensitivity analysis, final report and presentation. No empirical result exists here.

## Open questions

Formal approved proposal and rubric; mandatory course tools; exact C-PPO algorithm,
losses and code; pretrained model availability/rights; suitable independent validation;
quote timing and fill assumptions; quantity limits, costs and liquidation treatment.
Only four named source attachments were supplied despite the request's approximately
23-reference estimate. No teammate implementation was provided or discarded.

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

## Documented but not implemented

Source adapters, normalized exchange-event contracts, book reconstruction, snapshot
production, feature pipeline, encoder/pretraining, environment, quote lifecycle, fills,
position/cash accounting, strategies, C-PPO, evaluation and experiment tracking.
No empty component packages are counted as implemented features.
CI passed all six macOS/Linux jobs on Python 3.11–3.13 for foundation commit
75038db; see validation.md. The private personal remote is created on main and
that commit was independently verified through GitHub. No official course writes occurred.

## Pending data discovery

Authorized VM paths and policies, primary exchange/instrument, historical coverage,
database engine/schema, course parsers, protocol versions, market-by-order vs price,
book initialization/recovery, timestamp meanings and availability, quantity/price
scales, tick/multiplier, trade-side evidence and source completeness. The authorized
data root was not available in this session; no source protocol, timestamp semantics,
instrument coverage, parser availability, book initialization or primary source was
established. Record actual findings privately outside GitHub.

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

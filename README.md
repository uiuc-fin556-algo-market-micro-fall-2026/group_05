# FIN 556 Group 5: inventory-aware market making

UIUC FIN 556, Fall 2026. The research objective is to evaluate simulated market-making
profitability for an inventory-aware reinforcement-learning agent using historical
NASDAQ market data. This repository implements **Part 1 only**; no simulator, policy,
training run, or empirical profitability result is claimed.

## Team boundaries and current status

| Part | Responsibility | Status |
| --- | --- | --- |
| 1. Market data | Decode NASDAQ TotalView-ITCH, reconstruct displayed order books, validate and publish local Parquet inputs | Implemented for five dates and AAPL/NVDA/TSLA with pcapmbo primary |
| 2. Execution | Order queue position, hypothetical order lifecycle, execution and fills | Teammate implementation |
| 3. RL and evaluation | Features, training, strategies, profitability, limitations | Teammate implementation |

Part 1 handoff data is private and stays in the approved university environment. Four
dates have verified session coverage; April 7 has clean book-integrity checks and all
available files processed, but no observed end-of-session marker. It remains flagged
as incomplete session coverage. See [validation details](docs/PART1_VALIDATION.md).

```mermaid
flowchart LR
    D[Authorized NASDAQ data] --> A[pcapmbo adapter]
    A --> B[Order-level events and reconstructed LOB]
    B --> S[Causal snapshots]
    S --> F[Part 3 features and policy observation]
    P[Part 3 policy] -->|quotes| E[Part 2 environment]
    E -->|observation and inventory| P
    A --> T[Separate later-trade tape]
    T -->|execution path only| E
    E --> V[Part 3 evaluation]
```

## Why pcapmbo

`pcapmbo[arrow]==0.1.0` is the primary backend because it provides a streaming,
order-level decoder and Arrow batches suited to these large captures. The integration
uses its version-pinned stream adapter to retain decoder statistics unavailable from
the public iterator. The project's Python ITCH parser/reconstructor remains a
synthetic-tested reference/fallback; it is not used to regenerate the completed
five-date dataset. See [source limitations and data contract](docs/PART1_HANDOFF.md).

## Install and verify

Python 3.10+ is supported. Install the pinned market-data backend for replay and PyArrow
dataset access; parser/library components outside the primary market-data path use the
standard library. Ruff and pytest are development dependencies.

```bash
git clone https://github.com/amaank3/fin556-group5-market-making.git
cd fin556-group5-market-making
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,market-data]"
make PYTHON=.venv/bin/python lint test doctor
```

For the Guacamole VM with restricted network access, obtain the approved offline
wheelhouse and install without bypassing network controls:

```bash
python -m pip install --no-index --find-links /APPROVED_WHEELHOUSE \
  -e ".[dev,market-data]"
```

The wheelhouse must include build requirements and compatible wheels for the VM's
Python/platform. Do not install into shared system Python or commit the environment.

## Generate the Part 1 datasets

The completed local run covers 2025-03-18, 03-19, 03-21, 04-07, and 04-25, with
AAPL/NVDA/TSLA, top 10 levels, and a 10-second snapshot grid. It produced 179,009,116
MBO rows, 5,744,928 normalized trades, and 86,385 suitable snapshots in about 4.33 GiB
across date directories. These are measured local data-generation totals, not trading
results. Keep source and output paths outside the checkout.

```bash
export AUTHORIZED_DATA_ROOT=/path/to/approved/data
export PRIVATE_OUTPUT_DIR=/path/to/approved/private/output
marketmaker build-mbo --root "$AUTHORIZED_DATA_ROOT" \
  --output "$PRIVATE_OUTPUT_DIR" \
  --dates 20250318 20250319 20250321 20250407 20250425 \
  --symbols AAPL NVDA TSLA --depth 10 --sample-seconds 10 \
  --batch-size 100000 --workers 2
```

Choose dates with `--dates`, instruments with `--symbols`, and date-process
concurrency with `--workers`. Each process owns one date and its independent books;
events within each date are consumed chronologically. Start with two workers and
follow university resource-use rules. Use a **new output root** for a full replay: the
CLI refuses an existing selected `date=YYYY-MM-DD` directory in serial and parallel
modes, so interrupted partial output is not accidentally resumed or mistaken for a
complete date. Each date gets its own validation report and manifest; root manifest
summarizes validated date outputs. `--file-limit N` is for an incomplete smoke run only.

The one full replay is complete. Do not rerun it merely to exercise the code. Confirm
each private per-date manifest before downstream use; see [aggregate validation](docs/PART1_VALIDATION.md).

## Teammate starting points

- **Part 2:** Start with [`docs/PART1_HANDOFF.md`](docs/PART1_HANDOFF.md), the
  `mbo_events` schema, and its runnable batch-stream example. Replay events from the
  verified start to seed order queue state. Apply each resting-order `C` exactly once;
  `T`/`F` are informational, and the separate trade tape is for later execution
  matching only. Do not implement from L2 snapshots alone if exact queue priority is
  required.
- **Part 3:** Use the same handoff's snapshot schema/loading example. The provisional
  design (10 levels, 10-second decisions, 50-snapshot history, CNN/self-attention,
  192 embedding, inventory input, two normalized quote actions, 30 steps) is a set of
  research assumptions, not exchange facts. Chronological train/validation/test dates
  are recommended there, not finalized by the team.

No windows or episodes should cross dates, split boundaries, sessions, or invalid
intervals. Fit normalization on training dates only. Keep future trade information out
of policy observations. April 7 lacks verified session-end coverage and has no proven
actual policy-availability clock; respect both limitations.

## Data use and access

Never commit or push raw captures, packet payloads, decoded rows, Parquet datasets,
historical trades/snapshots, credentials, or private paths. Do not send restricted data
or metadata to external services. The current VM account has no visible course group
membership or approved writable group workspace. Ask the university administrator for
an explicitly authorized group-owned path, access list, ACL/quota/backup setup, and
data-sharing approval before sharing generated files. See the handoff for the exact
request. If teammates cannot obtain authorized shared access, they can independently
generate the same dates using the command above and their own approved data access.

## Project references

- [Part 1 data contract and Part 2/3 instructions](docs/PART1_HANDOFF.md)
- [Measured five-date validation](docs/PART1_VALIDATION.md)
- [Architecture](docs/architecture.md)
- [Data sources and fallback parser](docs/data_sources.md)
- [Implementation status and scope](docs/implementation_status.md)
- [Course requirements and uncertainties](docs/course_requirements.md)
- [Research methodology](docs/research_methodology.md)
- [VM setup](docs/vm_setup.md)
- [Roadmap](docs/roadmap.md)
- [Contributor/data-use rules](AGENTS.md)

GLBX/CME decoding is unsupported without the matching historical SBE schema and
verified message semantics. No repository license has been chosen. Confirm university
data-use and course policies before sharing permitted metadata or adding components.

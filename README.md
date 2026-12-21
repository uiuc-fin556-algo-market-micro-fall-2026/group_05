# FIN 556 Group 5: reinforcement-learning market making on order-level Nasdaq data

UIUC FIN 556 (Algorithmic Market Microstructure), Fall 2026.

## Acknowledgments

We thank **Databento** for providing the market data used in this project, and we
especially thank **AMD** and **Supermicro** for the computing equipment that made it
possible to process data at this scale. We also thank Professor David Lariviere for the
course, the lab environment and the guidance on working with exchange data.

## Summary

A 2023 paper (Guo, Lin and Huang, *Market Making with Deep Reinforcement Learning from
Limit Order Books*, arXiv 2305.15821) reports that reinforcement-learning (RL) agents
beat classic market-making rules on Shenzhen stocks. Its simulator fills a quote when
the opposite price crosses it and has no queue position. We rebuilt the Nasdaq order
book order by order from raw packet captures, put every simulated quote at the back of
the real price-time queue, and tested the paper's claims one by one on NVDA and INTC.

**Finding.** Under an order-level queue simulation, the paper's RL market maker earns
the same average profit as a well-calibrated Avellaneda-Stoikov formula with less risk:
about 30% less profit variability and roughly half the inventory. Every dollar either
one makes comes from queue priority in a large-tick stock, which the paper's fill rule
cannot see. That profit also depends on cancelling instantly: with a 5 ms delay the
agent loses money on all four test days.

![Same strategy, same episodes, two fill assumptions](docs/results/figures/fill_assumption_both.png)

The same strategy on the same episodes: only the fill assumption changes. On INTC the
common shortcut ("filled whenever a trade prints at our price") hides a real profit; on
NVDA's crash day it turns real losses into profits. The error has no fixed sign, so no
single haircut corrects it. Seeing this requires order-level (Level 3) data.

## Team

| Member | Part | Responsibility |
| --- | --- | --- |
| Amaan Khan | 1. Market data | Decode Nasdaq TotalView-ITCH from packet captures, rebuild the order book order by order, validate and publish the local Parquet datasets |
| Ching-Hao Chang | 2. Queue | Queue analysis on real sessions, fill-rule comparison, tape-building performance on the shared machine |
| Chia-Chun (Lambert) Hsu | 3. Model and evaluation | Queue-aware execution layer, integration of the RL model, training, benchmarks, performance and limitations |

Biographical and contact information:

- **Amaan Khan** — Master of Computer Science at the University of Illinois Urbana-Champaign;
  B.S. in Information Sciences with a minor in Computer Science at the University of Illinois
  Urbana-Champaign (2025). Contact: [amaank3@illinois.edu](mailto:amaank3@illinois.edu).
  GitHub: [amaank3](https://github.com/amaank3).
- **Ching-Hao Chang** — M.S. Financial Engineering, University of Illinois
  Urbana-Champaign (December 2026); B.B.A., National Taiwan University. Contact:
  [cc202@illinois.edu](mailto:cc202@illinois.edu). GitHub:
  [araschang](https://github.com/araschang).
- **Chia-Chun (Lambert) Hsu** — M.S. Financial Engineering, University of Illinois
  Urbana-Champaign (December 2026); B.S. Computer Science, National Taiwan University
  of Science and Technology. GitHub: `Hsu47`.

Demo video: `fin556_fall2026_grp05_5_min_demo.mp4` in the course Box folder.

## How the pieces fit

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

1. **Part 1** turns packet captures into order-level events, a trade tape and causal
   order-book snapshots.
2. **Part 2** replays those events into a tape per symbol and session, and answers one
   question: if we had rested a quote at this price at this time, how many shares would
   we have received? Our order joins the back of the real queue and fills only after
   the displayed orders ahead of it have traded or cancelled.
3. **Part 3** trains the paper's agents in that environment and compares them with rule
   policies on days the agents never saw.

Observations and later executions are kept on separate paths, so a policy never sees
the future. Normalization parameters are fitted on training dates only.

## Data

- Source: Nasdaq TotalView-ITCH packet captures on the course lab machine, 61 trading
  days from February to April 2025. Raw captures and every row-level file stay on that
  machine; this repository holds code, schemas, aggregate statistics and figures only.
- Part 1 dataset: five dates (2025-03-18, 03-19, 03-21, 04-07, 04-25) for AAPL, NVDA
  and TSLA: 179,009,116 order-level rows, 5,744,928 trades, 86,385 snapshots
  ([validation](docs/PART1_VALIDATION.md)).
- Part 3 experiment: NVDA and INTC on eleven dates built with the same Part 1 command,
  split in time order:

| Use | Dates (2025) | Role |
| --- | --- | --- |
| Train | 03-18, 03-19, 03-21, 03-24, 03-25 | The only days the models learn from |
| Validate | 03-27, 04-02 | Choosing model checkpoints and the formula's parameters |
| Test | 04-10, 04-22, 04-25 | Scored once, after every choice was made |
| Stress day | 04-07 (tariff sell-off) | Reported apart, never averaged with the others |

Eleven of 61 days is a small sample. Six February and March dates failed to rebuild
and are not included, so the dates were not chosen at random.

## Part 1: market data

`pcapmbo[arrow]==0.1.0` is the primary backend because it provides a streaming,
order-level decoder and Arrow batches suited to these large captures. The integration
uses its version-pinned stream adapter to retain decoder statistics unavailable from
the public iterator. The project's Python ITCH parser/reconstructor remains a
synthetic-tested reference/fallback; it is not used to regenerate the completed
five-date dataset. See [source limitations and data contract](docs/PART1_HANDOFF.md).

Four dates have verified session coverage; April 7 has clean book-integrity checks and
all available files processed, but no observed end-of-session marker, and remains
flagged as incomplete session coverage. See
[validation details](docs/PART1_VALIDATION.md).

## Part 2: queue and execution

Details: [execution model](docs/execution_model.md) and
[queue analysis](docs/queue_analysis.md).

- Every tape is checked level by level against the Part 1 snapshots. On all 15
  symbol-days of the Part 1 dataset, 2,341 of 2,341 decision rows matched with 0
  mismatches.
- Three interchangeable fill rules score the same quotes: `queue` (order-level
  price-time priority), `touch` (filled when a trade prints at our price) and `cross`
  (the paper's rule: filled when the opposite price crosses the quote).
- At a 10-second decision step on AAPL, NVDA and TSLA, the queue rule fills within 2.5
  points of the touch rule, but the fills it removes are the benign ones, so `touch`
  overstates fill quality more than fill count. `cross` halves the fill rate and keeps
  only the most toxic fills (minus 6 to minus 20 cents per share one minute later).
- Joining the best price every 10 seconds loses more to adverse selection than the
  half spread it earns. A profitable policy has to choose where and when to queue.

## Part 3: model and results

Full tables: [docs/results/final_tables.md](docs/results/final_tables.md). Aggregates
behind them: `docs/results/final_INTC.json`, `docs/results/final_NVDA.json`. How the
model follows the paper and where it departs on purpose:
[model alignment](docs/model_alignment.md).

**Setup.** The paper's attention network (Attn-LOB, 176,320 parameters) reads the last
50 order-book states and is pre-trained to predict the next price move. Its 64 outputs,
plus inventory and elapsed time, feed two agents from the paper: D-DQN, which picks one
of eight quote settings, and C-PPO, which outputs a continuous quote. One decision every
10 order-book events; 100 shares per quote; inventory cap 1,000 shares; no fees or
rebates. The benchmark is Avellaneda-Stoikov (AS) with volatility measured from the
same day's past data and two parameters chosen on the validation dates. Profit is in
USD per episode (2,000 decisions on INTC, about 4 to 13 minutes).

**The paper's claims on Nasdaq** (queue fills; test days 04-07 stress / 04-10 / 04-22 /
04-25):

| Claim in the paper | Verdict | Evidence |
| --- | --- | --- |
| The network predicts the next move | Partly | It predicts, but no better than one number, the top-of-book size imbalance: pooled test correlation 0.322 vs 0.315 on INTC, 0.284 vs 0.271 on NVDA |
| Continuous actions (C-PPO) beat discrete (D-DQN) | Reversed | Selected C-PPO: −0.22 / −0.21 / +0.02 / −0.68 while barely trading; selected D-DQN: +6.04 / +6.53 / +5.82 / +8.23 |
| RL beats Avellaneda-Stoikov | Tie on profit, ahead on risk | D-DQN minus calibrated AS on the same episodes: +1.77 ± 0.97 / −1.64 ± 1.05 / +1.21 ± 1.02 / −0.21 ± 1.82. Mean profit divided by its standard deviation per episode: 0.75 / 0.87 / 0.89 / 1.08 against 0.40 / 0.70 / 0.57 / 0.74 |
| RL beats simple rules | Partly | Beats random quoting by 8.63 to 17.47; average profit is below a fixed quote one tick behind the best price, but that rule carries six times the variability and about eight times the inventory |
| Agents are profitable | Partly | INTC D-DQN is positive on all four days; on NVDA both agents learn to stop quoting |
| Robust to latency | No | With 5 ms latency D-DQN goes from +6.04 / +6.53 / +5.82 / +8.23 to −5.28 / −0.27 / −0.72 / −4.77 |
| The `cross` fill rule is adequate | No | 0 shares filled for every INTC policy on every day at this decision frequency |

**RL training needed model selection.** Trained as the reference code does, the
validation score of one D-DQN run moved between −0.11 and +5.43 during training, and
three seeds gave three different results (test-day means from +0.29 to +9.03). Scoring
the agent on the validation dates during training and keeping the best checkpoint,
across twelve candidates, gave a model that was profitable on every test day.

**INTC, USD per episode, queue fills:**

| Policy | 04-07 stress | 04-10 | 04-22 | 04-25 |
| --- | --- | --- | --- | --- |
| D-DQN, selected on validation | +6.04 ± 0.76 | +6.53 ± 0.83 | +5.82 ± 1.19 | +8.23 ± 1.41 |
| D-DQN, reference training (3 seeds, mean) | +1.58 | +3.70 | +3.11 | +5.65 |
| AS, calibrated | +4.27 ± 1.01 | +8.17 ± 1.30 | +4.62 ± 1.47 | +8.44 ± 2.12 |
| Fixed quote one tick behind the best price | +5.89 ± 5.35 | +11.25 ± 3.30 | +1.41 ± 4.41 | +24.39 ± 8.74 |
| Random quoting | −11.43 | −2.78 | −2.81 | −2.28 |

**Where the profit comes from.** 91% to 97% of the selected D-DQN's fills are earned by
waiting in the queue, and the price is 0.28 to 0.50 ticks in its favor after a fill.
Every profitable policy on INTC ends up quoting about one tick behind the best price.
**Where RL is ahead: risk.** Pooled over the four test days (USD per episode):

| Policy | Mean profit | Standard deviation | Mean / standard deviation | Mean absolute inventory (lots, by day) |
| --- | --- | --- | --- | --- |
| D-DQN, selected on validation | 6.43 | 7.69 | 0.84 | 0.22 to 0.30 |
| AS, calibrated | 6.06 | 11.02 | 0.55 | 0.36 to 0.68 |
| Fixed quote one tick behind the best price | 9.23 | 45.31 | 0.20 | 1.51 to 2.53 |

The ratio is higher for D-DQN than for calibrated AS on each of the four test days and
on both validation days. It was not tested for statistical significance.

**With a 5 ms delay the ranking reverses.** Same policies, same episodes, queue fills,
every order and cancel delayed by 5 ms (USD per episode):

| Policy | 04-07 stress | 04-10 | 04-22 | 04-25 | Pooled, 0 ms | Pooled, 5 ms |
| --- | --- | --- | --- | --- | --- | --- |
| D-DQN, selected on validation | −5.28 ± 0.89 | −0.27 ± 0.61 | −0.72 ± 0.82 | −4.77 ± 1.53 | 6.43 | −3.05 |
| AS, calibrated | −0.92 ± 1.00 | +1.97 ± 0.79 | −0.90 ± 1.21 | −3.35 ± 2.01 | 6.06 | −0.26 |
| Fixed quote one tick behind the best price | +6.97 ± 3.74 | +6.08 ± 2.10 | +0.11 ± 2.79 | +9.04 ± 6.75 | 9.23 | 6.10 |
| Random quoting | −25.96 | −14.07 | −10.66 | −14.20 | −6.53 | −18.91 |

At zero latency a policy that moves its quote escapes at once. With a delay the old
quote is still in the book when the market reaches it: the share of the agent's fills
earned by waiting in the queue drops from 91%–97% to 65%–86%, and the price ten
decisions after a fill goes from 0.28–0.46 ticks in its favor to between −0.17 and
+0.02. The two
policies that react to the book lose their profit; the rule that only follows the mid
keeps about two thirds of it. The agent was trained with zero latency, so this measures
a policy used outside the conditions it learned in, not what RL could do if trained
with the delay.

**What the fill assumption changes** (same policy, same episodes):

| Case | Queue fills | Touch fills | Difference |
| --- | --- | --- | --- |
| INTC, selected D-DQN, four test days | +6.04 / +6.53 / +5.82 / +8.23 | −1.82 / −0.22 / +0.10 / −0.31 | −5.72 to −8.54, each more than 4 standard errors |
| NVDA 04-07, calibrated AS | −18.69 | +11.79 | +30.48 ± 5.52 |
| NVDA 04-07, random quoting | −15.34 | +10.76 | +26.10 ± 3.42 |

**Two stocks, two answers.** INTC has a large tick relative to its price, and a quote joining the
best price has roughly 2,000 to 9,000 shares ahead of it; being early in that queue is
worth money. NVDA has a tick under 1 basis point and a few hundred to about 1,300 shares
ahead; no rule
policy is reliably profitable there, and the agents learn to stay out. That holds for
the reference training and after the same checkpoint selection used on INTC (four
candidates). On the three ordinary test days the selected agents trade 13 to 139 shares
per episode and end within a dollar of zero (C-PPO +0.58 / +0.07 / −0.83, D-DQN −0.02 /
−0.13 / −0.21). On the crash day they lose −3.18 and −3.54 against −18.69 for
calibrated AS (paired difference +15.51 ± 3.51 and +15.14 ± 3.83).

With a 5 ms delay on NVDA, calibrated AS goes from −18.69 / −2.73 / +3.38 / +0.59 to
−96.05 / −31.44 / −13.00 / −16.07. The selected agents lose −44.25 and −50.51 on the
crash day and between −3.73 and +0.01 on the other three days. On the crash day one
decision lasts about 4 ms on average, which is shorter than the delay, so a quote is
often already stale when it reaches the book.

## Limitations

- On average profit it is a tie with calibrated AS, and the agent is below the simplest
  rule that quotes one tick back. Its advantage is lower risk, and that advantage was
  not tested for statistical significance.
- Four test days, one of them a crash day. Standard errors treat episodes as
  independent; the real unit is the day.
- The model was selected from twelve candidates with ten checkpoints each on two
  validation days. The test days were scored once, for the selected model only.
- Decision frequency, the INTC quote limits and the predictor variant were fixed while
  looking at 04-07 and 04-25. The cleanest test days are 04-10 and 04-22.
- With a 5 ms delay the selected agent loses money on all four test days and
  calibrated AS falls to about zero; only the fixed one-tick-back rule stays positive.
  The tie on profit and the lower risk hold at zero latency only. One latency value was
  tested and the agent was not retrained with latency.
- The 5 ms figures in earlier versions of this README (D-DQN +2.32 / +1.92 / +0.62 /
  +0.57) were wrong. The simulator booked a fill of the old, not yet cancelled quote at
  the price of the new quote, which hid the cost of latency. The error was found
  because random quoting became profitable under latency, was fixed on 2026-12-20, and
  every 5 ms result was re-scored. Zero-latency results were not affected.
- Our 100 shares do not move the market in the simulation: no impact, historical
  cancels unchanged, no fees or rebates.
- The book is Nasdaq only, not the consolidated market.
- C-PPO did not learn a useful policy, and pre-training the network gave no measurable
  benefit to the agents in an early small experiment.
- NVDA model selection used four candidates (twelve on INTC). The selected NVDA agents
  barely trade, so NVDA says little about how well RL quotes when it does trade.

## Future work

- Give the agent its own queue position as an input, which only Level 3 data provides.
- Extend from eleven days to the full three months, and to more large-tick stocks.
- Retrain with latency in the loop, and add fees, rebates and market impact.
- Diagnose the six dates that failed to rebuild.

## Reproduce

Python 3.10+ is supported. Install the pinned market-data backend for replay and
PyArrow dataset access; parser/library components outside the primary market-data path
use the standard library. Ruff and pytest are development dependencies.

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

### Generate the Part 1 datasets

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

Confirm each private per-date manifest before downstream use; see
[aggregate validation](docs/PART1_VALIDATION.md).

### Tapes and queue analysis (Part 2)

```bash
python -m marketmaker.execution.build_tape --mbo-root "$PRIVATE_OUTPUT_DIR" \
    --symbol SYMBOL --session YYYYMMDD --check-snapshots --output TAPES/SYMBOL_YYYYMMDD.json.gz
python -m marketmaker.execution.queue_analysis --tapes TAPES --output stats.json
python scripts/plot_queue_analysis.py --stats stats.json --out FIGURES
```

### Final experiment (Part 3)

Training needs NumPy, PyTorch and the `paper_replication` package (the reference
implementation of the paper's agents from the team member's earlier replication
project) on `PYTHONPATH`. Tests that need them skip when they are missing. Outputs go
to a folder outside the repository; the header of each script lists its variables.

```bash
export DATA=/path/to/part1/dataset RUNS=/path/to/private/runs
export PYTHONPATH=src:/path/to/paper_replication/src
SYMBOL=INTC scripts/run_event_experiment.sh tapes      # event tapes, checked against snapshots
SYMBOL=INTC scripts/run_event_experiment.sh pretrain   # Attn-LOB on the training dates
scripts/run_final_report.sh INTC baselines             # rule policies and the AS grid
scripts/run_final_report.sh INTC seeds                 # C-PPO and D-DQN, three seeds
scripts/run_final_report.sh INTC tune                  # candidates, validation dates only
python scripts/select_tuned.py "$RUNS" INTC            # pick one agent of each kind
scripts/run_final_report.sh INTC tuned                 # score the picked agents on test
python scripts/summarize_final.py "$RUNS" INTC --out docs/results/final_INTC.json
python scripts/final_tables.py docs/results/final_INTC.json docs/results/final_NVDA.json \
    > docs/results/final_tables.md
```

`ladder`, `latency` and `zeta` are further steps of `run_final_report.sh` (training
budget, 5 ms latency, smaller inventory penalty). Only the aggregate JSON summaries, the
tables and the figures are committed.

## Use of AI tools

- **Part 2 (queue).** Claude Code (Anthropic's coding agent) was used under the
  student's direction: profiling and reducing the memory of tape building on the shared
  machine, writing and testing the queue-analysis code and the plotting script, running
  the tape builds and the analysis on the course machine, and drafting
  `docs/queue_analysis.md`. The results and conclusions were reviewed by the student.
  Only file names, sizes and aggregate statistics were shown to the tool; packet
  contents and row-level records were not.
- **Part 3 (model and evaluation).** Claude Code (Anthropic's coding agent) was used
  throughout: writing and testing the execution-integration and model code under the
  student's direction, operating the experiments on the course machine through the
  remote desktop, building the aggregate tables and figures, and drafting this README.
  It was also asked to play critical reviewers (an auditor and a course professor) to
  challenge the results; several corrections in the Limitations section came from
  those reviews. Hypotheses, experiment design choices and conclusions were decided
  and checked by the student. Only file names, sizes and aggregate statistics were
  shown to the tool; packet contents and row-level records were not.

Contributor and data-handling rules for people and AI agents are in
[AGENTS.md](AGENTS.md).

## Data use and access

Never commit or push raw captures, packet payloads, decoded rows, Parquet datasets,
historical trades/snapshots, credentials, or private paths. Do not send restricted data
or metadata to external services. The current VM account has no visible course group
membership or approved writable group workspace. Ask the university administrator for
an explicitly authorized group-owned path, access list, ACL/quota/backup setup, and
data-sharing approval before sharing generated files. See the handoff for the exact
request. If teammates cannot obtain authorized shared access, they can independently
generate the same dates using the command above and their own approved data access.

No windows or episodes cross dates, split boundaries, sessions, or invalid intervals.
April 7 lacks verified session-end coverage; respect that limitation.

## Project references

- [Part 1 data contract and Part 2/3 instructions](docs/PART1_HANDOFF.md)
- [Measured five-date validation](docs/PART1_VALIDATION.md)
- [Execution model](docs/execution_model.md)
- [Queue analysis](docs/queue_analysis.md)
- [Model alignment with the paper](docs/model_alignment.md)
- [Final tables](docs/results/final_tables.md)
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

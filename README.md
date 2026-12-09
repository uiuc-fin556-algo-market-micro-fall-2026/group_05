# FIN 556 Group 5: Inventory-aware market making

UIUC FIN 556: Algorithmic Market Microstructure, Fall 2026, Group 5.

We are preparing to investigate whether an inventory-aware reinforcement learning
policy adapts to market conditions more effectively than heuristic and analytical
market makers. This question is provisional: no formal Group 5 proposal or grading
rubric was supplied, and no superiority claim is made.

**Status: foundation plus XNAS ITCH 5.0 data pipeline.** Configuration, streaming
classic-PCAP reading, Ethernet/IPv4/UDP and MoldUDP64 framing, schema-checked ITCH
decoding, market-by-order replay, validity-gated snapshots, a separate trade/correction
tape, and aggregate validation summaries are implemented. GLBX/CME packet framing has
been identified, but decoding is blocked on the matching SBE schema and template
semantics. No simulator, strategy, RL model, training run, or empirical result exists.

```mermaid
flowchart LR
    D[Authorized market data] --> B[Validated order book]
    B --> F[Causal features]
    F --> E[Research environment]
    P[Policy] -->|quotes| E
    E -->|observation and inventory| P
    E --> V[Evaluation]
    D -->|future trades: execution path only| E
```

## Install and check

Python 3.10+ is supported. Python 3.11+ uses standard-library TOML parsing; Python
3.10 installs the small `tomli` compatibility dependency. No GPU, Docker,
administrator privileges, or financial data are needed. The check matrix targets
3.10–3.13 on Linux and macOS.

```bash
git clone https://github.com/amaank3/fin556-group5-market-making.git
cd fin556-group5-market-making
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
make lint
make test
make doctor
marketmaker --help
marketmaker --config configs/default.toml show-config
```

The private personal remote is created and verified. If starting from the delivered local directory,
start with the virtual environment commands. `make setup` installs the same editable
package and development tools into the selected Python environment. Use
`make PYTHON=.venv/bin/python test` if the environment is not activated.
`sh scripts/bootstrap.sh` creates a virtual environment and runs tests.

## Configuration and reproducibility

TOML settings are validated, reject unknown keys, and keep unidentified instruments
and contract metadata absent. Relative paths resolve from the configuration file's
directory; with no config they resolve from the current directory. Shell variables
`MARKETMAKER_DATA_ROOT`, `MARKETMAKER_OUTPUT_ROOT`, and `MARKETMAKER_CACHE_ROOT`
override corresponding paths. `.env.example` is documentation, not an automatic
credential loader. Copy `configs/vm.example.toml` to ignored `configs/local.toml`
for machine-specific values. `doctor` is read-only; missing paths are expected.

Nanosecond clocks remain Python integers. Prices and quantities use `Decimal`;
configuration monetary values must be quoted decimal strings. Arithmetic supports
negative prices and locked books, rejects crossed books and invalid sizes, and
rejects undefined ratios. This is reference arithmetic, not a fast event engine.
The seed is stored for future use; there is no stochastic experiment to seed yet.

Future runs must record configuration, code revision, environment, and permitted local
dataset provenance. Publish only source descriptions, allowed metadata and aggregates;
keep packet captures and generated row-level events, snapshots and trades outside Git.

## XNAS replay pipeline

The supported path consumes classic PCAP or gzip/zstd-compressed classic PCAP under
`<db_pcaps-root>/xnas_pcaps/<YYYYMMDD>/`. It decodes Ethernet (including VLAN), IPv4,
UDP, MoldUDP64 and documented ITCH 5.0 messages. ITCH order prices remain integer
units of 1e-4; timestamps remain integer nanoseconds since midnight Eastern Time;
capture timestamps remain separate integer nanoseconds. Symbol-to-locate mapping comes
from ITCH Stock Directory messages. The book is valid only after a configured initial
sequence and the ITCH start-of-messages event; sequence gaps and unknown order references
invalidate it. No midstream reconstruction is marked valid.

Outputs are written only to a caller-selected directory outside the repository and data
root: `events.jsonl`, `snapshots.jsonl`, `trades.jsonl`, and `validation.json`. Snapshots
default to 10 levels and the first observed update in each 10-second bucket. Their
sequence and capture clock define an observation cutoff. Teammates may use only later
trade-tape rows for execution, grouped by transport session; aggressor side is `null`
unless separately justified. ITCH trade breaks are correction rows by match ID; cross
trades are counted but omitted from the continuous tape.

```bash
marketmaker replay-itch --root /authorized/db_pcaps --session YYYYMMDD \
  --symbol SYMBOL --output /local/outside/repo/run \
  --expected-first-sequence 1 --depth 10 --sample-seconds 10
```

Start with a bounded smoke run by adding `--packet-limit N`; its summary is explicitly
marked incomplete. See [the source and output contract](docs/data_sources.md) and
[implementation status](docs/implementation_status.md) before selecting data.

## Read next

- [Architecture and component boundaries](docs/architecture.md)
- [Course requirements and uncertainties](docs/course_requirements.md)
- [Prior work](docs/prior_work.md)
- [Generic data discovery requirements](docs/data_sources.md)
- [Roadmap](docs/roadmap.md) and [implementation status](docs/implementation_status.md)
- [VM setup](docs/vm_setup.md) and [bounded validation record](docs/validation.md)
- [Research methodology](docs/research_methodology.md)
- [Contributor and agent rules](AGENTS.md)

## Data privacy

Never commit or push raw captures, packet/message payloads, row-level decoded records,
bulk processed datasets, historical snapshots/trades or credentials. Code, format
descriptions, schemas, permitted metadata, aggregate findings, validation statistics,
summary figures and reproduction instructions may be published when allowed by
university and data-license rules. Actual datasets and generated datasets remain outside
Git. Review every staged file and unpublished commit. Publication permission does not
authorize transmitting restricted records to an external AI service; use approved local
diagnostics and verify AI-sharing permission first.

No teammate implementation was supplied. No third-party code has been copied and
no license is granted for referenced student work. Confirm team ownership and course
policy before choosing a repository license or reusing any implementation.

## References

[Professor's site](https://davidl.web.illinois.edu/),
[2025 course organization](https://github.com/uiuc-fin556-algo-market-micro-fall-2025),
[MPID latency project](https://github.com/mak1867/MPID-Latency-Tracking), and
[HFT strategies project](https://github.com/tomoyoshki/HFT-strategies).
These are contextual references; their results have not been reproduced here.

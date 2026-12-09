# FIN 556 Group 5: Inventory-aware market making

UIUC FIN 556: Algorithmic Market Microstructure, Fall 2026, Group 5.

We are preparing to investigate whether an inventory-aware reinforcement learning
policy adapts to market conditions more effectively than heuristic and analytical
market makers. This question is provisional: no formal Group 5 proposal or grading
rubric was supplied, and no superiority claim is made.

**Status: foundation plus generic discovery tooling.** Configuration, domain value
types, arithmetic, setup diagnostics, tests, development infrastructure, and a bounded
metadata-only inventory command exist. No university dataset has been inspected here.
There is no exchange ingestion pipeline, reconstructed book, simulator, trained model,
or empirical result. The supplied source architecture is a design reference, not a
reproduced implementation.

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

Future runs must record configuration, code revision, environment, seeds, permitted
local dataset provenance, and chronological splits. No financial provenance or
experiment artifacts may be published to GitHub under the owner's instruction.

## Read next

- [Architecture and component boundaries](docs/architecture.md)
- [Course requirements and uncertainties](docs/course_requirements.md)
- [Prior work](docs/prior_work.md)
- [Generic data discovery requirements](docs/data_sources.md)
- [Roadmap](docs/roadmap.md) and [implementation status](docs/implementation_status.md)
- [VM setup](docs/vm_setup.md) and [Phase 2 prompt](docs/phase2_codex_prompt.md)
- [Research methodology](docs/research_methodology.md)
- [Contributor and agent rules](AGENTS.md)

## Data privacy

**Never push financial data or anything specific to it to GitHub, including private
repositories.** This includes records, excerpts, filenames, dates, instruments,
metadata, inventories, local data paths, restricted derived outputs, model artifacts,
and source attachments. Keep any detailed inventory outside this Git repository.
Only independently generated synthetic fixtures belong in tests. Ignore rules are a
backstop, not permission to upload. Review every staged file before every push.

No teammate implementation was supplied. No third-party code has been copied and
no license is granted for referenced student work. Confirm team ownership and course
policy before choosing a repository license or reusing any implementation.

## References

[Professor's site](https://davidl.web.illinois.edu/),
[2025 course organization](https://github.com/uiuc-fin556-algo-market-micro-fall-2025),
[MPID latency project](https://github.com/mak1867/MPID-Latency-Tracking), and
[HFT strategies project](https://github.com/tomoyoshki/HFT-strategies).
These are contextual references; their results have not been reproduced here.

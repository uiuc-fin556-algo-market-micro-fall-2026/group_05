# University VM setup

No VM was accessed during Phase 1. Guacamole provides remote access to the university
machine; run commands in its terminal. Confirm approved authentication, installation,
network and AI/data policies before using hosted assistance on private material.

```bash
git clone https://github.com/amaank3/fin556-group5-market-making.git
cd fin556-group5-market-making
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
make lint
make test
make doctor
sh scripts/vm_preflight.sh
cp configs/vm.example.toml configs/local.toml
```

The private clone needs an approved credential helper or SSH authentication. Never
paste tokens into clone URLs, tracked files, logs or chat. The private
personal remote was created and its foundation commit verified during Phase 1.

Python 3.10 and newer are supported. Python 3.10 installation uses conditional
`tomli`; Python 3.11+ uses `tomllib`. Use a project environment without changing
shared system Python or requiring admin access. Do not assume outbound networking,
a GPU, package access or spare disk space. For restricted networking, ask course IT
for an approved code-transfer method and offline wheelhouse; install with
`python -m pip install --no-index --find-links /APPROVED_WHEELHOUSE -e ".[dev]"`.
The wheelhouse needs build requirements as well as development dependencies. Do not
bypass network restrictions. A permitted `git bundle` can transfer code history
without data if GitHub cloning is unavailable.

The preflight script reports OS/architecture, Python, Git availability, current-file-
system disk space and configured path existence. It does not scan datasets, discover
credentials, install software, access databases, or inspect shared directories.
`doctor` does not guarantee data access, hardware availability or data correctness.

Populate only ignored configs/local.toml or shell path overrides after the owner
identifies authorized paths. Paths resolve relative to the config directory. Do not
commit machine paths or inventories. `.env.example` is not automatically loaded.
Keep inventory files, source data and generated row-level outputs outside this checkout.
Permitted metadata and aggregate summaries may be committed when university and license
rules allow. Verify separately before sending restricted material to an external AI.

After confirming the authorized root, generate a bounded metadata inventory without
opening file contents:

```bash
marketmaker inventory --root /AUTHORIZED/DATA/ROOT \
  --output "$HOME/fin556-group5-private/inventories/current.json" \
  --max-entries 100000 --max-depth 32
```

The command refuses output paths inside the repository, does not follow symlinks, and
refuses to overwrite an existing report. Review it locally; share only permitted
aggregate findings, and verify AI-sharing authorization first.

For the XNAS pipeline, choose a locally authorized session and symbol, then run:

```bash
marketmaker replay-itch --root /AUTHORIZED/db_pcaps --session YYYYMMDD \
  --symbol SYMBOL --output /LOCAL/OUTSIDE/REPO/run --expected-first-sequence 1 \
  --depth 10 --sample-seconds 10 --packet-limit 100000
```

Check `validation.json` for sequence gaps, valid snapshot coverage, unknown references
and the incomplete-prefix flag. See README.md and docs/data_sources.md for output and
causal cutoff details. Start without `--packet-limit` only after a bounded run validates
the session and resource use.

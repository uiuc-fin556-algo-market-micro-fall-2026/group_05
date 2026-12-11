# University VM setup

Use Guacamole to access the approved university VM. Confirm approved authentication,
installation, network and data-use policies before handling the private dataset.

```bash
git clone https://github.com/amaank3/fin556-group5-market-making.git
cd fin556-group5-market-making
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,market-data]"
make PYTHON=.venv/bin/python lint test doctor
sh scripts/vm_preflight.sh
cp configs/vm.example.toml configs/local.toml
```

Use an approved credential helper or SSH authentication for the private clone. Never
paste tokens into clone URLs, tracked files, logs or chat.

Python 3.10 and newer are supported. Python 3.10 installation uses conditional
`tomli`; Python 3.11+ uses `tomllib`. Use a project environment without changing
shared system Python or requiring admin access. Do not assume outbound networking,
a GPU, package access or spare disk space. For restricted networking, ask course IT
for an approved code-transfer method and offline wheelhouse; install with
`python -m pip install --no-index --find-links /APPROVED_WHEELHOUSE -e ".[dev,market-data]"`.
The wheelhouse needs build requirements, development tools, pcapmbo 0.1.0, and
compatible PyArrow dependencies. Do not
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
marketmaker inventory --root "$AUTHORIZED_DATA_ROOT" \
  --output "$PRIVATE_OUTPUT_DIR/inventories/current.json" \
  --max-entries 100000 --max-depth 32
```

The command refuses output paths inside the repository, does not follow symlinks, and
refuses to overwrite an existing report. Review it locally; share only permitted
aggregate findings, and verify AI-sharing authorization first.

For the primary five-date Part 1 pipeline, use the reproducible command in README.md
with authorized roots and a fresh output directory. Existing date output directories
are refused in both serial and parallel modes; an interrupted date requires a new
output root. The completed dataset and aggregate report are described in
`docs/PART1_HANDOFF.md` and `docs/PART1_VALIDATION.md`.

The Python reference/fallback replay command remains available for a bounded session:

```bash
marketmaker replay-itch --root "$AUTHORIZED_DATA_ROOT" --session YYYYMMDD \
  --symbol SYMBOL --output "$PRIVATE_OUTPUT_DIR/run" --expected-first-sequence 1 \
  --depth 10 --sample-seconds 10 --packet-limit 100000
```

Check `validation.json` for sequence gaps, valid snapshot coverage, unknown references
and the incomplete-prefix flag. See README.md and docs/data_sources.md for output and
causal cutoff details. Start without `--packet-limit` only after a bounded run validates
the session and resource use.

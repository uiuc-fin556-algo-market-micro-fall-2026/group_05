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
paste tokens into clone URLs, tracked files, logs or chat. The URL is the intended
remote; confirm it exists from the local delivery handoff before cloning.

Use Python >=3.11; request an approved environment if unavailable, without changing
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
Keep inventory files and all financial information outside this checkout.

Before substantive Phase 2 work, read README.md, AGENTS.md, docs/architecture.md,
docs/data_sources.md, docs/roadmap.md and docs/implementation_status.md. Give Codex
[the Phase 2 prompt](phase2_codex_prompt.md), together with authorized discovery paths
through a permitted channel. Run discovery first, not complete ingestion or training.

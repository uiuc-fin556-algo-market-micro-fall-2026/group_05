# Development roadmap

Development is incremental. Phase 2 discovery has begun with bounded local inventory
and representative container checks; source semantics, valid sessions, and book
initialization remain unverified.

## Phase 1 — Local foundation

Review supplied references and accessible prior work; establish a personal repository,
configuration, value types, arithmetic, read-only CLI, tests, linting, CI and handoff
instructions. See implementation_status.md for the actual completion boundary.
Keep source attachments and all financial/sample-specific material outside Git.

## Phase 2 — University VM discovery

Read documentation and run existing checks. Confirm VM OS, Python, CPU/GPU, RAM, disk,
network and approved dependency installation. Use only explicitly authorized paths.
Identify local datasets, instruments, coverage, naming, compression, packet formats,
protocol versions, database engines/schemas and course-provided parsers. Verify clocks,
side semantics, sequence scopes, completeness, book initialization and usable depth.
Keep detailed inventory local outside Git. A generic bounded metadata inventory
command is available; supply only an authorized root and write its output outside the
checkout. Select a practical primary dataset and propose a verified ingestion plan
before large-scale processing. Update only generic architecture decisions in Git; do
not publish data-specific findings. The discovery gate remains open until approved
parsing tools or exact protocol schemas, clock/sequence behavior, source completeness,
and valid initialization have been established.

## Phase 3 — Ingestion and book reconstruction

Implement verified source adapters, reusing licensed/approved course tools where
suitable. Normalize events without losing clocks or unknowns, validate sequences and
corruption, reconstruct initialized books, generate snapshots and extract trades.
Validate locally against independent evidence. Details depend on Phase 2.

## Phase 4 — Research environment

Implement causal features, quote lifecycle, execution assumptions, inventory/cash
accounting, reward, fees and latency scenarios. Add fixed-spread and analytical
baselines. Validate using controlled synthetic cases before any private-data runs.

## Phase 5 — RL and empirical experiments

Verify the intended backbone and C-PPO definition. Pretrain/freeze representations
where appropriate, compare handcrafted features, train policies with chronological
splits, evaluate baselines, execution sensitivity, inventory and robustness. All
financial results and artifacts remain outside GitHub.

## Phase 6 — Final research deliverables

Complete statistical analysis, figures, interpretation, limitations, report,
presentation, contributions and reproducibility review using approved local or
university channels. Official repository work needs a new explicit instruction;
the current prohibition on publishing financial information to GitHub remains in
force unless the owner explicitly changes it. Do not infer that submission or
private visibility overrides this restriction.

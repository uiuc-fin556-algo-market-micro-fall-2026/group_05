# Phase 2 Codex handoff prompt

You are helping UIUC FIN 556 Fall 2026 Group 5 with inventory-aware RL market making.
This session is Phase 2: university VM discovery and validation, not full implementation.
The existing foundation intentionally has no parser, book engine, simulator or RL model.

First read README.md, AGENTS.md, docs/project_overview.md, docs/course_requirements.md,
docs/prior_work.md, docs/reference_inventory.md, docs/architecture.md,
docs/data_sources.md, docs/research_methodology.md, docs/roadmap.md,
docs/implementation_status.md and docs/vm_setup.md. Inspect existing code and Git state;
preserve teammate work. Run existing tests, lint and doctor using a permitted environment.

The source architecture separates causal book observations from subsequent execution
trades, uses a supervised then frozen CNN/attention representation plus inventory,
and proposes a C-PPO policy choosing center bias and spread. Its exact algorithm and
model implementation are unverified. Configuration defaults are provisional. Do not
claim reproduction or profitability, and do not assume a source, instrument or session.

Confirm authorized discovery directories with the owner when not already supplied.
Inspect OS, Python, CPU/GPU, RAM, disk, permitted dependency installation and network
constraints without system changes, filesystem-wide scans or permission bypasses.
Verify whether transmitting any private data or metadata to an external AI service is
authorized BEFORE doing so; local access is not permission for external transmission.

Within explicitly authorized locations, inventory actual data and database access
interfaces locally, determine formats, compression, protocol versions, templates,
source schemas, instrument definitions, date/session coverage, units, timestamp clock
domains, capture vs exchange vs availability time, sequences, side semantics, book
initialization and recoverability. Identify approved course parsers and verify licenses
before reuse. Database credentials must remain outside chat and tracked files. Use only
approved servers and read-only, bounded queries. No undocumented probing.

Assess quality, gaps, duplicates, depth, trading conditions and independent validation
opportunities. Do not assume earlier representative samples are the experiment dataset
or even sufficient to reconstruct a book. Select a practical primary research source
based on verified feasibility, then propose a source-specific ingestion/reconstruction
approach and unresolved questions. Do not launch large-scale processing before this
discovery gate. Do not implement later phases without separate authorization.

Keep all financial data and anything specific to it OFF GITHUB under all circumstances,
including private repositories: records, excerpts, filenames, dates, symbols, source
metadata, inventories, private paths, derived datasets, experiment outputs and model
artifacts. Detailed inventory/discovery notes must live outside this Git checkout in an
owner-approved LOCAL location. Do not include them in commits, issues, PRs or logs sent
to GitHub. Git ignore rules are not a substitute for reviewing every staged file.

Update only generic architecture decisions and implementation boundaries in repository
docs. Preserve module separation when appropriate; justify changes required by actual
semantics locally without publishing financial findings. Obtain missing formal Group 5
proposal and course policy through authorized channels. Do not access or modify the
official course repository without a new explicit instruction.

Deliver: a locally stored private inventory, locally justified primary-source choice,
a verified proposed ingestion plan, unresolved dependencies, safe generic documentation
updates, and exact checks run. Distinguish observed facts from hypotheses and synthetic
tests from empirical experiments. Do not fabricate results or expose credentials.

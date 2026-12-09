# Phase 1 validation

Local checks on 2026-12-08: macOS Apple Silicon, Python 3.12.8, pytest 9.2.0,
Ruff 0.17.6. All test input values are independently generated synthetic fixtures.

- Editable installation with `python -m pip install -e ".[dev]"`: passed.
- `make lint`: Ruff checks and format check passed.
- `make test`: 30 tests passed, under one second locally.
- `make doctor`, console `marketmaker --help`, config rendering and CLI error tests: passed.
- Wheel built successfully and installed into a separate clean virtual environment;
  console entry point and config rendering verified there.
- Shell syntax checks passed; preflight executed successfully locally. It is read-only;
  no university machine was accessed. Network-dependent bootstrap is documented;
  its underlying environment creation and installation steps were verified directly.
- [GitHub Actions run 1](https://github.com/amaank3/fin556-group5-market-making/actions/runs/48204410011)
  passed all six macOS/Linux jobs on Python 3.11–3.13 for foundation commit 75038db.
  Each job installed the package and ran lint, formatting, 30 tests, doctor and CLI help.
- Private personal remote created on main. GitHub ref matched local commit
  75038dbd12edac2f53ec7e7465cc49f5a19fe48d; all 33 remote file blob IDs matched
  the audited local files. No university repository was modified.
- Raw files and financial information are outside the repository. Staged publication
  audit checks filenames and contents, synthetic-only fixtures, no source attachments,
  no populated credentials, no source-specific financial metadata, and Git ignore rules.

Limitations: no approved proposal/rubric was available, no teammate implementation
was supplied, no exchange semantics were established, no VM/data infrastructure or
model was tested, and no empirical experiment was run. The current types are
provisional. Dependency ranges are bounded but not a lockfile; capture an approved
exact environment for future experiments rather than claiming bitwise reproducibility.

## Bounded Phase 2 checks

On 2026-12-09, project installation into a Python 3.10.12 virtual environment passed
after approved network access. Initial checks passed before the PCAP reader was added.
After the reader and independently generated fixtures were added, `make lint`,
`make test` (48 synthetic tests), `make doctor`, and `git diff --check` passed using
that environment. The reader was additionally exercised locally against a bounded
sample from each inspected partition; this is a parser smoke check, not full capture
integrity validation or exchange-event correctness. Ruff 0.17.6 and pytest 9.2.0 were
used. Python 3.11–3.13 were not available locally and were not retested. The working
branch contains one earlier local commit and current uncommitted generic reader/tests;
no new commit or push has been made. Detailed inventory and probe results remain
outside this checkout. Full protocol decoding, session completeness, and empirical
validation remain incomplete.

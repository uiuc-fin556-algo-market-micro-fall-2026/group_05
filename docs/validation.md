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
- CI configured for macOS/Linux, Python 3.11–3.13. Local checks establish only the
  local Python/macOS result; inspect remote Actions before claiming matrix success.
- Raw files and financial information are outside the repository. Staged publication
  audit checks filenames and contents, synthetic-only fixtures, no source attachments,
  no populated credentials, no source-specific financial metadata, and Git ignore rules.

Limitations: no approved proposal/rubric was available, no teammate implementation
was supplied, no exchange semantics were established, no VM/data infrastructure or
model was tested, and no empirical experiment was run. The current types are
provisional. Dependency ranges are bounded but not a lockfile; capture an approved
exact environment for future experiments rather than claiming bitwise reproducibility.

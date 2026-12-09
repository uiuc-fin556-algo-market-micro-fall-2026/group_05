# Validation history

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

Limitations at the Phase 1 checkpoint: no approved proposal/rubric was available, no
teammate implementation was supplied, no exchange semantics were established, and no
empirical experiment was run. Dependency ranges are bounded but not a lockfile.

## Bounded Phase 2 checks

On 2026-12-09, project installation into a Python 3.10.12 virtual environment passed
after approved network access. Initial checks passed before the PCAP reader was added.
After the reader and independently generated fixtures were added, `make lint`,
`make test` (48 synthetic tests), `make doctor`, and `git diff --check` passed using
that environment. The reader was additionally exercised locally against a bounded
sample from each inspected partition; this is a parser smoke check, not full capture
integrity validation or exchange-event correctness. Ruff 0.17.6 and pytest 9.2.0 were
used. Python 3.11–3.13 were not available locally and were not retested. The working
branch contains the two earlier local commits plus current implementation work.
Detailed inventories and row-level results remain outside this checkout.

## Phase 2/3 bounded XNAS validation

The local bounded probe decoded Ethernet/UDP, MoldUDP64 and ITCH 5.0 framing. Thirteen
candidate stream partitions began with the documented start-of-messages event at message
sequence 1. A candidate was selected, then the most active instrument in its bounded
prefix was replayed; its exact date, symbol and local paths are omitted from this public
report and remain available in the owner's authorized local data.

The selected prefix processed 1,000,000 packets and 1,036,809 ITCH messages in 115.97
seconds on Linux/Python 3.10.12. Source-wide counts included 21,406 displayed executions
(E) and 8,786 non-displayed trades (P); there were no C, B or Q messages in that bounded
prefix. The capture prefix also contained 3,483 MoldUDP64 heartbeats; the packet limit
was reached before an end-of-session marker. The selected instrument produced 3,730
tape rows (2,213 E and 1,517 P), with aggressor side unknown for all rows.

The replay produced 26 top-10 snapshots: 24 valid (92.31%) and two one-sided/empty,
correctly flagged invalid. All valid snapshots had ten displayed levels on both sides.
The initialized book remained valid at the end of the bounded prefix. There were no
sequence gaps, duplicate/reversed packets, unknown order references, malformed decoded
messages or invalid book lifecycle events. The final validation summary reports
`complete_session: false` because the bounded prefix ended before transport and ITCH
end-of-session markers. The prefix is not a complete session and cannot support
full-session completeness or representativeness claims. The two invalid
snapshots were one-sided initialization states and were not promoted as valid observations.

Raw packet and row-level outputs were written only to local temporary storage outside
the checkout. This validates parsing and book replay, not a simulator or strategy.

## Repeatable setup and bounded command

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
make lint
make test
make doctor
marketmaker replay-itch --help
marketmaker replay-itch --root /AUTHORIZED/db_pcaps --session YYYYMMDD \
  --symbol SYMBOL --output /LOCAL/OUTSIDE/REPO/run --expected-first-sequence 1 \
  --depth 10 --sample-seconds 10 --packet-limit 100000
```

Omit `--packet-limit` only for a selected bounded session after resource and integrity
checks. Review `validation.json` before using outputs. From a fresh checkout without the
owner's local data, synthetic tests and CLI help run independently.

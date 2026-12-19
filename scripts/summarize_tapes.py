"""Print one aggregate line per tape-build summary written by run_event_experiment.sh.

    python scripts/summarize_tapes.py LOG_DIR SYMBOL TAG

Reads only the JSON summaries the tape builder printed (counts, no market rows).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    log_dir, symbol, tag = Path(argv[0]), argv[1], argv[2]
    for path in sorted(log_dir.glob(f"tape10s_{symbol}_*.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        check = summary.get("snapshot_check", {})
        print(
            f"{summary['session']} 10s rows={summary['grid_rows']} "
            f"compared={check.get('compared')} mismatched={check.get('mismatched')} "
            f"validity_differs={check.get('validity_differs')}"
        )
    for path in sorted(log_dir.glob(f"tape_{tag}_*.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        rows = summary["grid_rows"]
        events = summary["instrument_events"]
        print(
            f"{summary['session']} events rows={rows} valid={summary['valid_grid_rows']} "
            f"book_events={events} executions={summary['executions']} "
            f"anomalies={summary['book_anomalies']} "
            f"seconds_per_row={23400 / rows:.3f}"
            if rows
            else f"{summary['session']} events rows=0"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

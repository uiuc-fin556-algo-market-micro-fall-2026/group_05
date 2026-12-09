"""Read-only setup diagnostics; never reads market datasets or creates paths."""

import argparse
import json
import logging
import platform
import sys
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from marketmaker.config import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FIN 556 Group 5 Phase 1 foundation")
    parser.add_argument("--config", type=Path, help="TOML config; relative paths use its directory")
    parser.add_argument("command", choices=("doctor", "show-config"))
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    logging.basicConfig(level=config.logging_level, format="%(levelname)s %(name)s: %(message)s")
    if args.command == "show-config":
        result = asdict(config)
    else:
        try:
            package_version = version("fin556-group5-market-making")
        except PackageNotFoundError:
            package_version = "not installed"
        result = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "package_version": package_version,
            "runtime_dependencies": "Python standard library only",
            "device_requested": config.device,
            "device_validated": False,
            "paths": {
                name: {"path": str(getattr(config, name)), "exists": getattr(config, name).exists()}
                for name in ("data_root", "output_root", "cache_root")
            },
            "note": "Missing dataset paths are expected in Phase 1; no data was inspected.",
        }
    json.dump(result, sys.stdout, indent=2, default=str)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

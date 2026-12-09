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
from marketmaker.inventory import write_inventory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FIN 556 Group 5 research tooling")
    parser.add_argument("--config", type=Path, help="TOML config; relative paths use its directory")
    parser.add_argument("command", choices=("doctor", "show-config", "inventory"))
    parser.add_argument("--root", type=Path, help="explicitly authorized inventory root")
    parser.add_argument(
        "--output", type=Path, help="private inventory output outside the repository"
    )
    parser.add_argument("--max-entries", type=int, default=100_000)
    parser.add_argument("--max-depth", type=int, default=32)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    logging.basicConfig(level=config.logging_level, format="%(levelname)s %(name)s: %(message)s")
    if args.command == "inventory":
        if args.root is None or args.output is None:
            parser.error("inventory requires --root and --output")
        try:
            write_inventory(
                args.root, args.output, max_entries=args.max_entries, max_depth=args.max_depth
            )
        except (OSError, ValueError) as exc:
            # OS exception text can include a private source path; keep CLI errors safe.
            parser.error(f"inventory failed ({type(exc).__name__})")
        print("Private inventory written.")
        return 0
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
            "runtime_dependencies": (
                "Python standard library and tomli on Python 3.10"
                if sys.version_info < (3, 11)
                else "Python standard library only"
            ),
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

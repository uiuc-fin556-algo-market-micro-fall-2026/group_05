"""Setup diagnostics and bounded local market-data replay commands."""

import argparse
import json
import logging
import platform
import sys
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from marketmaker.config import load_config
from marketmaker.data.itch_pipeline import PipelineError, replay_itch
from marketmaker.inventory import write_inventory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FIN 556 Group 5 research tooling")
    parser.add_argument("--config", type=Path, help="TOML config; relative paths use its directory")
    parser.add_argument("command", choices=("doctor", "show-config", "inventory", "replay-itch"))
    parser.add_argument("--root", type=Path, help="explicitly authorized local data root")
    parser.add_argument("--output", type=Path, help="local output path outside the repository")
    parser.add_argument("--max-entries", type=int, default=100_000)
    parser.add_argument("--max-depth", type=int, default=32)
    parser.add_argument("--symbol", help="exact ITCH symbol from Stock Directory messages")
    parser.add_argument("--session", help="session partition in YYYYMMDD form")
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--sample-seconds", type=int, default=10)
    parser.add_argument("--packet-limit", type=int, help="bound a smoke run; output is incomplete")
    parser.add_argument("--expected-first-sequence", type=int, default=1)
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
    if args.command == "replay-itch":
        if any(value is None for value in (args.root, args.output, args.symbol, args.session)):
            parser.error("replay-itch requires --root, --output, --symbol, and --session")
        try:
            summary = replay_itch(
                args.root,
                args.output,
                session=args.session,
                symbol=args.symbol,
                depth=args.depth,
                sample_ns=args.sample_seconds * 1_000_000_000,
                packet_limit=args.packet_limit,
                expected_first_sequence=args.expected_first_sequence,
            )
        except (OSError, PipelineError, ValueError) as exc:
            parser.error(f"replay failed ({type(exc).__name__}): {exc}")
        json.dump(summary, sys.stdout, indent=2)
        print()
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
            "note": "Doctor checks configuration and paths only; "
            "dataset contents are not inspected.",
        }
    json.dump(result, sys.stdout, indent=2, default=str)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

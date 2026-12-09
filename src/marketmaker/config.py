"""Strict TOML configuration. Paths are relative to the config file, or CWD without one."""

import os
from dataclasses import dataclass, fields
from decimal import Decimal
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


@dataclass(frozen=True)
class Config:
    project_name: str = "FIN 556 Fall 2026 Group 5"
    data_root: Path = Path("data")
    output_root: Path = Path("outputs")
    cache_root: Path = Path("cache")
    random_seed: int = 5
    logging_level: str = "INFO"
    device: str = "cpu"
    decision_interval_ns: int = 10_000_000_000
    episode_steps: int = 30
    feature_lookback: int = 50
    embedding_dim: int = 192
    instrument: str | None = None
    venue: str | None = None
    tick_size: Decimal | None = None
    contract_multiplier: Decimal | None = None
    inventory_limit: Decimal | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.project_name, str) or not self.project_name.strip():
            raise ValueError("project_name must be a nonempty string")
        for name in ("data_root", "output_root", "cache_root"):
            if not isinstance(getattr(self, name), Path):
                raise ValueError(f"{name} must be a Path")
        for name in (
            "random_seed",
            "decision_interval_ns",
            "episode_steps",
            "feature_lookback",
            "embedding_dim",
        ):
            value = getattr(self, name)
            minimum = 0 if name == "random_seed" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.logging_level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            raise ValueError("unsupported logging_level")
        if self.device not in ("cpu", "cuda", "mps", "auto"):
            raise ValueError("device must be cpu, cuda, mps, or auto")
        for name in ("instrument", "venue"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a nonempty string or omitted")
        for name in ("tick_size", "contract_multiplier", "inventory_limit"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, Decimal) or not value.is_finite() or value <= 0
            ):
                raise ValueError(f"{name} must be a finite positive decimal")


def load_config(path: Path | None = None) -> Config:
    values: dict[str, Any] = {}
    base = Path.cwd()
    if path is not None:
        path = path.expanduser().resolve()
        base = path.parent
        with path.open("rb") as handle:
            values = tomllib.load(handle)
    unknown = set(values) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"unknown configuration keys: {', '.join(sorted(unknown))}")
    defaults = Config()
    for name in ("data_root", "output_root", "cache_root"):
        override = os.environ.get(f"MARKETMAKER_{name.upper()}")
        value = override if override is not None else values.get(name, str(getattr(defaults, name)))
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty path string")
        candidate = Path(value).expanduser()
        values[name] = (candidate if candidate.is_absolute() else base / candidate).resolve()
    for name in ("tick_size", "contract_multiplier", "inventory_limit"):
        if name in values:
            if not isinstance(values[name], str):
                raise ValueError(f"{name} must be quoted decimal text")
            try:
                values[name] = Decimal(values[name])
            except ArithmeticError as exc:
                raise ValueError(f"{name} must be decimal text") from exc
    return Config(**values)

from decimal import Decimal
from pathlib import Path

import pytest

from marketmaker.config import Config, load_config


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for key in ("DATA_ROOT", "OUTPUT_ROOT", "CACHE_ROOT"):
        monkeypatch.delenv("MARKETMAKER_" + key, raising=False)


def test_paths_are_config_relative_and_environment_wins(tmp_path, monkeypatch):
    path = tmp_path / "example.toml"
    path.write_text('data_root = "source"\ntick_size = "0.01"\n')
    config = load_config(path)
    assert config.data_root == tmp_path / "source"
    assert config.tick_size == Decimal("0.01")
    assert not config.data_root.exists()  # Loading does not create directories.
    monkeypatch.setenv("MARKETMAKER_DATA_ROOT", str(tmp_path / "authorized"))
    assert load_config(path).data_root == tmp_path / "authorized"


@pytest.mark.parametrize(
    "text",
    [
        "episode_steps = 0",
        "random_seed = -1",
        "feature_lookback = true",
        "embedding_dim = 1.5",
        'device = "invalid"',
        'logging_level = "verbose"',
        "invented_key = 1",
        'inventory_limit = "NaN"',
        'tick_size = "-1"',
        "tick_size = 0.01",
        'data_root = ""',
        'contract_multiplier = "invalid"',
        'instrument = ""',
    ],
)
def test_invalid_config_rejected(tmp_path, text):
    path = tmp_path / "invalid.toml"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_config(path)


def test_defaults_and_examples():
    assert Config().decision_interval_ns * Config().episode_steps == 300_000_000_000
    assert load_config(Path("configs/default.toml")).instrument is None
    assert load_config(Path("configs/vm.example.toml")).device == "cpu"


def test_malformed_toml_and_missing_file(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text("broken = [")
    with pytest.raises(ValueError):
        load_config(path)
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.toml")

import json
import subprocess
import sys

import marketmaker


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "marketmaker.cli", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_and_import():
    assert marketmaker.__version__ == "0.1.0"
    result = run_cli("--help")
    assert result.returncode == 0
    assert "show-config" in result.stdout
    assert "train" not in result.stdout


def test_doctor_and_show_config(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('data_root = "unavailable"')
    result = run_cli("--config", str(path), "doctor")
    assert result.returncode == 0
    report = json.loads(result.stdout)
    assert report["paths"]["data_root"]["exists"] is False
    assert report["device_validated"] is False
    assert not (tmp_path / "unavailable").exists()
    result = run_cli("--config", str(path), "show-config")
    assert result.returncode == 0
    assert json.loads(result.stdout)["data_root"] == str(tmp_path / "unavailable")


def test_cli_reports_invalid_config(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text("episode_steps = 0")
    result = run_cli("--config", str(path), "doctor")
    assert result.returncode == 2
    assert "episode_steps" in result.stderr
    assert "Traceback" not in result.stderr


def test_private_inventory_cli_keeps_details_out_of_stdout(tmp_path):
    root = tmp_path / "authorized-synthetic-root"
    root.mkdir()
    (root / "generated.fixture").write_text("generated content")
    output = tmp_path / "private" / "inventory.json"

    result = run_cli("inventory", "--root", str(root), "--output", str(output))

    assert result.returncode == 0
    assert result.stdout.strip() == "Private inventory written."
    assert str(root) not in result.stdout
    assert str(output) not in result.stdout
    assert "generated content" not in output.read_text()

import json
from pathlib import Path

import pytest

from marketmaker.inventory import write_inventory


def test_inventory_writes_metadata_only_and_does_not_follow_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "synthetic"
    root.mkdir()
    (root / "nested").mkdir()
    payload = b"payload-only-marker"
    (root / "nested" / "invented.pcap.zst").write_bytes(payload)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "must-not-appear").write_text("synthetic")
    (root / "linked").symlink_to(outside, target_is_directory=True)
    output = tmp_path / "private" / "inventory.json"

    count = write_inventory(root, output)

    document = json.loads(output.read_text())
    assert count == 3
    assert document["entries"][0]["path"] == "linked"
    assert document["entries"][0]["kind"] == "symlink"
    assert document["entries"][1]["path"] == "nested"
    assert document["entries"][2]["size_bytes"] == len(payload)
    assert "must-not-appear" not in output.read_text()
    assert payload not in output.read_bytes()
    assert output.stat().st_mode & 0o777 == 0o600


def test_inventory_is_bounded_and_preserves_existing_output(tmp_path: Path) -> None:
    root = tmp_path / "synthetic"
    root.mkdir()
    (root / "a").write_text("a")
    output = tmp_path / "inventory.json"

    assert write_inventory(root, output, max_entries=1) == 1
    assert json.loads(output.read_text())["limit_reached"] is True
    with pytest.raises(FileExistsError):
        write_inventory(root, output)


def test_inventory_rejects_repository_output(tmp_path: Path) -> None:
    root = tmp_path / "synthetic"
    root.mkdir()

    with pytest.raises(ValueError, match="outside the repository"):
        write_inventory(root, Path(__file__).parents[1] / "inventory-private.json")

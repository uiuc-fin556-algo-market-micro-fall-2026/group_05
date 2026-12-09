"""Bounded metadata inventory for an explicitly authorized local directory."""

import json
import os
import tempfile
from itertools import islice
from pathlib import Path
from typing import Any


def write_inventory(
    root: Path, output: Path, *, max_entries: int = 100_000, max_depth: int = 32
) -> int:
    """Write a private JSON inventory without reading file contents.

    The caller must provide an authorized root and a destination outside this checkout.
    Symlinks are recorded as entries and never followed. An existing output is preserved.
    """
    root = root.expanduser().resolve(strict=True)
    output = output.expanduser().resolve()
    repository = Path(__file__).resolve().parents[2]
    if not root.is_dir():
        raise ValueError("inventory root must be a directory")
    if output == repository or repository in output.parents:
        raise ValueError("inventory output must be outside the repository")
    if max_entries < 1 or max_depth < 0:
        raise ValueError("max_entries must be positive and max_depth nonnegative")
    if output.exists():
        raise FileExistsError("inventory output already exists")

    entries: list[dict[str, Any]] = []
    pending = [(root, 0)]
    depth_limited = False
    entry_limited = False
    while pending and len(entries) < max_entries:
        directory, depth = pending.pop()
        with os.scandir(directory) as iterator:
            remaining = max_entries - len(entries)
            children = list(islice(iterator, remaining + 1))
        if len(children) > remaining:
            entry_limited = True
            children = children[:remaining]
        children.sort(key=lambda item: item.name)
        subdirectories: list[tuple[Path, int]] = []
        for child in children:
            if len(entries) >= max_entries:
                break
            path = Path(child.path)
            stat = child.stat(follow_symlinks=False)
            is_symlink = child.is_symlink()
            is_directory = child.is_dir(follow_symlinks=False)
            entries.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "kind": "symlink" if is_symlink else "directory" if is_directory else "file",
                    "size_bytes": stat.st_size if not is_directory else None,
                    "mtime_ns": stat.st_mtime_ns,
                    "suffixes": path.suffixes if not is_directory else [],
                }
            )
            if is_directory and not is_symlink and depth < max_depth:
                subdirectories.append((path, depth + 1))
            elif is_directory and not is_symlink:
                depth_limited = True
        pending.extend(reversed(subdirectories))

    document = {
        "format": "marketmaker-private-inventory-v1",
        "root": str(root),
        "max_entries": max_entries,
        "max_depth": max_depth,
        "limit_reached": (
            entry_limited or bool(pending) or depth_limited or len(entries) >= max_entries
        ),
        "entries": entries,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(dir=output.parent, prefix=".inventory-")
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=2)
            handle.write("\n")
        os.chmod(temporary_name, 0o600)
        os.link(temporary_name, output)
    finally:
        os.unlink(temporary_name)
    return len(entries)

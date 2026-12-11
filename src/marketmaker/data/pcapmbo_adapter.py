"""Small, version-checked adapter for pcapmbo's streaming Arrow decoder."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


class PcapMboUnavailable(RuntimeError):
    """Raised when the optional native decoder or compatible API is unavailable."""


def require_pcapmbo() -> tuple[Any, Any]:
    try:
        import pcapmbo
        import pyarrow as pa
        import pyarrow.compute  # noqa: F401
    except ImportError as exc:
        raise PcapMboUnavailable(
            "install the optional market-data dependencies: "
            "pip install 'fin556-group5-market-making[market-data]'"
        ) from exc
    try:
        installed = version("pcapmbo")
    except PackageNotFoundError as exc:  # pragma: no cover - defensive packaging check
        raise PcapMboUnavailable("pcapmbo package metadata is missing") from exc
    if installed != "0.1.0":
        raise PcapMboUnavailable(
            f"pcapmbo 0.1.0 is required by the checked adapter; found {installed}"
        )
    required = ("_MboStream", "_batch", "schema", "F_LAST", "F_MAYBE_BAD_BOOK")
    missing = [name for name in required if not hasattr(pcapmbo, name)]
    if missing:
        raise PcapMboUnavailable(f"pcapmbo 0.1.0 adapter API mismatch: {missing}")
    return pcapmbo, pa


def read_pcap_batches(
    paths: Iterable[Path], *, symbols: list[str], date: str, batch_size: int
) -> Iterator[tuple[Any, dict[str, Any]]]:
    """Yield Arrow batches plus cumulative decoder stats from pcapmbo.

    pcapmbo.read_pcap() wraps the same native ``_MboStream`` but discards decoder
    stats. The pinned release has no public stats return, so this compatibility
    shim uses its underlying stream and the package's own Arrow batch converter.
    Decoder logic, sequencing, filtering, and normalization remain upstream.
    """
    pcapmbo, pa = require_pcapmbo()
    stream = pcapmbo._MboStream([str(Path(path)) for path in paths], symbols=symbols, date=date)
    while True:
        raw = stream.next_batch(batch_size)
        if raw is None:
            # The terminal stats call includes trailing heartbeats/end markers that
            # may follow the last event batch.
            yield None, stream.stats()
            return
        yield pcapmbo._batch(pa, raw, stream.symbol_map()), stream.stats()

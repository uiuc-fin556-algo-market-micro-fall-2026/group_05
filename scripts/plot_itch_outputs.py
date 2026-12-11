"""Create local dependency-free SVG diagnostics from replay JSONL outputs."""

from __future__ import annotations

import argparse
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

_COLORS = ("#1756a9", "#d45500", "#218739", "#8348a5", "#555555")
_WIDTH = 1100
_PLOT_X0 = 90
_PLOT_X1 = 1030
_PLOT_Y0 = 45
_PLOT_Y1 = 205


def _read_rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _scale_x(value: int, minimum: int, maximum: int) -> float:
    if maximum <= minimum:
        return (_PLOT_X0 + _PLOT_X1) / 2
    return _PLOT_X0 + (value - minimum) / (maximum - minimum) * (_PLOT_X1 - _PLOT_X0)


def _scale_y(value: float, minimum: float, maximum: float) -> float:
    if maximum <= minimum:
        return (_PLOT_Y0 + _PLOT_Y1) / 2
    return _PLOT_Y1 - (value - minimum) / (maximum - minimum) * (_PLOT_Y1 - _PLOT_Y0)


def _panel(
    title: str,
    series: list[tuple[str, list[tuple[int, float]], str]],
    x_range: tuple[int, int],
    y_range: tuple[float, float],
    *,
    invalid: list[tuple[int, float]] | None = None,
    y_label: str = "",
) -> str:
    parts = [f'<g><text x="90" y="24" class="title">{html.escape(title)}</text>']
    parts.append(f'<path d="M {_PLOT_X0} {_PLOT_Y0} V {_PLOT_Y1} H {_PLOT_X1}" class="axis"/>')
    for fraction in (0, 0.5, 1):
        y = _PLOT_Y1 - fraction * (_PLOT_Y1 - _PLOT_Y0)
        value = y_range[0] + fraction * (y_range[1] - y_range[0])
        parts.append(f'<path d="M {_PLOT_X0} {y:.1f} H {_PLOT_X1}" class="grid"/>')
        parts.append(
            f'<text x="{_PLOT_X0 - 8}" y="{y + 4:.1f}" text-anchor="end">{value:.4g}</text>'
        )
    if y_label:
        parts.append(
            f'<text transform="translate(20 130) rotate(-90)" text-anchor="middle">'
            f"{html.escape(y_label)}</text>"
        )
    for index, (name, points, color) in enumerate(series):
        coords = " ".join(
            f"{_scale_x(x, *x_range):.1f},{_scale_y(y, *y_range):.1f}" for x, y in points
        )
        if coords:
            parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}"/>')
        legend_x = _PLOT_X0 + (index % 3) * 300
        legend_y = 230 + (index // 3) * 18
        parts.append(f'<path d="M {legend_x} {legend_y} h 24" stroke="{color}"/>')
        parts.append(f'<text x="{legend_x + 30}" y="{legend_y + 4}">{html.escape(name)}</text>')
    if invalid:
        for x, y in invalid:
            cx, cy = _scale_x(x, *x_range), _scale_y(y, *y_range)
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" class="invalid"/>')
    parts.append("</g>")
    return "".join(parts)


def _bar_panel(title: str, counts: dict[str, int], *, top: int = 14) -> str:
    values = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:top]
    if not values:
        values = [("no rows", 0)]
    height = max(260, 70 + 24 * len(values))
    maximum = max((value for _, value in values), default=1) or 1
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{_WIDTH}" height="{height}">']
    parts.append(
        "<style>text{font:13px sans-serif;fill:#222}.title{font-size:18px;font-weight:bold}</style>"
    )
    parts.append(f'<text x="35" y="30" class="title">{html.escape(title)}</text>')
    for i, (name, value) in enumerate(values):
        y = 55 + i * 24
        width = 700 * value / maximum
        parts.append(f'<text x="35" y="{y + 14}">{html.escape(name)}</text>')
        color = _COLORS[i % len(_COLORS)]
        parts.append(f'<rect x="250" y="{y}" width="{width:.1f}" height="16" fill="{color}"/>')
        parts.append(f'<text x="{260 + width:.1f}" y="{y + 14}">{value}</text>')
    parts.append("</svg>")
    return "".join(parts)


def create_plots(input_dir: Path, output_dir: Path) -> dict[str, object]:
    """Write SVG plots and return aggregate plot coverage metadata."""
    snapshots = list(_read_rows(input_dir / "snapshots.jsonl"))
    event_counts: Counter[str] = Counter()
    for row in _read_rows(input_dir / "events.jsonl"):
        event_counts[str(row.get("message_type", "unknown"))] += 1
    trade_volume: dict[tuple[int, str], int] = defaultdict(int)
    trade_counts: Counter[str] = Counter()
    for row in _read_rows(input_dir / "trades.jsonl"):
        trade_class = str(row.get("trade_class", row.get("kind", "unknown")))
        trade_counts[trade_class] += 1
        timestamp = row.get("exchange_time_ns_since_midnight")
        if timestamp is None:
            continue
        minute = int(timestamp) // 60_000_000_000
        if row.get("kind") == "trade":
            trade_volume[(minute, trade_class)] += int(row.get("quantity") or 0)

    usable: list[tuple[int, dict[str, object]]] = []
    invalid: list[tuple[int, dict[str, object]]] = []
    for row in snapshots:
        timestamp = row.get("observation_time_ns_since_midnight")
        if timestamp is None:
            continue
        (usable if row.get("observation_suitable", row.get("valid")) else invalid).append(
            (int(timestamp), row)
        )
    usable.sort(key=lambda item: item[0])
    invalid.sort(key=lambda item: item[0])
    points = sorted(usable + invalid, key=lambda item: item[0])
    if points:
        x_range = (points[0][0], points[-1][0])
    else:
        x_range = (0, 1)

    bid_points = [(t, row["bids"][0][0]) for t, row in points if row.get("bids")]
    ask_points = [(t, row["asks"][0][0]) for t, row in points if row.get("asks")]
    mid_points = [
        (t, (row["bids"][0][0] + row["asks"][0][0]) / 2)
        for t, row in points
        if row.get("bids") and row.get("asks")
    ]
    spread_points = [
        (t, row["asks"][0][0] - row["bids"][0][0])
        for t, row in points
        if row.get("bids") and row.get("asks")
    ]
    depth_points_bid = [(t, sum(level[1] for level in row.get("bids", []))) for t, row in points]
    depth_points_ask = [(t, sum(level[1] for level in row.get("asks", []))) for t, row in points]
    invalid_points = [
        (t, (row["bids"][0][0] if row.get("bids") else row["asks"][0][0]))
        for t, row in invalid
        if row.get("bids") or row.get("asks")
    ]

    price_values = [value for _, value in bid_points + ask_points]
    price_range = (min(price_values), max(price_values)) if price_values else (0.0, 1.0)
    spread_values = [value for _, value in spread_points]
    spread_range = (min(spread_values), max(spread_values)) if spread_values else (0.0, 1.0)
    depth_values = [value for _, value in depth_points_bid + depth_points_ask]
    depth_range = (0.0, max(depth_values)) if depth_values and max(depth_values) else (0.0, 1.0)

    style = (
        "<style>text{font:13px sans-serif;fill:#222}.title{font-size:18px;font-weight:bold}"
        ".axis{stroke:#444;fill:none}.grid{stroke:#ddd;stroke-dasharray:2 4}"
        "polyline{stroke-width:1.5}.invalid{fill:#c22;stroke:#fff;stroke-width:1}</style>"
    )
    book = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{_WIDTH}" height="810">', style]
    book.append(
        _panel(
            "Best bid, ask, and midpoint (integer 1e-4 dollars)",
            [
                ("best bid", bid_points, _COLORS[0]),
                ("best ask", ask_points, _COLORS[1]),
                ("midpoint", mid_points, _COLORS[2]),
            ],
            x_range,
            price_range,
            invalid=invalid_points,
            y_label="price 1e-4 USD",
        )
    )
    book.append('<g transform="translate(0 270)">')
    book.append(
        _panel(
            "Displayed spread",
            [("spread", spread_points, _COLORS[3])],
            x_range,
            spread_range,
            y_label="price 1e-4 USD",
        )
    )
    book.append('</g><g transform="translate(0 540)">')
    book.append(
        _panel(
            "Top-10 displayed depth",
            [
                ("bid depth", depth_points_bid, _COLORS[0]),
                ("ask depth", depth_points_ask, _COLORS[1]),
            ],
            x_range,
            depth_range,
            y_label="shares",
        )
    )
    book.append("</g></svg>")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "book_diagnostics.svg").write_text("".join(book), encoding="utf-8")
    (output_dir / "event_distribution.svg").write_text(
        _bar_panel("Selected-instrument event rows (plus global controls)", dict(event_counts)),
        encoding="utf-8",
    )
    (output_dir / "trade_activity.svg").write_text(
        _bar_panel("Trade and correction rows by class", dict(trade_counts)),
        encoding="utf-8",
    )
    report = {
        "snapshot_rows": len(snapshots),
        "observation_suitable_rows": sum(
            bool(row.get("observation_suitable", row.get("valid"))) for row in snapshots
        ),
        "invalid_rows": sum(
            not bool(row.get("observation_suitable", row.get("valid"))) for row in snapshots
        ),
        "event_rows": sum(event_counts.values()),
        "event_type_counts": dict(sorted(event_counts.items())),
        "trade_rows_by_class": dict(sorted(trade_counts.items())),
        "plot_files": ["book_diagnostics.svg", "event_distribution.svg", "trade_activity.svg"],
    }
    (output_dir / "plot_coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = create_plots(args.input_dir, args.output_dir)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

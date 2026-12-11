"""Figures and summary tables from ``marketmaker.execution.queue_analysis`` output.

Reads the aggregate JSON only (no row-level data). Needs matplotlib, which is not a
project dependency:

    python scripts/plot_queue_analysis.py --stats stats.json --out FIG_DIR

Writes ``fill_probability.png``, ``markouts.png``, ``latency.png``, ``queue_ahead.png``
and ``summary.md`` (the same numbers as tables). Days are pooled per symbol, weighted by
the number of placements behind each number.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference categorical slots 1-3 (blue, orange, aqua): valid as a set in every pair.
RULE_COLORS = {"queue": "#257de0", "touch": "#f47230", "cross": "#00b894"}
RULE_NAMES = {
    "queue": "queue (price-time priority)",
    "touch": "touch (print at quote)",
    "cross": "cross (opposite best crosses)",
}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
SYMBOLS = ("AAPL", "NVDA", "TSLA")


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "text.color": TEXT,
            "axes.labelcolor": TEXT_2,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "legend.frameon": False,
            "figure.dpi": 150,
        }
    )


def _weighted(pairs: list[tuple[float | None, int]]) -> float | None:
    pairs = [(v, w) for v, w in pairs if v is not None and w]
    total = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / total if total else None


def pool(results: list[dict]) -> dict[str, dict]:
    """Per-symbol aggregates over days, weighted by the placements behind each value."""
    by_symbol: dict[str, list[dict]] = defaultdict(list)
    for result in results:
        by_symbol[result["symbol"]].append(result)
    pooled: dict[str, dict] = {}
    for symbol, days in by_symbol.items():
        first = days[0]
        fill = {
            rule: {
                label: _weighted(
                    [(d["fill_probability"][rule][label], d["placements"]) for d in days]
                )
                for label in first["fill_probability"][rule]
            }
            for rule in first["fill_probability"]
        }
        markouts = {
            name: {
                label: _weighted(
                    [
                        (d["markout_cents_per_share"][name][label], d["markout_placements"][name])
                        for d in days
                    ]
                )
                for label in first["markout_cents_per_share"][name]
            }
            for name in first["markout_cents_per_share"]
        }
        latency = {
            lat: {
                label: _weighted(
                    [
                        (d["queue_latency_fill_probability"][lat][label], d["placements"])
                        for d in days
                    ]
                )
                for label in first["queue_latency_fill_probability"][lat]
            }
            for lat in first["queue_latency_fill_probability"]
        }
        key = next(k for k in first["queue_ahead"] if k.startswith("fill_within_"))
        quintiles = [
            _weighted([(d["queue_ahead"][key][q], d["queue_ahead"]["placements"][q]) for d in days])
            for q in range(5)
        ]
        pooled[symbol] = {
            "days": len(days),
            "placements": sum(d["placements"] for d in days),
            "fill": fill,
            "markouts": markouts,
            "latency": latency,
            "queue_ahead_key": key,
            "queue_ahead_fill": quintiles,
            "queue_ahead_median": [d["queue_ahead"]["median_shares"] for d in days],
            "one_tick_share": _weighted(
                [(d["spread"]["one_tick_share"], d["spread"]["valid_rows"]) for d in days]
            ),
            "mean_spread_ticks": _weighted(
                [(d["spread"]["mean_ticks"], d["spread"]["valid_rows"]) for d in days]
            ),
        }
    return pooled


def _symbols(pooled: dict) -> list[str]:
    return [s for s in SYMBOLS if s in pooled] + sorted(set(pooled) - set(SYMBOLS))


def fig_fill(pooled: dict, out: Path) -> None:
    symbols = _symbols(pooled)
    fig, axes = plt.subplots(1, len(symbols), figsize=(7.2, 2.8), sharey=True)
    axes = list(axes) if len(symbols) > 1 else [axes]
    for ax, symbol in zip(axes, symbols, strict=True):
        fill = pooled[symbol]["fill"]
        labels = list(fill["touch"])
        x = range(len(labels))
        for rule, key in (("queue", "queue_any"), ("touch", "touch"), ("cross", "cross")):
            ax.plot(
                x,
                [fill[key][label] for label in labels],
                color=RULE_COLORS[rule],
                linewidth=2,
                marker="o",
                markersize=5,
                markeredgecolor="white",
                markeredgewidth=1.5,
                label=RULE_NAMES[rule],
            )
        ax.set_xticks(list(x), labels)
        ax.set_title(symbol, color=TEXT, fontsize=10, loc="left")
        ax.set_ylim(0, 1)
        ax.set_xlabel("time resting")
    axes[0].set_ylabel("share of quotes with a fill")
    handles, names = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(top=0.74, wspace=0.12)
    fig.legend(handles, names, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.92))
    fig.suptitle(
        "Fill probability of a 100-share quote joining the best bid or ask",
        y=1.0,
        fontsize=10.5,
    )
    fig.text(
        0.01,
        -0.1,
        "Nasdaq TotalView, 5 days per symbol, one placement per side every 10 s.",
        color=TEXT_2,
        fontsize=7.5,
    )
    fig.savefig(out / "fill_probability.png", bbox_inches="tight")
    plt.close(fig)


def fig_markouts(pooled: dict, out: Path, label: str = "60s") -> None:
    symbols = _symbols(pooled)
    rules = ("queue", "touch", "cross")
    width = 0.24
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for i, rule in enumerate(rules):
        xs = [s + (i - 1) * (width + 0.02) for s in range(len(symbols))]
        values = [pooled[sym]["markouts"][rule][label] or 0.0 for sym in symbols]
        ax.bar(xs, values, width=width, color=RULE_COLORS[rule], label=RULE_NAMES[rule])
    for s, sym in enumerate(symbols):
        half = pooled[sym]["markouts"]["all_placements"][label]
        ax.hlines(half, s - 0.4, s + 0.4, colors=TEXT, linewidth=1.2, linestyles=(0, (3, 2)))
    ax.hlines(
        [], 0, 0, colors=TEXT, linestyles=(0, (3, 2)), label="half spread (no adverse selection)"
    )
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    ax.set_xticks(range(len(symbols)), symbols)
    ax.set_ylabel("cents per share")
    ax.legend(loc="lower left", fontsize=7.5)
    ax.set_title(
        f"Midpoint {label.removesuffix('s')} s after a first-interval fill, minus quote price",
        fontsize=10.5,
        loc="left",
    )
    fig.text(
        0.01,
        -0.06,
        "Positive: the fill was worth more than its price. Days pooled, weighted by fills.",
        color=TEXT_2,
        fontsize=7.5,
    )
    fig.savefig(out / "markouts.png", bbox_inches="tight")
    plt.close(fig)


def fig_latency(pooled: dict, out: Path) -> None:
    symbols = _symbols(pooled)
    fig, axes = plt.subplots(1, len(symbols), figsize=(7.2, 2.6), sharey=True)
    axes = list(axes) if len(symbols) > 1 else [axes]
    for ax, symbol in zip(axes, symbols, strict=True):
        latency = pooled[symbol]["latency"]
        lats = list(latency)
        horizons = list(latency[lats[0]])
        for label, style in zip(horizons, ("-", (0, (4, 2))), strict=False):
            ax.plot(
                range(len(lats)),
                [latency[lat][label] for lat in lats],
                color=RULE_COLORS["queue"],
                linewidth=2,
                linestyle=style,
                marker="o",
                markersize=4.5,
                label=f"filled within {label}",
            )
        ax.set_xticks(range(len(lats)), [lat.replace("ms", "") for lat in lats], fontsize=7.5)
        ax.set_xlabel("order-entry latency (ms)")
        ax.set_title(symbol, color=TEXT, fontsize=10, loc="left")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("share of quotes with a fill")
    handles, names = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(top=0.72, wspace=0.12)
    fig.legend(handles, names, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.91))
    fig.suptitle("Queue-rule fill probability against latency", y=1.0, fontsize=10.5)
    fig.savefig(out / "latency.png", bbox_inches="tight")
    plt.close(fig)


def fig_queue_ahead(pooled: dict, out: Path) -> None:
    symbols = _symbols(pooled)
    fig, axes = plt.subplots(1, len(symbols), figsize=(7.2, 2.6), sharey=True)
    axes = list(axes) if len(symbols) > 1 else [axes]
    key = pooled[symbols[0]]["queue_ahead_key"]
    for ax, symbol in zip(axes, symbols, strict=True):
        values = pooled[symbol]["queue_ahead_fill"]
        ax.bar(range(5), [v or 0 for v in values], width=0.8, color=RULE_COLORS["queue"])
        ax.set_xticks(range(5), ["Q1\nshort", "Q2", "Q3", "Q4", "Q5\nlong"], fontsize=7.5)
        ax.set_title(symbol, color=TEXT, fontsize=10, loc="left")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel(f"share filled within {key.removeprefix('fill_within_')}")
    fig.subplots_adjust(top=0.8, wspace=0.12)
    fig.suptitle(
        "Queue-rule fill probability by shares already queued at the quote price (quintiles)",
        y=1.0,
        fontsize=10.5,
    )
    fig.savefig(out / "queue_ahead.png", bbox_inches="tight")
    plt.close(fig)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _num(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def summary(results: list[dict], pooled: dict) -> str:
    symbols = _symbols(pooled)
    lines = ["# Queue analysis summary", ""]
    lines += ["## Fill probability (days pooled)", ""]
    first = pooled[symbols[0]]["fill"]
    labels = list(first["touch"])
    lines.append("| Symbol | Rule | " + " | ".join(labels) + " |")
    lines.append("|---|---|" + "---|" * len(labels))
    for sym in symbols:
        for rule in ("queue_any", "queue_full", "touch", "cross"):
            row = pooled[sym]["fill"][rule]
            lines.append(f"| {sym} | {rule} | " + " | ".join(_pct(row[x]) for x in labels) + " |")
    lines += ["", "## Markouts, cents per share (days pooled)", ""]
    mlabels = list(pooled[symbols[0]]["markouts"]["queue"])
    lines.append("| Symbol | Placements | " + " | ".join(mlabels) + " |")
    lines.append("|---|---|" + "---|" * len(mlabels))
    for sym in symbols:
        for name in ("all_placements", "queue", "touch", "cross"):
            row = pooled[sym]["markouts"][name]
            lines.append(f"| {sym} | {name} | " + " | ".join(_num(row[x]) for x in mlabels) + " |")
    lines += ["", "## Queue rule against latency (days pooled)", ""]
    lats = list(pooled[symbols[0]]["latency"])
    hl = list(pooled[symbols[0]]["latency"][lats[0]])
    lines.append("| Symbol | Within | " + " | ".join(lats) + " |")
    lines.append("|---|---|" + "---|" * len(lats))
    for sym in symbols:
        for h in hl:
            lat = pooled[sym]["latency"]
            lines.append(f"| {sym} | {h} | " + " | ".join(_pct(lat[x][h]) for x in lats) + " |")
    key = pooled[symbols[0]]["queue_ahead_key"]
    lines += ["", f"## Queue rule by queue-ahead quintile, {key} (days pooled)", ""]
    lines.append("| Symbol | Q1 short | Q2 | Q3 | Q4 | Q5 long | Median shares ahead per day |")
    lines.append("|---|---|---|---|---|---|---|")
    for sym in symbols:
        p = pooled[sym]
        medians = ", ".join(f"{m:g}" for m in p["queue_ahead_median"])
        cells = " | ".join(_pct(v) for v in p["queue_ahead_fill"])
        lines.append(f"| {sym} | {cells} | {medians} |")
    lines += ["", "## Per symbol-day", ""]
    lines.append(
        "| Symbol | Date | Placements | One-tick spread | Mean spread (ticks) "
        "| queue 10s | touch 10s | cross 10s |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in sorted(results, key=lambda r: (r["symbol"], r["session"])):
        fp = r["fill_probability"]
        first_label = next(iter(fp["touch"]))
        lines.append(
            f"| {r['symbol']} | {r['session']} | {r['placements']} "
            f"| {_pct(r['spread']['one_tick_share'])} | {_num(r['spread']['mean_ticks'])} "
            f"| {_pct(fp['queue_any'][first_label])} | {_pct(fp['touch'][first_label])} "
            f"| {_pct(fp['cross'][first_label])} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    results = json.loads(args.stats.read_text(encoding="utf-8"))
    pooled = pool(results)
    args.out.mkdir(parents=True, exist_ok=True)
    _style()
    fig_fill(pooled, args.out)
    fig_markouts(pooled, args.out)
    fig_latency(pooled, args.out)
    fig_queue_ahead(pooled, args.out)
    (args.out / "summary.md").write_text(summary(results, pooled), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

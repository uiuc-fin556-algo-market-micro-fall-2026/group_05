"""Measure, without any network, whether the book predicts the next mid-price move.

    python -m marketmaker.model.signal_check --tapes TAPE_DIR --horizons 1 2 5 10

For every session and horizon ``h`` (in tape rows) this relates three quantities known
at row ``t`` to the forward return ``mid[t + h] / mid[t] - 1``:

- ``imbalance_1``: (bid size - ask size) / (bid size + ask size) at the best level;
- ``imbalance_5``: the same over the summed sizes of the best five levels;
- ``microprice``: size-weighted mid minus mid, relative to the mid;
- ``momentum``: mid against the mean of its last ``lookback`` rows (what has happened).

Reported per quantity: Pearson and rank correlation with the forward return, the share
of rows where its sign matches the sign of a non-zero forward move, and the mean forward
return in basis points of its top and bottom tenth. The half-spread in basis points and
how often the mid changes from one row to the next are printed next to them, because a
predicted move only matters against the spread and a signal only lives for a few mid
changes. Only aggregates are printed; no fitted quantity is involved, so there is no
train/test distinction.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from marketmaker.model.dataset import L3ModelData, build_model_data
from marketmaker.model.run import load_tapes

SIGNALS = ("imbalance_1", "imbalance_5", "microprice", "momentum")


def signals_at_rows(lob: np.ndarray, mid: np.ndarray, lookback: int = 10) -> dict[str, np.ndarray]:
    """The four quantities for every row of one session, from rows at or before it.

    ``momentum`` is NaN for the first ``lookback - 1`` rows.
    """
    lob = np.asarray(lob, dtype=np.float64)
    mid = np.asarray(mid, dtype=np.float64)
    ask_price, ask_size, bid_price, bid_size = lob[:, 0], lob[:, 1], lob[:, 2], lob[:, 3]
    total = np.maximum(bid_size + ask_size, 1.0)
    asks_5 = lob[:, 1:20:4].sum(axis=1)
    bids_5 = lob[:, 3:20:4].sum(axis=1)
    micro = (ask_price * bid_size + bid_price * ask_size) / total
    momentum = np.full(len(mid), np.nan)
    if len(mid) >= lookback:
        cumulative = np.concatenate([[0.0], np.cumsum(mid)])
        past = (cumulative[lookback:] - cumulative[:-lookback]) / lookback
        momentum[lookback - 1 :] = mid[lookback - 1 :] / past - 1.0
    return {
        "imbalance_1": (bid_size - ask_size) / total,
        "imbalance_5": (bids_5 - asks_5) / np.maximum(bids_5 + asks_5, 1.0),
        "microprice": micro / mid - 1.0,
        "momentum": momentum,
    }


def _ranks(values: np.ndarray) -> np.ndarray:
    """Average ranks, so that the many identical forward returns do not bias the result."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)
    return ((last - counts + last - 1) / 2.0)[inverse]


def _correlation(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def relate(signal: np.ndarray, forward: np.ndarray) -> dict[str, float]:
    """Summary of one quantity against one forward return; rows with NaN are dropped."""
    keep = ~(np.isnan(signal) | np.isnan(forward))
    signal, forward = signal[keep], forward[keep]
    if len(signal) < 20:
        return {"rows": int(len(signal))}
    moved = (forward != 0) & (signal != 0)
    order = np.argsort(signal, kind="stable")
    tenth = max(len(signal) // 10, 1)
    return {
        "rows": int(len(signal)),
        "pearson": _correlation(signal, forward),
        "rank_correlation": _correlation(_ranks(signal), _ranks(forward)),
        "sign_match_when_mid_moved": float(
            (np.sign(signal[moved]) == np.sign(forward[moved])).mean()
        )
        if moved.any()
        else float("nan"),
        "rows_where_mid_moved": int(moved.sum()),
        "top_tenth_forward_bp": float(forward[order[-tenth:]].mean() * 1e4),
        "bottom_tenth_forward_bp": float(forward[order[:tenth]].mean() * 1e4),
    }


def session_report(
    lob: np.ndarray,
    mid: np.ndarray,
    valid: np.ndarray,
    horizons: tuple[int, ...],
    *,
    lookback: int = 10,
    tick: float = 0.01,
) -> dict[str, object]:
    """All statistics of one session. Rows that are not valid never enter any number."""
    mid = np.asarray(mid, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    signals = signals_at_rows(lob, np.where(valid, mid, 1.0), lookback)
    bad = np.concatenate([[0], np.cumsum(~valid)])
    rows = np.arange(len(mid))
    history_ok = np.zeros(len(mid), dtype=bool)
    history_ok[lookback - 1 :] = bad[lookback:] == bad[: len(mid) - lookback + 1]
    spread = (np.asarray(lob, dtype=np.float64)[:, 0] - np.asarray(lob)[:, 2])[valid]
    both = valid[1:] & valid[:-1]
    step = np.abs(np.diff(mid))[both]
    out: dict[str, object] = {
        "rows": int(valid.sum()),
        "mean_mid": float(mid[valid].mean()) if valid.any() else float("nan"),
        "half_spread_bp": float((spread / 2 / mid[valid]).mean() * 1e4),
        "spread_ticks_mean": float(spread.mean() / tick),
        "share_rows_spread_one_tick": float((spread <= tick * 1.001).mean()),
        "share_rows_mid_changed_since_previous_row": float((step > 0).mean()),
        "mean_abs_mid_change_per_row_ticks": float(step.mean() / tick),
        "horizons": {},
    }
    for horizon in horizons:
        forward = np.full(len(mid), np.nan)
        usable = rows[: len(mid) - horizon]
        ok = bad[usable + horizon + 1] == bad[usable]
        usable = usable[ok]
        forward[usable] = mid[usable + horizon] / mid[usable] - 1.0
        entry: dict[str, object] = {
            "forward_abs_bp": float(np.nanmean(np.abs(forward)) * 1e4),
            "share_forward_zero": float((forward[usable] == 0).mean()) if len(usable) else 0.0,
        }
        for name in SIGNALS:
            values = signals[name].copy()
            values[~valid] = np.nan
            if name == "momentum":
                values[~history_ok] = np.nan
            entry[name] = relate(values, forward)
        out["horizons"][str(horizon)] = entry  # type: ignore[index]
    return out


def signal_report(
    data: L3ModelData, horizons: tuple[int, ...], *, lookback: int = 10, tick: float = 0.01
) -> dict[str, object]:
    report: dict[str, object] = {}
    for tape, (lo, hi) in zip(data.tapes, data.segments(), strict=True):
        report[f"{tape.symbol}_{tape.session}"] = session_report(
            data.lob[lo:hi],
            data.mid[lo:hi],
            data.valid[lo:hi],
            horizons,
            lookback=lookback,
            tick=tick,
        )
    return report


def brief_lines(report: dict[str, object]) -> list[str]:
    """One short line per session, horizon and quantity, for a narrow terminal."""
    lines = []
    for session, body in report.items():
        lines.append(
            f"{session} rows={body['rows']} half_spread_bp={body['half_spread_bp']:.3f} "  # type: ignore[index]
            f"one_tick={body['share_rows_spread_one_tick']:.2f} "  # type: ignore[index]
            f"mid_changed={body['share_rows_mid_changed_since_previous_row']:.2f} "  # type: ignore[index]
            f"abs_step_ticks={body['mean_abs_mid_change_per_row_ticks']:.2f}"  # type: ignore[index]
        )
        for horizon, entry in body["horizons"].items():  # type: ignore[index]
            lines.append(f" h={horizon} abs_bp={entry['forward_abs_bp']:.3f}")
            for name in SIGNALS:
                stats = entry[name]
                if "pearson" not in stats:
                    continue
                lines.append(
                    f"  {name[:6]}{name[-2:]} r={stats['pearson']:+.3f} "
                    f"rk={stats['rank_correlation']:+.3f} "
                    f"sign={stats['sign_match_when_mid_moved']:.3f} "
                    f"top={stats['top_tenth_forward_bp']:+.3f} "
                    f"bot={stats['bottom_tenth_forward_bp']:+.3f}"
                )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tapes", type=Path, nargs="+", required=True, help="tape files/folders")
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 5, 10])
    parser.add_argument("--lookback", type=int, default=10, help="rows in the momentum mean")
    parser.add_argument("--tick", type=float, default=0.01, help="tick size in USD")
    parser.add_argument("--out", type=Path, help="write the full JSON here (outside the repo)")
    args = parser.parse_args(argv)
    if args.out is not None:
        repo_root = Path(__file__).resolve().parents[3]
        out = args.out.expanduser().resolve()
        if out == repo_root or repo_root in out.parents:
            parser.error("--out must be outside the repository")
    tapes = load_tapes(args.tapes)
    if not tapes:
        parser.error("no tapes found")
    report = signal_report(
        build_model_data(tapes), tuple(args.horizons), lookback=args.lookback, tick=args.tick
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n".join(brief_lines(report)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

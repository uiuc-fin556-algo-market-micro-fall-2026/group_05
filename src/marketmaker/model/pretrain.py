"""Pre-train Attn-LOB on fill tapes: classify the next mid-price move.

    python -m marketmaker.model.pretrain --tapes TAPE_DIR --out OUTSIDE_REPO/pretrain \
        --val-dates 20250321 --test-dates 20250407 20250425

Every tape date that is not named for validation or test is a training date. One input
is the last 50 decision rows of one session; its label compares the mean mid-price of
the next 10 rows with the mean of the last 10 (paper equations 5-7), or with the current
mid alone under ``--label-base last-mid``. ``--price-reference window`` expresses every
price of a window against the mid of its latest row. The threshold is
the paper's fixed 1e-5 unless ``--alpha-from-train`` asks for the value that makes the
three classes equally frequent on the *training* dates; validation and test dates never
contribute to any fitted quantity. Training stops when validation loss stops improving
and the best validation weights are kept.

Only weights and aggregate metrics are written, and never inside the repository.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from marketmaker.model.attn_lob import (
    ALPHA,
    CHECKPOINT_FORMAT,
    HORIZON,
    STATIONARY,
    WINDOW,
    AttnLOB,
    direction_labels,
    fit_price_stats,
    fit_size_stats,
    fit_window_price_stats,
    gather_windows,
    log_sizes,
    relative_move,
    scale_rows,
    window_price_inputs,
    window_size_max,
)
from marketmaker.model.dataset import L3ModelData, build_model_data, split_dates
from marketmaker.model.run import load_tapes

CLASS_NAMES = ("up", "stationary", "down")


@dataclass
class WindowSet:
    """Scaled rows of all sessions plus, per split, the usable window end rows."""

    scaled: torch.Tensor  # (n, 40)
    size_max: torch.Tensor  # (n, 20)
    move: np.ndarray  # (n,) relative move, NaN where undefined
    ends: dict[str, np.ndarray]  # split -> row indices with a full window and a label
    price_mean: np.ndarray  # (20,) fitted on the valid rows of the training dates
    price_std: np.ndarray
    anchor: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    size_mean: np.ndarray | None = None  # set under size_scaling="log"
    size_std: np.ndarray | None = None

    def gather(self, index: torch.Tensor, window: int = WINDOW) -> torch.Tensor:
        return gather_windows(self.scaled, self.size_max, index, window, self.anchor)


def prepare_windows(
    data: L3ModelData,
    *,
    val_dates: tuple[str, ...] = (),
    test_dates: tuple[str, ...] = (),
    window: int = WINDOW,
    horizon: int = HORIZON,
    price_reference: str = "row",
    label_base: str = "past-mean",
    size_scaling: str = "window-max",
) -> WindowSet:
    """Scale every row and list the rows usable as window ends, per split.

    A usable row has ``window`` valid rows up to itself and ``horizon`` valid rows
    after it, all in its own session. Size maxima and labels are computed per session;
    the price z-score is fitted on the valid rows of the training dates only
    (``price_reference="row"``) or on the training windows (``"window"``, where prices
    are expressed against the mid of each window's latest row).
    """
    if price_reference not in ("row", "window"):
        raise ValueError("price_reference must be 'row' or 'window'")
    if size_scaling not in ("window-max", "log"):
        raise ValueError("size_scaling must be 'window-max' or 'log'")
    sessions = [tape.session for tape in data.tapes]
    _, val, test = split_dates(sessions, val_dates=val_dates, test_dates=test_dates)
    size_max = np.zeros((len(data), 2 * data.depth), dtype=np.float32)
    move = np.full(len(data), np.nan)
    ends: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    training_row = np.zeros(len(data), dtype=bool)
    for index, (lo, hi) in enumerate(data.segments()):
        size_max[lo:hi] = window_size_max(data.lob[lo:hi], window)
        move[lo:hi] = relative_move(data.mid[lo:hi], horizon, label_base)
        bad = np.concatenate([[0], np.cumsum(~data.valid[lo:hi])])
        rows = np.arange(window - 1, hi - lo - horizon)
        clean = bad[rows + horizon + 1] == bad[rows - window + 1]
        split = "test" if sessions[index] in test else "val" if sessions[index] in val else "train"
        ends[split].append(rows[clean] + lo)
        if split == "train":
            training_row[lo:hi] = data.valid[lo:hi]
    joined = {
        name: np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
        for name, parts in ends.items()
    }
    size_peak = torch.from_numpy(size_max)
    if price_reference == "row":
        price_mean, price_std = fit_price_stats(data.lob[training_row])
        rows = torch.from_numpy(scale_rows(data.lob, price_mean, price_std))
        anchor = None
    else:
        raw, row_mid = window_price_inputs(data.lob)
        rows, mid = torch.from_numpy(raw), torch.from_numpy(row_mid)
        sample = joined["train"][:: max(len(joined["train"]) // 50_000, 1)]
        price_mean, price_std = fit_window_price_stats(rows, mid, torch.from_numpy(sample), window)
        anchor = (
            mid,
            torch.from_numpy(price_mean.astype(np.float32)),
            torch.from_numpy(price_std.astype(np.float32)),
        )
    size_mean = size_std = None
    if size_scaling == "log":
        size_mean, size_std = fit_size_stats(data.lob[training_row])
        rows = torch.from_numpy(log_sizes(rows.numpy(), data.lob, size_mean, size_std))
        size_peak = torch.ones_like(size_peak)
    return WindowSet(
        price_mean=price_mean,
        price_std=price_std,
        scaled=rows,
        size_max=size_peak,
        move=move,
        ends=joined,
        anchor=anchor,
        size_mean=size_mean,
        size_std=size_std,
    )


def balanced_alpha(move: np.ndarray) -> float:
    """Threshold that puts one third of the given moves in the stationary class."""
    return float(np.quantile(np.abs(move), 1.0 / 3.0))


def class_shares(labels: np.ndarray) -> dict[str, float]:
    total = max(len(labels), 1)
    return {name: float((labels == k).sum() / total) for k, name in enumerate(CLASS_NAMES)}


def classification_report(labels: np.ndarray, predicted: np.ndarray) -> dict[str, object]:
    """Accuracy, per-class and macro precision/recall/F1, and the confusion matrix."""
    confusion = np.zeros((3, 3), dtype=np.int64)
    np.add.at(confusion, (labels, predicted), 1)
    per_class = {}
    scores = []
    for k, name in enumerate(CLASS_NAMES):
        hit = int(confusion[k, k])
        precision = hit / max(int(confusion[:, k].sum()), 1)
        recall = hit / max(int(confusion[k].sum()), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1}
        scores.append((precision, recall, f1))
    macro = np.mean(scores, axis=0)
    return {
        "samples": int(confusion.sum()),
        "accuracy": float(np.trace(confusion) / max(int(confusion.sum()), 1)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "per_class": per_class,
        "confusion_rows_true_cols_predicted": confusion.tolist(),
    }


def direction_report(
    move: np.ndarray, labels: np.ndarray, predicted: np.ndarray, score: np.ndarray
) -> dict[str, float]:
    """How well a prediction orders and signs the move, beyond three-class accuracy.

    ``score`` is P(up) - P(down). A weak but real signal barely moves three-class
    accuracy, so the correlation of the score with the realised move and the share of
    correct signs among rows where both the prediction and the label are directional
    are reported next to it.
    """
    out: dict[str, float] = {}
    if len(move) > 2 and np.std(score) > 0 and np.std(move) > 0:
        out["score_move_correlation"] = float(np.corrcoef(score, move)[0, 1])
    both = (labels != 1) & (predicted != 1)
    out["directional_rows"] = int(both.sum())
    if both.any():
        out["sign_match_when_both_directional"] = float((labels[both] == predicted[both]).mean())
    return out


def evaluate(
    model: AttnLOB,
    windows: WindowSet,
    ends: np.ndarray,
    labels: np.ndarray,
    *,
    window: int = WINDOW,
    batch: int = 2048,
) -> tuple[float, dict[str, object]]:
    """Mean cross-entropy and the classification report on the given rows."""
    model.eval()
    loss_sum = 0.0
    predicted = np.empty(len(ends), dtype=np.int64)
    score = np.empty(len(ends), dtype=np.float64)
    with torch.no_grad():
        for lo in range(0, len(ends), batch):
            index = torch.from_numpy(ends[lo : lo + batch])
            logits = model(windows.gather(index, window))
            target = torch.from_numpy(labels[lo : lo + batch])
            loss_sum += float(nn.functional.cross_entropy(logits, target, reduction="sum"))
            predicted[lo : lo + batch] = logits.argmax(dim=1).numpy()
            chance = logits.softmax(dim=1)
            score[lo : lo + batch] = (chance[:, 0] - chance[:, 2]).numpy()
    report = classification_report(labels, predicted)
    report["direction"] = direction_report(windows.move[ends], labels, predicted, score)
    return loss_sum / max(len(ends), 1), report


def hand_features(data: L3ModelData, rows: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    """Two numbers per row, from rows at or before it: best-level size imbalance and the
    mid against the mean of its last ``horizon`` values (the past half of the label)."""
    ask_size = data.lob[rows, 1].astype(np.float64)
    bid_size = data.lob[rows, 3].astype(np.float64)
    imbalance = (bid_size - ask_size) / np.maximum(bid_size + ask_size, 1.0)
    cumulative = np.concatenate([[0.0], np.cumsum(data.mid.astype(np.float64))])
    past_mean = (cumulative[rows + 1] - cumulative[rows + 1 - horizon]) / horizon
    momentum = data.mid[rows] / past_mean - 1.0
    return np.stack([imbalance, momentum], axis=1)


def linear_baselines(
    data: L3ModelData,
    ends: dict[str, np.ndarray],
    labels: np.ndarray,
    *,
    horizon: int = HORIZON,
    move: np.ndarray | None = None,
) -> dict[str, object]:
    """Logistic regressions on hand features, fitted on the training rows only.

    They say whether the labels are predictable at all from the book (imbalance) and
    how much of the label is the move that already happened (momentum, which the
    network cannot see because each row's prices are divided by that row's mid).
    """
    features = {name: hand_features(data, rows, horizon) for name, rows in ends.items()}
    mean = features["train"].mean(axis=0)
    deviation = features["train"].std(axis=0) + 1e-12
    out: dict[str, object] = {}
    for label, columns in (("imbalance", [0]), ("imbalance_and_momentum", [0, 1])):
        x = {
            name: torch.from_numpy(((value - mean) / deviation)[:, columns]).float()
            for name, value in features.items()
        }
        y = torch.from_numpy(labels[ends["train"]])
        linear = nn.Linear(len(columns), 3)
        nn.init.zeros_(linear.weight)
        nn.init.zeros_(linear.bias)
        optimizer = torch.optim.LBFGS(linear.parameters(), max_iter=200)

        def closure(
            linear: nn.Linear = linear,
            optimizer: torch.optim.LBFGS = optimizer,
            inputs: torch.Tensor = x["train"],
            target: torch.Tensor = y,
        ) -> torch.Tensor:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(linear(inputs), target)
            loss.backward()  # type: ignore[no-untyped-call]
            return loss

        optimizer.step(closure)  # type: ignore[no-untyped-call]
        scores = {}
        with torch.no_grad():
            for name, rows in ends.items():
                if len(rows):
                    logits = linear(x[name])
                    guess = logits.argmax(dim=1).numpy()
                    report = classification_report(labels[rows], guess)
                    scores[name] = {key: report[key] for key in ("samples", "accuracy", "macro_f1")}
                    if move is not None:
                        chance = logits.softmax(dim=1)
                        scores[name]["direction"] = direction_report(
                            move[rows], labels[rows], guess, (chance[:, 0] - chance[:, 2]).numpy()
                        )
        out[label] = scores
    return out


def pretrain(
    data: L3ModelData,
    *,
    val_dates: tuple[str, ...] = (),
    test_dates: tuple[str, ...] = (),
    alpha: float | None = ALPHA,
    window: int = WINDOW,
    horizon: int = HORIZON,
    stride: int = 1,
    epochs: int = 20,
    patience: int = 3,
    batch: int = 256,
    lr: float = 1e-3,
    seed: int = 0,
    log: bool = False,
    price_reference: str = "row",
    label_base: str = "past-mean",
    size_scaling: str = "window-max",
    drop_stationary: bool = False,
) -> tuple[AttnLOB, dict[str, object]]:
    """Train on the training dates; ``alpha=None`` balances classes on them."""
    windows = prepare_windows(
        data,
        val_dates=val_dates,
        test_dates=test_dates,
        window=window,
        horizon=horizon,
        price_reference=price_reference,
        label_base=label_base,
        size_scaling=size_scaling,
    )
    train_ends = windows.ends["train"][:: max(stride, 1)]
    if not len(train_ends):
        raise ValueError("no usable training windows")
    train_alpha = balanced_alpha(windows.move[windows.ends["train"]])
    used_alpha = train_alpha if alpha is None else alpha
    labels = direction_labels(windows.move, used_alpha)
    if drop_stationary:
        # Train on rows whose label is up or down only, so the whole gradient is about
        # direction. Validation and test rows are untouched.
        train_ends = train_ends[labels[train_ends] != STATIONARY]
        if not len(train_ends):
            raise ValueError("no directional training windows")
    report: dict[str, object] = {
        "format": CHECKPOINT_FORMAT,
        "window": window,
        "horizon": horizon,
        "price_reference": price_reference,
        "label_base": label_base,
        "size_scaling": size_scaling,
        "drop_stationary": drop_stationary,
        "training_windows_used": int(len(train_ends)),
        "lr": lr,
        "batch": batch,
        "patience": patience,
        "alpha": used_alpha,
        "alpha_source": "balanced on training dates" if alpha is None else "fixed",
        "alpha_that_balances_training": train_alpha,
        "stride": stride,
        "windows": {name: int(len(rows)) for name, rows in windows.ends.items()},
        "class_shares": {
            name: class_shares(labels[rows]) for name, rows in windows.ends.items() if len(rows)
        },
    }
    torch.manual_seed(seed)
    baselines = linear_baselines(data, windows.ends, labels, horizon=horizon, move=windows.move)
    report["linear_baselines"] = baselines
    if log:
        print(json.dumps({"linear_baselines": baselines}), file=sys.stderr, flush=True)
    model = AttnLOB()
    report["backbone_parameters"] = model.backbone_parameters()
    report["price_mean"] = windows.price_mean.tolist()
    report["price_std"] = windows.price_std.tolist()
    if windows.size_mean is not None and windows.size_std is not None:
        report["size_mean"] = windows.size_mean.tolist()
        report["size_std"] = windows.size_std.tolist()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    val_ends = windows.ends["val"] if len(windows.ends["val"]) else train_ends
    report["early_stopping_on"] = "validation dates" if len(windows.ends["val"]) else "training"
    if drop_stationary:
        # Pick the epoch on the same question the network is trained on. Scored on all
        # three classes, a network that has just learned direction looks worse (it never
        # says "stationary"), so the weights from before it learned would be kept.
        directional = val_ends[labels[val_ends] != STATIONARY]
        if len(directional):
            val_ends = directional
            report["early_stopping_on"] += ", up/down rows only"  # type: ignore[operator]
    best_loss = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    history: list[dict[str, float]] = []
    stale = 0
    train_index = torch.from_numpy(train_ends)
    train_labels = torch.from_numpy(labels[train_ends])
    for epoch in range(1, epochs + 1):
        started = time.time()
        model.train()
        loss_sum = 0.0
        for chunk in torch.split(torch.randperm(len(train_index), generator=generator), batch):
            x = windows.gather(train_index[chunk], window)
            loss = nn.functional.cross_entropy(model(x), train_labels[chunk])
            optimizer.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            loss_sum += float(loss.detach()) * len(chunk)
        val_loss, val_report = evaluate(model, windows, val_ends, labels[val_ends], window=window)
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / len(train_index),
                "val_loss": val_loss,
                "val_macro_f1": float(val_report["macro_f1"]),  # type: ignore[arg-type]
                "val_score_move_correlation": float(
                    val_report["direction"].get("score_move_correlation", 0.0)  # type: ignore[union-attr]
                ),
                "seconds": time.time() - started,
            }
        )
        if log:
            print(json.dumps(history[-1]), file=sys.stderr, flush=True)
        if val_loss < best_loss - 1e-5:
            best_loss, stale = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    report["history"] = history
    report["epochs_run"] = len(history)
    for name in ("train", "val", "test"):
        rows = windows.ends[name]
        if name == "train":
            rows = rows[:: max(len(rows) // 200_000, 1)]  # a fixed thinning, for speed
        if len(rows):
            loss, split_report = evaluate(model, windows, rows, labels[rows], window=window)
            report[name] = {"loss": loss, **split_report}
    by_date: dict[str, object] = {}
    for name in ("val", "test"):
        rows = windows.ends[name]
        for tape_index in np.unique(data.row_tape[rows]):
            day = rows[data.row_tape[rows] == tape_index]
            loss, day_report = evaluate(model, windows, day, labels[day], window=window)
            by_date[data.tapes[int(tape_index)].session] = {
                "split": name,
                "loss": loss,
                "class_shares": class_shares(labels[day]),
                **{key: day_report[key] for key in ("samples", "accuracy", "macro_f1")},
                "direction": day_report["direction"],
            }
    report["by_date"] = by_date
    return model, report


def save_checkpoint(model: AttnLOB, report: dict[str, object], path: Path) -> None:
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "state_dict": model.state_dict(),
            "window": report["window"],
            "horizon": report["horizon"],
            "alpha": report["alpha"],
            "price_reference": report["price_reference"],
            "label_base": report["label_base"],
            "size_scaling": report["size_scaling"],
            "size_mean": report.get("size_mean"),
            "size_std": report.get("size_std"),
            "price_mean": report["price_mean"],
            "price_std": report["price_std"],
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tapes", type=Path, nargs="+", required=True, help="tape files/folders")
    parser.add_argument("--out", type=Path, required=True, help="output folder outside the repo")
    parser.add_argument("--val-dates", nargs="*", default=[], help="YYYYMMDD validation dates")
    parser.add_argument("--test-dates", nargs="*", default=[], help="YYYYMMDD test dates")
    parser.add_argument("--alpha", type=float, default=ALPHA, help="label threshold (paper 1e-5)")
    parser.add_argument(
        "--alpha-from-train",
        action="store_true",
        help="use the threshold that balances the classes on the training dates",
    )
    parser.add_argument(
        "--price-reference",
        choices=("row", "window"),
        default="row",
        help="divide prices by each row's own mid (released code) or by the mid of the "
        "window's latest row, which keeps the price path visible",
    )
    parser.add_argument(
        "--label-base",
        choices=("past-mean", "last-mid"),
        default="past-mean",
        help="compare the next k mids with the mean of the last k (paper) or with the "
        "current mid only",
    )
    parser.add_argument(
        "--size-scaling",
        choices=("window-max", "log"),
        default="window-max",
        help="divide each size column by its maximum in the window (paper) or use "
        "log(1 + size) z-scored on the training dates",
    )
    parser.add_argument(
        "--drop-stationary",
        action="store_true",
        help="train only on rows labelled up or down (a check of directional learning)",
    )
    parser.add_argument("--horizon", type=int, default=HORIZON, help="label horizon k in rows")
    parser.add_argument("--stride", type=int, default=1, help="keep every N-th training window")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=0, help="PyTorch threads (0: leave as is)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[3]
    out = args.out.expanduser().resolve()
    if out == repo_root or repo_root in out.parents:
        parser.error("--out must be outside the repository")
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    tapes = load_tapes(args.tapes)
    if not tapes:
        parser.error("no tapes found")
    data = build_model_data(tapes)
    try:
        model, report = pretrain(
            data,
            val_dates=tuple(args.val_dates),
            test_dates=tuple(args.test_dates),
            alpha=None if args.alpha_from_train else args.alpha,
            horizon=args.horizon,
            price_reference=args.price_reference,
            label_base=args.label_base,
            size_scaling=args.size_scaling,
            drop_stationary=args.drop_stationary,
            stride=args.stride,
            epochs=args.epochs,
            patience=args.patience,
            batch=args.batch,
            lr=args.lr,
            seed=args.seed,
            log=True,
        )
    except ValueError as exc:
        parser.error(str(exc))
    report["symbols"] = sorted({tape.symbol for tape in tapes})
    report["dates"] = sorted({tape.session for tape in tapes})
    report["val_dates"] = sorted(args.val_dates)
    report["test_dates"] = sorted(args.test_dates)
    report["grids"] = sorted({json.dumps(tape.grid, sort_keys=True) for tape in tapes})
    out.mkdir(parents=True, exist_ok=True)
    save_checkpoint(model, report, out / "attn_lob.pt")
    (out / "pretrain_metrics.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    brief = {
        key: report[key]
        for key in (
            "price_reference",
            "label_base",
            "size_scaling",
            "alpha",
            "alpha_source",
            "windows",
            "class_shares",
            "linear_baselines",
            "epochs_run",
            "by_date",
        )
    }
    for name in ("val", "test"):
        if name in report:
            split = report[name]
            brief[name] = {
                key: round(split[key], 4)  # type: ignore[index]
                for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")
            }
    json.dump(brief, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

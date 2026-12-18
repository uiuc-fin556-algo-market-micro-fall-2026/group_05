"""Paper-aligned Attn-LOB, its input scaling, labels and pre-training. Synthetic data only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from marketmaker.execution.synthetic import synthetic_session  # noqa: E402
from marketmaker.execution.tape import DayTape, GridSpec, TapeBuilder  # noqa: E402
from marketmaker.model.attn_lob import (  # noqa: E402
    DOWN,
    PAPER_PARAMETERS,
    STATIONARY,
    UP,
    AttnLOB,
    direction_labels,
    fit_price_stats,
    fit_size_stats,
    fit_window_price_stats,
    gather_windows,
    log_sizes,
    relative_move,
    scale_rows,
    stationary_prices,
    window_price_inputs,
    window_size_max,
)
from marketmaker.model.dataset import build_model_data  # noqa: E402
from marketmaker.model.pretrain import (  # noqa: E402
    balanced_alpha,
    classification_report,
    direction_report,
    hand_features,
    linear_baselines,
    prepare_windows,
    pretrain,
    save_checkpoint,
)
from marketmaker.model.pretrain import main as pretrain_main  # noqa: E402

SECOND = 1_000_000_000
OPEN = 34_200 * SECOND


def event_tape(seed: int, day: str, seconds: int = 120, every: int = 4) -> DayTape:
    grid = GridSpec(
        interval_ns=None, every_events=every, start_ns=OPEN, end_ns=OPEN + seconds * SECOND
    )
    rows = synthetic_session(seed, seconds=seconds)
    return TapeBuilder("TEST", day, grid).feed_all(rows).finish()


def test_network_matches_the_published_size_and_shapes() -> None:
    model = AttnLOB()
    assert model.backbone_parameters() == PAPER_PARAMETERS == 176_320
    windows = torch.randn(5, 50, 40)
    assert model(windows).shape == (5, 3)
    assert model.forward_features(windows).shape == (5, 64)
    weights = model.attention_weights(windows)
    assert weights.shape == (5, 10, 50)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(5, 10), atol=1e-5)
    with pytest.raises(ValueError):
        model(torch.randn(5, 50, 39))
    names = {type(m).__name__ for m in model.modules()}
    assert not names & {"BatchNorm2d", "LayerNorm", "Dropout"}


def test_attention_is_keras_multi_head_with_the_latest_step_as_query() -> None:
    """Recompute the layer by hand: query from the last row only, keys/values from all."""
    torch.manual_seed(0)
    layer = AttnLOB().attention
    sequence = torch.randn(3, 50, 192)
    out, weights = layer(sequence)
    heads, width = 10, 16
    query = layer.query(sequence[:, -1]).view(3, heads, width)
    key = layer.key(sequence).view(3, 50, heads, width)
    value = layer.value(sequence).view(3, 50, heads, width)
    scores = torch.einsum("bhd,bthd->bht", query, key) / width**0.5
    expected_weights = scores.softmax(dim=-1)
    mixed = torch.einsum("bht,bthd->bhd", expected_weights, value).reshape(3, heads * width)
    assert torch.allclose(weights, expected_weights, atol=1e-6)
    assert torch.allclose(out, layer.out(mixed), atol=1e-5)
    assert out.shape == (3, 64)
    # Earlier rows carry no position of their own: reordering them changes nothing.
    shuffled = sequence.clone()
    shuffled[:, :-1] = sequence[:, torch.randperm(49)]
    assert torch.allclose(layer(shuffled)[0], out, atol=1e-5)


def test_network_can_learn_a_pattern_in_the_book() -> None:
    """Gradients reach every stage: three classes that differ in best-level sizes."""
    torch.manual_seed(0)
    torch.set_num_threads(2)
    labels = torch.arange(192) % 3
    windows = 0.2 * torch.rand(192, 50, 40)
    windows[labels == 0, :, 1] += 0.6  # heavy best ask
    windows[labels == 2, :, 3] += 0.6  # heavy best bid
    model = AttnLOB()
    before = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(40):
        chunk = torch.randperm(128)[:32]
        loss = torch.nn.functional.cross_entropy(model(windows[chunk]), labels[chunk])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert all(
        not torch.equal(old, new) for old, new in zip(before, model.parameters(), strict=True)
    )
    with torch.no_grad():
        held_out = (model(windows[128:]).argmax(dim=1) == labels[128:]).float().mean()
    assert float(held_out) > 0.9


def test_scaling_uses_the_row_mid_and_the_window_maximum() -> None:
    rng = np.random.default_rng(0)
    n = 80
    lob = np.empty((n, 40))
    mid = 100 + rng.normal(0, 0.05, n).cumsum()
    gap = 0.01 * rng.integers(1, 4, (n, 10)).cumsum(axis=1)  # uneven level spacing
    for level in range(10):
        lob[:, 4 * level] = mid + gap[:, level]
        lob[:, 4 * level + 2] = mid - gap[:, level]
        lob[:, 4 * level + 1] = rng.integers(1, 900, n)
        lob[:, 4 * level + 3] = rng.integers(1, 900, n)
    assert np.allclose(stationary_prices(lob)[:, 0], lob[:, 0] / mid - 1)
    assert np.allclose(stationary_prices(lob)[:, 1], lob[:, 2] / mid - 1)
    # The z-score is fitted on the first 40 rows only and then applied to all rows.
    mean, std = fit_price_stats(lob[:40])
    assert mean.shape == std.shape == (20,) and (mean[0::2] > 0).all() and (mean[1::2] < 0).all()
    scaled = scale_rows(lob, mean, std)
    assert np.allclose(scaled[:40, 0::2].mean(axis=0), 0, atol=1e-3)
    assert np.allclose(scaled[:40, 0::2].std(axis=0), 1, atol=1e-2)
    assert np.allclose(scaled[:, 0], (lob[:, 0] / mid - 1 - mean[0]) / std[0], atol=1e-4)
    wide = lob.copy()
    wide[:, 0] += 5.0  # an ask far outside the fitted range is clipped, not passed through
    assert scale_rows(wide, mean, std)[:, 0].tolist() == [10.0] * n
    assert np.array_equal(scaled[:, 1::2], lob[:, 1::2].astype(np.float32))
    changed = lob.copy()
    changed[40:, 0] += 0.5
    assert np.array_equal(fit_price_stats(changed[:40])[0], mean)
    peak = window_size_max(lob, 50)
    assert not peak[:49].any()
    assert np.array_equal(peak[60], lob[11:61, 1::2].max(axis=0).astype(np.float32))

    ends = torch.tensor([49, 60, 79])
    windows = gather_windows(torch.from_numpy(scaled), torch.from_numpy(peak), ends, 50)
    assert windows.shape == (3, 50, 40)
    sizes = windows[:, :, 1::2]
    assert float(sizes.max()) == 1.0 and float(sizes.min()) > 0.0
    assert torch.allclose(sizes.amax(dim=1), torch.ones(3, 20))
    # Nothing after the window's last row reaches the window.
    later = lob.copy()
    later[61:] *= 3.0
    again = gather_windows(
        torch.from_numpy(scale_rows(later, mean, std)),
        torch.from_numpy(window_size_max(later, 50)),
        ends,
        50,
    )
    assert torch.equal(again[:2], windows[:2])
    # Gathering does not write into the per-row array it reads from.
    assert torch.equal(torch.from_numpy(scaled), torch.from_numpy(scale_rows(lob, mean, std)))


def test_labels_follow_the_published_formula() -> None:
    mid = np.arange(1.0, 41.0)
    move = relative_move(mid, 10)
    assert np.isnan(move[:9]).all() and np.isnan(move[30:]).all()
    for t in (9, 17, 29):
        past = mid[t - 9 : t + 1].mean()
        future = mid[t + 1 : t + 11].mean()
        assert move[t] == pytest.approx((future - past) / past)
    # Changing a mid after the label's horizon, or before its lookback, changes nothing.
    other = mid.copy()
    other[[0, 35]] += 5.0
    assert relative_move(other, 10)[15] == move[15]
    assert np.isnan(relative_move(mid[:19], 10)).all()

    labels = direction_labels(np.array([np.nan, 2e-5, 1e-5, 0.0, -9e-6, -1e-5, -3e-5]), 1e-5)
    assert labels.tolist() == [-1, UP, UP, STATIONARY, STATIONARY, DOWN, DOWN]
    assert (UP, STATIONARY, DOWN) == (0, 1, 2)


def test_windows_stay_inside_one_session_and_one_split() -> None:
    tapes = [event_tape(1, "20000103"), event_tape(2, "20000104"), event_tape(3, "20000105")]
    data = build_model_data(tapes)
    windows = prepare_windows(data, val_dates=("20000104",), test_dates=("20000105",))
    segments = data.segments()
    for name, (lo, hi) in zip(("train", "val", "test"), segments, strict=True):
        ends = windows.ends[name]
        assert len(ends) > 100
        assert ends.min() - 49 >= lo and ends.max() + 10 < hi
        assert data.valid[ends].all()
        assert not np.isnan(windows.move[ends]).any()
    # The balancing threshold and the price scaling are training-only statistics.
    alpha = balanced_alpha(windows.move[windows.ends["train"]])
    changed = build_model_data(tapes[:1] + [event_tape(8, "20000104"), event_tape(9, "20000105")])
    again = prepare_windows(changed, val_dates=("20000104",), test_dates=("20000105",))
    assert balanced_alpha(again.move[again.ends["train"]]) == alpha
    assert np.array_equal(again.price_mean, windows.price_mean)
    assert np.array_equal(again.price_std, windows.price_std)
    lo, hi = segments[0]
    assert torch.equal(again.scaled[lo:hi], windows.scaled[lo:hi])
    with pytest.raises(ValueError):
        prepare_windows(data, val_dates=("20000103",), test_dates=("20000104",))  # val before train
    with pytest.raises(ValueError):
        prepare_windows(data, test_dates=("20991231",))


def test_linear_baselines_use_only_the_past_and_the_training_rows() -> None:
    tapes = [event_tape(1, "20000103"), event_tape(2, "20000104"), event_tape(3, "20000105")]
    data = build_model_data(tapes)
    windows = prepare_windows(data, val_dates=("20000104",), test_dates=("20000105",))
    rows = windows.ends["train"][:50]
    features = hand_features(data, rows)
    row = int(rows[7])
    bid, ask = data.lob[row, 3], data.lob[row, 1]
    assert features[7, 0] == pytest.approx((bid - ask) / (bid + ask))
    assert features[7, 1] == pytest.approx(data.mid[row] / data.mid[row - 9 : row + 1].mean() - 1)
    # A label that is exactly the sign of the past move is found by the momentum
    # baseline and not by the imbalance one.
    labels = np.full(len(data), -1, dtype=np.int64)
    for name in windows.ends:
        momentum = hand_features(data, windows.ends[name])[:, 1]
        labels[windows.ends[name]] = np.where(momentum > 0, 0, np.where(momentum < 0, 2, 1))
    scores = linear_baselines(data, windows.ends, labels)
    assert scores["imbalance_and_momentum"]["test"]["accuracy"] > 0.85  # type: ignore[index]
    assert (
        scores["imbalance"]["test"]["accuracy"]  # type: ignore[index]
        < scores["imbalance_and_momentum"]["test"]["accuracy"] - 0.1  # type: ignore[index]
    )
    # Validation and test rows do not move the fit.
    changed = build_model_data(tapes[:1] + [event_tape(8, "20000104"), event_tape(9, "20000105")])
    again = prepare_windows(changed, val_dates=("20000104",), test_dates=("20000105",))
    labels_again = np.full(len(changed), -1, dtype=np.int64)
    labels_again[again.ends["train"]] = labels[windows.ends["train"]]
    for name in ("val", "test"):
        labels_again[again.ends[name]] = 1
    rerun = linear_baselines(changed, again.ends, labels_again)
    assert rerun["imbalance"]["train"] == scores["imbalance"]["train"]  # type: ignore[index]


def test_classification_report_arithmetic() -> None:
    truth = np.array([0, 0, 1, 1, 2, 2])
    guess = np.array([0, 1, 1, 1, 2, 0])
    report = classification_report(truth, guess)
    assert report["accuracy"] == pytest.approx(4 / 6)
    assert report["per_class"]["stationary"]["precision"] == pytest.approx(2 / 3)  # type: ignore[index]
    assert report["per_class"]["stationary"]["recall"] == pytest.approx(1.0)  # type: ignore[index]
    assert report["confusion_rows_true_cols_predicted"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]


def test_pretraining_learns_and_feeds_the_rl_bridge(tmp_path: Path) -> None:
    tapes = [event_tape(1, "20000103"), event_tape(2, "20000104"), event_tape(3, "20000105")]
    data = build_model_data(tapes)
    torch.set_num_threads(2)
    model, report = pretrain(
        data,
        val_dates=("20000104",),
        test_dates=("20000105",),
        alpha=None,
        stride=2,
        epochs=3,
        patience=3,
        batch=128,
    )
    assert report["alpha_source"] == "balanced on training dates"
    assert report["backbone_parameters"] == 176_320
    shares = report["class_shares"]["train"]  # type: ignore[index]
    assert all(0.2 < share < 0.5 for share in shares.values())
    history = report["history"]
    assert 1 <= len(history) <= 3  # type: ignore[arg-type]
    assert all(np.isfinite(step["train_loss"]) for step in history)  # type: ignore[union-attr]
    assert {"train", "val", "test"} <= set(report)
    assert report["early_stopping_on"] == "validation dates"

    checkpoint = tmp_path / "attn_lob.pt"
    save_checkpoint(model, report, checkpoint)
    from marketmaker.model.bridge import attach_features

    label = attach_features(data, str(checkpoint))
    assert label.startswith("attn-lob pretrained")
    assert data.features is not None and data.features.shape == (len(data), 64)
    lo, hi = data.segments()[1]
    assert not data.features[lo : lo + 49].any()  # no window reaches into the previous session
    assert data.features[lo + 49 : hi].any()
    # A session's features do not depend on the other sessions in the dataset.
    alone = build_model_data(tapes[1:2])
    attach_features(alone, str(checkpoint))
    assert np.allclose(alone.features, data.features[lo:hi], atol=1e-6)
    assert attach_features(alone, None).startswith("random-init")
    with pytest.raises(ValueError):
        attach_features(alone, str(checkpoint), window=40)


def test_pretrain_cli_writes_only_outside_the_repository(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    tape_dir = tmp_path / "tapes"
    tape_dir.mkdir()
    for seed, day in ((1, "20000103"), (2, "20000104")):
        event_tape(seed, day, seconds=60).save(tape_dir / f"TEST_{day}.json.gz")
    out = tmp_path / "pretrain"
    args = ["--tapes", str(tape_dir), "--out", str(out), "--test-dates", "20000104"]
    args += ["--epochs", "1", "--stride", "4", "--alpha-from-train", "--threads", "2"]
    assert pretrain_main(args) == 0
    brief = json.loads(capsys.readouterr().out)
    assert brief["windows"]["train"] > 0 and brief["windows"]["test"] > 0
    metrics = json.loads((out / "pretrain_metrics.json").read_text())
    assert metrics["test_dates"] == ["20000104"] and metrics["dates"] == ["20000103", "20000104"]
    assert json.loads(metrics["grids"][0])["every_events"] == 4
    assert (out / "attn_lob.pt").exists()
    inside = Path(__file__).resolve().parents[1] / "outputs" / "x"
    with pytest.raises(SystemExit):
        pretrain_main(["--tapes", str(tape_dir), "--out", str(inside)])


def test_window_reference_keeps_the_price_path_and_uses_only_the_past() -> None:
    """Prices against the mid of the window's latest row, recomputed by hand."""
    rng = np.random.default_rng(3)
    n = 90
    lob = np.empty((n, 40))
    mid = 100 + rng.normal(0, 0.05, n).cumsum()
    for level in range(10):
        lob[:, 4 * level] = mid + 0.01 * (level + 1)
        lob[:, 4 * level + 2] = mid - 0.01 * (level + 1)
        lob[:, 4 * level + 1] = rng.integers(1, 900, n)
        lob[:, 4 * level + 3] = rng.integers(1, 900, n)
    raw, row_mid = window_price_inputs(lob)
    assert np.allclose(row_mid, mid) and raw.dtype == np.float32
    rows, mids = torch.from_numpy(raw), torch.from_numpy(row_mid)
    peak = torch.from_numpy(window_size_max(lob, 50))
    train_ends = torch.arange(49, 70)
    mean, std = fit_window_price_stats(rows, mids, train_ends, 50)
    by_hand = np.concatenate([lob[e - 49 : e + 1, 0::2] / mid[e] - 1 for e in train_ends.tolist()])
    assert np.allclose(mean, by_hand.mean(axis=0), atol=1e-7)
    assert np.allclose(std, by_hand.std(axis=0), rtol=1e-3)
    anchor = (
        mids,
        torch.from_numpy(mean.astype(np.float32)),
        torch.from_numpy(std.astype(np.float32)),
    )
    ends = torch.tensor([60, 85])
    windows = gather_windows(rows, peak, ends, 50, anchor)
    expected = (lob[11:61, 0::2] / mid[60] - 1 - mean) / std
    assert np.allclose(windows[0, :, 0::2].numpy(), np.clip(expected, -10, 10), atol=2e-3)
    # The best ask of the latest row sits half a spread above its own mid; earlier rows
    # carry the path, which the per-row scaling throws away.
    path = windows[0, :, 0].numpy() * std[0] + mean[0]
    assert np.allclose(path, (mid[11:61] + 0.01) / mid[60] - 1, atol=1e-6)
    assert np.ptp(path) > 10 * np.ptp(stationary_prices(lob)[11:61, 0])
    # Rows after a window's latest row never reach it, and the inputs are not written to.
    later = lob.copy()
    later[61:] *= 1.5
    raw_later, mid_later = window_price_inputs(later)
    again = gather_windows(
        torch.from_numpy(raw_later),
        torch.from_numpy(window_size_max(later, 50)),
        ends,
        50,
        (torch.from_numpy(mid_later), anchor[1], anchor[2]),
    )
    assert torch.equal(again[0], windows[0]) and not torch.equal(again[1], windows[1])
    assert torch.equal(rows, torch.from_numpy(window_price_inputs(lob)[0]))


def test_last_mid_label_is_only_the_move_after_the_decision() -> None:
    mid = np.arange(1.0, 41.0)
    move = relative_move(mid, 10, "last-mid")
    assert np.isnan(move[:9]).all() and np.isnan(move[30:]).all()
    assert move[17] == pytest.approx((mid[18:28].mean() - mid[17]) / mid[17])
    earlier = mid.copy()
    earlier[:17] += 5.0  # what happened before the decision row does not enter the label
    assert relative_move(earlier, 10, "last-mid")[17] == move[17]
    assert relative_move(earlier, 10)[17] != relative_move(mid, 10)[17]
    with pytest.raises(ValueError):
        relative_move(mid, 10, "next")


def test_window_reference_trains_and_feeds_the_rl_bridge(tmp_path: Path) -> None:
    tapes = [event_tape(1, "20000103"), event_tape(2, "20000104"), event_tape(3, "20000105")]
    data = build_model_data(tapes)
    torch.set_num_threads(2)
    with pytest.raises(ValueError):
        prepare_windows(data, price_reference="day")
    model, report = pretrain(
        data,
        val_dates=("20000104",),
        test_dates=("20000105",),
        alpha=None,
        stride=4,
        epochs=1,
        batch=128,
        price_reference="window",
        label_base="last-mid",
    )
    assert report["price_reference"] == "window" and report["label_base"] == "last-mid"
    by_date = report["by_date"]
    assert by_date["20000104"]["split"] == "val" and by_date["20000105"]["split"] == "test"  # type: ignore[index]
    assert by_date["20000105"]["samples"] == report["test"]["samples"]  # type: ignore[index]
    # The fitted price scaling comes from the training date alone.
    changed = build_model_data(tapes)
    lo, _ = changed.segments()[1]
    changed.lob[lo:, 0::2] *= 1.01
    again = prepare_windows(
        changed, val_dates=("20000104",), test_dates=("20000105",), price_reference="window"
    )
    assert np.array_equal(again.price_mean, np.asarray(report["price_mean"]))

    checkpoint = tmp_path / "attn_lob.pt"
    save_checkpoint(model, report, checkpoint)
    from marketmaker.model.bridge import attach_features

    attach_features(data, str(checkpoint))
    assert data.features is not None and np.isfinite(data.features).all()
    lo, hi = data.segments()[1]
    alone = build_model_data(tapes[1:2])
    attach_features(alone, str(checkpoint))
    assert np.allclose(alone.features, data.features[lo:hi], atol=1e-6)
    # The stored reference decides the scaling: read as per-row, the features differ.
    state = torch.load(checkpoint, weights_only=False)
    state.pop("price_reference")
    torch.save(state, checkpoint)
    attach_features(alone, str(checkpoint))
    assert not np.allclose(alone.features, data.features[lo:hi], atol=1e-6)


def test_direction_report_sees_a_signal_that_accuracy_would_miss() -> None:
    rng = np.random.default_rng(0)
    n = 20_000
    score = rng.normal(0, 1, n)
    move = 0.1 * score + rng.normal(0, 1, n)  # weak but real
    labels = np.where(move > 0.43, 0, np.where(move < -0.43, 2, 1))
    predicted = np.where(score > 0.43, 0, np.where(score < -0.43, 2, 1))
    report = direction_report(move, labels, predicted, score)
    assert report["score_move_correlation"] == pytest.approx(0.1, abs=0.02)
    both = (labels != 1) & (predicted != 1)
    assert report["directional_rows"] == int(both.sum())
    assert report["sign_match_when_both_directional"] == pytest.approx(
        (labels[both] == predicted[both]).mean()
    )
    assert 0.52 < report["sign_match_when_both_directional"] < 0.62
    assert classification_report(labels, predicted)["accuracy"] < 0.37
    flat = direction_report(move, labels, np.ones(n, dtype=np.int64), np.zeros(n))
    assert flat == {"directional_rows": 0}


def test_log_sizes_keep_the_imbalance_and_are_fitted_on_training_rows() -> None:
    rng = np.random.default_rng(5)
    n = 300
    lob = np.empty((n, 40))
    for level in range(10):
        lob[:, 4 * level] = 100.01 + 0.01 * level
        lob[:, 4 * level + 2] = 100.00 - 0.01 * level
        lob[:, 4 * level + 1] = np.round(np.exp(rng.normal(5, 1.5, n)))  # heavy-tailed
        lob[:, 4 * level + 3] = np.round(np.exp(rng.normal(5, 1.5, n)))
    mean, std = fit_size_stats(lob[:200])
    assert mean.shape == std.shape == (20,)
    rows = log_sizes(scale_rows(lob, *fit_price_stats(lob[:200])), lob, mean, std)
    assert rows.dtype == np.float32
    assert np.allclose(rows[:, 1], (np.log1p(lob[:, 1]) - mean[0]) / std[0], atol=1e-5)
    assert np.allclose(rows[:200, 1::2].mean(axis=0), 0, atol=1e-4)
    assert np.array_equal(rows[:, 0::2], scale_rows(lob, *fit_price_stats(lob[:200]))[:, 0::2])
    # Later rows do not move the fitted scale.
    changed = lob.copy()
    changed[200:, 1::2] *= 50
    assert np.array_equal(fit_size_stats(changed[:200])[0], mean)
    # The bid-minus-ask difference of the best level tracks the imbalance far better than
    # the max-normed columns do.
    imbalance = (lob[:, 3] - lob[:, 1]) / (lob[:, 3] + lob[:, 1])
    log_gap = rows[:, 3] * std[1] - rows[:, 1] * std[0]
    peak = window_size_max(lob, 50)
    ends = np.arange(49, n)
    max_gap = lob[ends, 3] / peak[ends, 1] - lob[ends, 1] / peak[ends, 0]
    assert np.corrcoef(log_gap, imbalance)[0, 1] > 0.9
    assert np.corrcoef(log_gap[ends], imbalance[ends])[0, 1] > (
        np.corrcoef(max_gap, imbalance[ends])[0, 1] + 0.1
    )
    # With a size maximum of ones the gathered window carries the log sizes unchanged.
    windows = gather_windows(torch.from_numpy(rows), torch.ones(n, 20), torch.tensor([120]), 50)
    assert torch.equal(windows[0, :, 1::2], torch.from_numpy(rows[71:121, 1::2]))


def test_log_size_checkpoint_feeds_the_rl_bridge(tmp_path: Path) -> None:
    tapes = [event_tape(1, "20000103"), event_tape(2, "20000104")]
    data = build_model_data(tapes)
    torch.set_num_threads(2)
    with pytest.raises(ValueError):
        prepare_windows(data, size_scaling="rank")
    model, report = pretrain(
        data,
        test_dates=("20000104",),
        alpha=None,
        stride=4,
        epochs=1,
        batch=128,
        price_reference="window",
        label_base="last-mid",
        size_scaling="log",
        horizon=1,
    )
    assert report["size_scaling"] == "log" and len(report["size_mean"]) == 20  # type: ignore[arg-type]
    checkpoint = tmp_path / "attn_lob.pt"
    save_checkpoint(model, report, checkpoint)
    from marketmaker.model.bridge import attach_features

    attach_features(data, str(checkpoint))
    assert data.features is not None and np.isfinite(data.features).all()
    lo, hi = data.segments()[1]
    alone = build_model_data(tapes[1:2])
    attach_features(alone, str(checkpoint))
    assert np.allclose(alone.features, data.features[lo:hi], atol=1e-6)
    state = torch.load(checkpoint, weights_only=False)
    state["size_scaling"] = "window-max"
    torch.save(state, checkpoint)
    attach_features(alone, str(checkpoint))
    assert not np.allclose(alone.features, data.features[lo:hi], atol=1e-6)


def test_drop_stationary_trains_on_directional_rows_only() -> None:
    tapes = [event_tape(1, "20000103"), event_tape(2, "20000104")]
    data = build_model_data(tapes)
    torch.set_num_threads(2)
    kwargs = dict(test_dates=("20000104",), alpha=None, epochs=1, batch=128, label_base="last-mid")
    _, full = pretrain(data, **kwargs)  # type: ignore[arg-type]
    _, directional = pretrain(data, drop_stationary=True, **kwargs)  # type: ignore[arg-type]
    share = full["class_shares"]["train"]["stationary"]  # type: ignore[index]
    assert directional["drop_stationary"] is True and full["drop_stationary"] is False
    assert directional["training_windows_used"] == pytest.approx(
        full["training_windows_used"] * (1 - share), abs=1
    )
    # The test rows and their labels are the same either way.
    assert directional["test"]["samples"] == full["test"]["samples"]  # type: ignore[index]
    assert directional["class_shares"] == full["class_shares"]
    assert directional["early_stopping_on"] == "training, up/down rows only"
    assert full["early_stopping_on"] == "training"

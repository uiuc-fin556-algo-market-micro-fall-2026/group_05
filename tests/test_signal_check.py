"""Signal measurement without a network. Synthetic data only."""

from __future__ import annotations

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from marketmaker.model.attn_lob import DOWN, STATIONARY, UP, direction_labels  # noqa: E402
from marketmaker.model.signal_check import (  # noqa: E402
    main,
    relate,
    session_report,
    signals_at_rows,
)


def planted_book(seed: int, n: int, strength: float) -> tuple[np.ndarray, np.ndarray]:
    """A one-tick-wide book whose next mid step leans the way of the best-level imbalance."""
    rng = np.random.default_rng(seed)
    imbalance = np.clip(rng.normal(0, 0.5, n), -0.95, 0.95)
    up = rng.random(n) < 0.5 + 0.5 * strength * imbalance
    step = np.where(rng.random(n) < 0.3, np.where(up, 0.01, -0.01), 0.0)
    mid = 100.005 + np.concatenate([[0.0], np.cumsum(step[:-1])])
    lob = np.empty((n, 40))
    for level in range(10):
        lob[:, 4 * level] = mid + 0.005 + 0.01 * level
        lob[:, 4 * level + 2] = mid - 0.005 - 0.01 * level
        lob[:, 4 * level + 1] = 500.0
        lob[:, 4 * level + 3] = 500.0
    lob[:, 1] = 500.0 * (1 - imbalance)
    lob[:, 3] = 500.0 * (1 + imbalance)
    return lob, mid


def test_signals_are_the_stated_formulas_and_use_only_the_past() -> None:
    lob, mid = planted_book(0, 200, 0.5)
    signals = signals_at_rows(lob, mid, lookback=10)
    t = 57
    bid, ask = lob[t, 3], lob[t, 1]
    assert signals["imbalance_1"][t] == pytest.approx((bid - ask) / (bid + ask))
    bids, asks = lob[t, 3:20:4].sum(), lob[t, 1:20:4].sum()
    assert signals["imbalance_5"][t] == pytest.approx((bids - asks) / (bids + asks))
    micro = (lob[t, 0] * bid + lob[t, 2] * ask) / (bid + ask)
    assert signals["microprice"][t] == pytest.approx(micro / mid[t] - 1)
    assert signals["momentum"][t] == pytest.approx(mid[t] / mid[t - 9 : t + 1].mean() - 1)
    assert np.isnan(signals["momentum"][:9]).all()
    later_lob, later_mid = lob.copy(), mid.copy()
    later_lob[t + 1 :] *= 2.0
    later_mid[t + 1 :] *= 2.0
    again = signals_at_rows(later_lob, later_mid, lookback=10)
    for name, values in signals.items():
        assert np.array_equal(values[10 : t + 1], again[name][10 : t + 1]), name


def test_a_planted_signal_is_found_and_its_absence_is_reported() -> None:
    lob, mid = planted_book(1, 40_000, 0.6)
    valid = np.ones(len(mid), dtype=bool)
    found = session_report(lob, mid, valid, (1, 10))
    assert found["share_rows_spread_one_tick"] == 1.0
    assert found["half_spread_bp"] == pytest.approx(0.5, abs=0.01)
    assert 0.25 < found["share_rows_mid_changed_since_previous_row"] < 0.35
    near = found["horizons"]["1"]["imbalance_1"]  # type: ignore[index]
    assert near["pearson"] > 0.08 and near["rank_correlation"] > 0.08
    assert near["sign_match_when_mid_moved"] > 0.6
    assert near["top_tenth_forward_bp"] > 0.05 > -0.05 > near["bottom_tenth_forward_bp"]
    # The imbalance is redrawn every row, so ten rows ahead it says much less.
    far = found["horizons"]["10"]["imbalance_1"]  # type: ignore[index]
    assert abs(far["pearson"]) < near["pearson"] / 2

    flat_lob, flat_mid = planted_book(2, 40_000, 0.0)
    none = session_report(flat_lob, flat_mid, valid, (1,))
    stats = none["horizons"]["1"]["imbalance_1"]  # type: ignore[index]
    assert abs(stats["pearson"]) < 0.02 and abs(stats["sign_match_when_mid_moved"] - 0.5) < 0.02


def test_invalid_rows_never_enter_a_statistic() -> None:
    lob, mid = planted_book(3, 5_000, 0.6)
    valid = np.ones(len(mid), dtype=bool)
    clean = session_report(lob[:2_000], mid[:2_000], valid[:2_000], (1, 5))
    broken_lob, broken_mid = lob.copy(), mid.copy()
    valid[2_000:] = False
    broken_lob[2_000:] = 0.0
    broken_mid[2_000:] = 0.0
    assert session_report(broken_lob, broken_mid, valid, (1, 5)) == clean


def test_relate_handles_ties_and_too_few_rows() -> None:
    assert relate(np.arange(5.0), np.arange(5.0)) == {"rows": 5}
    signal = np.tile([-1.0, 1.0], 50)
    forward = np.tile([-1e-4, 1e-4], 50)
    forward[::10] = 0.0  # ties in the forward return
    stats = relate(signal, forward)
    assert stats["sign_match_when_mid_moved"] == 1.0 and stats["rows_where_mid_moved"] == 90
    assert stats["rank_correlation"] > 0.9


def test_zero_moves_are_stationary_also_with_a_zero_threshold() -> None:
    move = np.array([0.0, 1e-4, -1e-4, np.nan])
    assert direction_labels(move, 0.0).tolist() == [STATIONARY, UP, DOWN, -1]
    assert direction_labels(move, 1e-4).tolist() == [STATIONARY, UP, DOWN, -1]
    assert direction_labels(move, 2e-4).tolist() == [STATIONARY, STATIONARY, STATIONARY, -1]


def test_cli_prints_aggregates_and_refuses_to_write_inside_the_repository(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    from test_attn_lob import event_tape

    tape_dir = tmp_path / "tapes"
    tape_dir.mkdir()
    event_tape(1, "20000103", seconds=60).save(tape_dir / "TEST_20000103.json.gz")
    out = tmp_path / "signal.json"
    assert main(["--tapes", str(tape_dir), "--horizons", "1", "5", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "TEST_20000103 rows=" in printed and " h=5 " in printed
    assert out.exists()
    inside = Path(__file__).resolve().parents[1] / "outputs" / "signal.json"
    with pytest.raises(SystemExit):
        main(["--tapes", str(tape_dir), "--out", str(inside)])

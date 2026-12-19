"""Drive the existing RL training code with the order-level environment.

The frozen Attn-LOB backbone, the C-PPO and D-DQN learners, the baselines and the
evaluation metrics live in the separate ``paper_replication`` package (module
``paper_replication.rl.tickfill.exp4``). That module builds its own environment from
module-level settings, so :func:`exp4_bound` temporarily points those settings and the
environment constructor at ours and restores them afterwards. Nothing in that package
is modified on disk.

Requires PyTorch and ``paper_replication`` in the active environment.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from marketmaker.execution.tape import DayTape
from marketmaker.model.dataset import PRICE_SCALE, L3ModelData, assign_split, build_model_data
from marketmaker.model.env import FILL_MODES, L3EnvConfig, L3MarketMakingEnv
from marketmaker.model.tuning import Curve, TrainSettings

WINDOW = 50
CHECKPOINT_FORMAT_NAME = "marketmaker-attn-lob-v1"  # mirrors attn_lob.CHECKPOINT_FORMAT

_PATCHED = (
    "EPISODE_LEN",
    "OMEGA",
    "ETA",
    "ZETA",
    "MAX_BIAS",
    "MAX_SPREAD",
    "TOUCH_FLOOR",
    "TRADE_UNIT",
    "QuoteThroughEnv",
)


def _exp4() -> Any:
    from paper_replication.rl.tickfill import exp4

    return exp4


@contextmanager
def exp4_bound(data: L3ModelData, config: L3EnvConfig) -> Iterator[Any]:
    """Run the reference training/evaluation functions against our environment."""
    exp4 = _exp4()
    saved = {name: getattr(exp4, name) for name in _PATCHED}

    def make_env(_data: object = None, _fill_mode: str = "") -> L3MarketMakingEnv:
        return L3MarketMakingEnv(data, config)

    exp4.EPISODE_LEN = config.episode_len
    exp4.OMEGA = config.omega
    exp4.ETA = config.eta
    exp4.ZETA = config.zeta
    exp4.MAX_BIAS = config.max_bias
    exp4.MAX_SPREAD = config.max_spread
    exp4.TOUCH_FLOOR = config.touch_floor
    exp4.TRADE_UNIT = config.trade_unit
    exp4.QuoteThroughEnv = make_env
    try:
        yield exp4
    finally:
        for name, value in saved.items():
            setattr(exp4, name, value)


LEAN_POLICIES = (  # name, quoted width as a share of max_spread, lean in ticks
    ("Lean(15%,+1t)", 0.15, 1.0),
    ("Lean(15%,+2t)", 0.15, 2.0),
    ("Lean(15%,-2t)", 0.15, -2.0),  # deliberately the wrong way round
    ("Lean(50%,+2t)", 0.5, 2.0),
)


def lean_policies(data: L3ModelData, config: L3EnvConfig) -> dict[str, Any]:
    """Fixed-width quotes whose centre follows the best-level size imbalance.

    ``imbalance = (bid size - ask size) / (bid size + ask size)`` of the row the quote is
    made on, so nothing later than the decision is used. The centre moves by
    ``ticks * imbalance``: with more size on the bid the ask is pulled away and the bid
    stays. These are not learned; they ask whether the imbalance signal is worth money
    under each fill rule. The ``-2t`` policy leans the wrong way as a check that any
    gain comes from the signal and not from quoting one-sided.
    """
    bid_size = data.lob[:, 3]
    ask_size = data.lob[:, 1]
    total = bid_size + ask_size
    imbalance = np.divide(bid_size - ask_size, total, out=np.zeros(len(total)), where=total > 0)
    tick_usd = config.tick * 1e-4

    def make(width: float, ticks: float) -> Any:
        def policy(obs: Any, env: Any) -> tuple[float, float, bool]:
            env.lean_usd = ticks * tick_usd * float(imbalance[env.t])
            return 0.0, width, False

        return policy

    return {name: make(width, ticks) for name, width, ticks in LEAN_POLICIES}


AS_SKEWS = (0.5, 2.0, 8.0)  # ticks of reservation shift per trade unit at episode start
AS_KAPPAS = (0.5, 1.5, 4.0)  # decay of fill intensity per tick of distance
AS_VOL_WINDOW = 1000  # decision rows of trailing mid changes behind the variance
AS_MIN_CHANGES = 30  # fewer valid changes than this: fall back to the training level


def as_name(skew: float, kappa: float) -> str:
    return f"AS(g{skew:g},k{kappa:g})"


def trailing_variance(data: L3ModelData, tick_usd: float) -> tuple[np.ndarray, float]:
    """Mean squared mid change (ticks squared per decision row) known at each row.

    Row ``t`` uses the changes that end at rows ``t - AS_VOL_WINDOW + 1 .. t`` of its own
    session, so nothing after the decision is read. A change counts only when both of its
    rows are valid. The second value is the same statistic over every row of the training
    sessions; rows with too few valid changes behind them take that level instead.
    """
    n = len(data)
    squared = np.zeros(n)
    counted = np.zeros(n)
    for lo, hi in data.segments():
        if hi - lo < 2:
            continue
        ok = data.valid[lo + 1 : hi] & data.valid[lo : hi - 1]
        change = np.diff(data.mid[lo:hi]) / tick_usd
        squared[lo + 1 : hi] = np.where(ok, change**2, 0.0)
        counted[lo + 1 : hi] = ok
    train_tapes = sorted({int(data.row_tape[s]) for s in data.train_episode_starts})
    in_train = np.isin(data.row_tape, train_tapes)
    train_count = float(counted[in_train].sum())
    reference = float(squared[in_train].sum()) / train_count if train_count else 0.0
    variance = np.full(n, reference)
    for lo, hi in data.segments():
        total = np.concatenate([[0.0], np.cumsum(squared[lo:hi])])
        count = np.concatenate([[0.0], np.cumsum(counted[lo:hi])])
        back = np.maximum(np.arange(1, hi - lo + 1) - AS_VOL_WINDOW, 0)
        window_total = total[1:] - total[back]
        window_count = count[1:] - count[back]
        enough = window_count >= AS_MIN_CHANGES
        variance[lo:hi] = np.where(enough, window_total / np.maximum(window_count, 1.0), reference)
    return variance, reference


def as_policies(data: L3ModelData, config: L3EnvConfig) -> dict[str, Any]:
    """Avellaneda-Stoikov quotes on a small parameter grid, in ticks and decision rows.

    With inventory ``q`` in trade units, variance ``s2`` of the mid per row and ``left``
    rows to the end of the episode::

        reservation price = mid - q * gamma * s2 * left
        quoted width      = gamma * s2 * left + (2 / gamma) * ln(1 + gamma / kappa)

    ``s2`` is the trailing variance of :func:`trailing_variance`, so quotes widen and
    lean harder when the market moves more. ``gamma`` is fixed per policy as
    ``skew / (training variance * episode_len)``: under training-day volatility one
    trade unit moves the reservation price by ``skew`` ticks at the start of an episode.
    ``kappa`` is per tick. The result is expressed through the two reference actions, so
    these policies quote inside exactly the range the learned agents have (bias capped
    at ``max_bias``, width at ``max_spread``). Parameters are meant to be chosen on the
    validation dates; see ``selected_on_validation`` in the experiment summary.
    """
    tick_usd = config.tick * PRICE_SCALE
    variance, reference = trailing_variance(data, tick_usd)

    def make(skew: float, kappa: float) -> Any:
        gamma = skew / (reference * config.episode_len) if reference > 0 else 0.0
        base = (2.0 / gamma) * math.log1p(gamma / kappa) if gamma > 0 else 2.0 / kappa

        def policy(obs: Any, env: Any) -> tuple[float, float, bool]:
            left = 1.0 - (env.t - env.start) / config.episode_len
            ratio = float(variance[env.t]) / reference if reference > 0 else 1.0
            risk = skew * ratio * left  # gamma * s2 * left, in ticks per trade unit
            bias = abs(env.inv) * risk * tick_usd
            width = (risk + base) * tick_usd
            a1 = min(1.0, bias / config.max_bias) if config.max_bias > 0 else 0.0
            a2 = min(1.0, width / config.max_spread) if config.max_spread > 0 else 0.0
            return a1, a2, False

        return policy

    return {as_name(g, k): make(g, k) for g in AS_SKEWS for k in AS_KAPPAS}


POLICY_FAMILIES = {"AS grid": "AS(", "Fixed": "Fixed(", "Lean": "Lean("}


def select_on_validation(table: dict[str, dict[str, float]]) -> dict[str, str]:
    """Per family of rule policies, the member with the best mean validation PnL."""
    chosen: dict[str, str] = {}
    for family, prefix in POLICY_FAMILIES.items():
        members = {name: m["pnl_mean_usd"] for name, m in table.items() if name.startswith(prefix)}
        if members:
            chosen[family] = max(sorted(members), key=lambda name: members[name])
    return chosen


def attach_features(
    data: L3ModelData,
    checkpoint: str | None,
    *,
    window: int = WINDOW,
    device: str = "cpu",
    seed: int = 0,
) -> str:
    """Compute frozen-backbone features for every row that has a full lookback.

    Windows are formed inside each session only. Rows without a full window keep zeros
    and are never used as decision rows. Returns a label describing the backbone.

    A checkpoint written by :mod:`marketmaker.model.pretrain` loads the paper-aligned
    network of :mod:`marketmaker.model.attn_lob` (64 features). Any other checkpoint is
    treated as the earlier crypto-trained network from ``paper_replication`` (192
    features) and is kept only for comparison. With ``checkpoint=None`` the
    paper-aligned network is randomly initialised and the price scaling is fitted on
    all rows given, which is only good for checking that the pipeline runs.
    """
    import torch

    state = None
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    ours = isinstance(state, dict) and state.get("format") == CHECKPOINT_FORMAT_NAME
    if state is not None and not ours:
        return _attach_legacy_features(data, state, window=window, device=device)

    from marketmaker.model.attn_lob import (
        AttnLOB,
        fit_price_stats,
        gather_windows,
        log_sizes,
        scale_rows,
        window_price_inputs,
        window_size_max,
    )

    torch.manual_seed(seed)
    model = AttnLOB()
    label = "random-init (pipeline check only)"
    reference = "row" if state is None else state.get("price_reference", "row")
    if state is not None:
        if state.get("window") != window:
            raise ValueError("checkpoint was trained with a different window length")
        model.load_state_dict(state["state_dict"])
        price_mean = np.asarray(state["price_mean"], dtype=np.float64)
        price_std = np.asarray(state["price_std"], dtype=np.float64)
        label = "attn-lob pretrained on fill tapes"
    else:
        price_mean, price_std = fit_price_stats(data.lob[data.valid])
    model.to(device).eval()
    features = np.zeros((len(data), model.embed_dim), dtype=np.float64)
    for lo, hi in data.segments():
        if hi - lo < window:
            continue
        anchor = None
        if reference == "window":
            raw, row_mid = window_price_inputs(data.lob[lo:hi])
            scaled = torch.from_numpy(raw).to(device)
            anchor = (
                torch.from_numpy(row_mid).to(device),
                torch.from_numpy(price_mean.astype(np.float32)).to(device),
                torch.from_numpy(price_std.astype(np.float32)).to(device),
            )
        else:
            scaled = torch.from_numpy(scale_rows(data.lob[lo:hi], price_mean, price_std)).to(device)
        size_max = torch.from_numpy(window_size_max(data.lob[lo:hi], window)).to(device)
        if state is not None and state.get("size_scaling", "window-max") == "log":
            scaled = torch.from_numpy(
                log_sizes(
                    scaled.cpu().numpy(),
                    data.lob[lo:hi],
                    np.asarray(state["size_mean"], dtype=np.float64),
                    np.asarray(state["size_std"], dtype=np.float64),
                )
            ).to(device)
            size_max = torch.ones_like(size_max)
        ends = torch.arange(window - 1, hi - lo, device=device)
        with torch.no_grad():
            for chunk in torch.split(ends, 1024):
                out = model.forward_features(
                    gather_windows(scaled, size_max, chunk, window, anchor)
                )
                first = lo + int(chunk[0])
                features[first : first + len(chunk)] = out.cpu().numpy()
    data.features = features
    return label


def _attach_legacy_features(data: L3ModelData, state: Any, *, window: int, device: str) -> str:
    import torch
    from paper_replication.features.lob_state import normalize_lob_state, rolling_windows
    from paper_replication.models.attn_lob import AttnLOB, AttnLOBConfig

    model = AttnLOB(AttnLOBConfig(dropout=0.3))
    if isinstance(state, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in state:
                state = state[key]
                break
    model.load_state_dict(state)
    model.to(device).eval()
    features = np.zeros((len(data), model.embed_dim), dtype=np.float64)
    for lo, hi in data.segments():
        if hi - lo < window:
            continue
        norm = normalize_lob_state(rolling_windows(data.lob[lo:hi], window), data.depth)
        with torch.no_grad():
            for start in range(0, len(norm), 512):
                batch = torch.from_numpy(norm[start : start + 512]).float().to(device)
                out = model.forward_features(batch).cpu().numpy()
                first = lo + window - 1 + start
                features[first : first + len(out)] = out
    data.features = features
    return "legacy checkpoint (earlier network, not trained on this market)"


def run_experiment(
    tapes: list[DayTape],
    config: L3EnvConfig,
    out_dir: Path,
    *,
    checkpoint: str | None = None,
    fill_modes: tuple[str, ...] = FILL_MODES,
    train_mode: str | None = None,
    cppo_updates: int = 300,
    ddqn_steps: int = 150_000,
    train_frac: float = 0.8,
    test_sessions: int = 0,
    val_dates: tuple[str, ...] = (),
    test_dates: tuple[str, ...] = (),
    seed: int = 0,
    device: str = "cpu",
    agents_dir: Path | None = None,
    baselines_only: bool = False,
    as_grid: bool = False,
    settings: TrainSettings | None = None,
    agents_only: bool = False,
    validation_only: bool = False,
) -> dict[str, object]:
    """Train once, then evaluate every policy under each fill rule on the test episodes.

    With ``agents_dir`` the two agents are loaded from ``cppo.pt`` and ``ddqn.pt`` of an
    earlier run (same backbone and episode settings) instead of being trained again.
    With ``baselines_only`` nothing is trained and only the rule-based policies are
    scored (the two agent rows are left out), for questions about the simulator alone.
    With ``as_grid`` the Avellaneda-Stoikov grid of :func:`as_policies` is scored too.
    With ``settings`` the agents are trained by :mod:`marketmaker.model.tuning` (the same
    loops with those settings) and, if it asks for checkpoints, the weights kept are the
    ones with the best mean PnL on the validation episodes under the training fill rule.
    ``agents_only`` scores the two agents and no rule policy. ``validation_only`` leaves
    the test dates unscored: runs that only compete for selection never see them.

    Agents are trained under ``train_mode`` (default: ``config.fill_mode``) and the
    same trained agents and baselines are scored under every rule in ``fill_modes``,
    so differences between rules are differences in execution assumptions only.
    Whole dates named in ``val_dates`` are scored the same way and reported separately;
    they are never trained on. Only aggregate metrics are written.
    """
    data = build_model_data(tapes)
    backbone = attach_features(data, checkpoint, device=device, seed=seed)
    assign_split(
        data,
        config.episode_len,
        WINDOW,
        train_frac=train_frac,
        test_sessions=test_sessions,
        val_dates=val_dates,
        test_dates=test_dates,
    )
    if not data.train_episode_starts or not data.test_episode_starts:
        raise ValueError("not enough valid rows for both training and test episodes")
    if validation_only and not data.val_episode_starts:
        raise ValueError("validation_only needs validation dates")
    train_config = replace(config, fill_mode=train_mode or config.fill_mode)
    curves: dict[str, Curve] = {}
    with exp4_bound(data, train_config) as exp4:

        def validate(policy: Any) -> float:
            # The reference evaluator reads ``test_episode_starts``; lend it validation.
            test_starts = data.test_episode_starts
            data.test_episode_starts = data.val_episode_starts
            try:
                return float(exp4.evaluate_policy(data, policy)["pnl_mean_usd"])
            finally:
                data.test_episode_starts = test_starts

        if baselines_only:
            assert data.features is not None
            cppo = exp4.BetaActorCritic(data.features.shape[1] + 2)
            ddqn = exp4.DuelingQNet(data.features.shape[1] + 2)
        elif agents_dir is None and settings is not None:
            from marketmaker.model import tuning

            scorer = validate if data.val_episode_starts else None
            cppo, curves["C-PPO"] = tuning.train_cppo(
                exp4, data, seed=seed, updates=cppo_updates, settings=settings, validate=scorer
            )
            ddqn, curves["D-DQN"] = tuning.train_ddqn(
                exp4, data, seed=seed, total_steps=ddqn_steps, settings=settings, validate=scorer
            )
        elif agents_dir is None:
            cppo = exp4.train_cppo(data, seed=seed, updates=cppo_updates)
            ddqn = exp4.train_ddqn(data, seed=seed, total_steps=ddqn_steps)
        else:
            import torch

            assert data.features is not None
            obs_dim = data.features.shape[1] + 2
            cppo = exp4.BetaActorCritic(obs_dim)
            ddqn = exp4.DuelingQNet(obs_dim)
            cppo.load_state_dict(torch.load(Path(agents_dir) / "cppo.pt", map_location="cpu"))
            ddqn.load_state_dict(torch.load(Path(agents_dir) / "ddqn.pt", map_location="cpu"))
            cppo.eval()
            ddqn.eval()

    def all_policies(exp4: Any) -> dict[str, Any]:
        policies = exp4.make_policies(data, cppo, ddqn)
        if agents_only:
            return {name: policies[name] for name in ("C-PPO", "D-DQN")}
        policies.update(lean_policies(data, config))
        if as_grid:
            policies.update(as_policies(data, config))
        if baselines_only:
            del policies["C-PPO"], policies["D-DQN"]
        return dict(policies)

    def score() -> dict[str, dict[str, dict[str, float]]]:
        table: dict[str, dict[str, dict[str, float]]] = {}
        for mode in fill_modes:
            with exp4_bound(data, replace(config, fill_mode=mode)) as exp4:
                policies = all_policies(exp4)
                table[mode] = {
                    name: exp4.evaluate_policy(data, policy) for name, policy in policies.items()
                }
        return table

    results = {} if validation_only else score()
    results_val: dict[str, dict[str, dict[str, float]]] = {}
    if data.val_episode_starts:
        # The reference evaluator reads ``test_episode_starts``; lend it the validation
        # episodes and put the test episodes back.
        test_starts = data.test_episode_starts
        data.test_episode_starts = data.val_episode_starts
        try:
            results_val = score()
        finally:
            data.test_episode_starts = test_starts
    from marketmaker.model.diagnostics import diagnose_policy

    diagnostics: dict[str, dict[str, dict[str, object]]] = {}
    for split, starts in (("val", data.val_episode_starts), ("test", data.test_episode_starts)):
        if not starts or (validation_only and split == "test"):
            continue
        diagnostics[split] = {}
        for mode in fill_modes:
            mode_config = replace(config, fill_mode=mode)
            with exp4_bound(data, mode_config) as exp4:
                policies = all_policies(exp4)
                diagnostics[split][mode] = {
                    name: diagnose_policy(data, mode_config, policy, starts)
                    for name, policy in policies.items()
                }
    by_date: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for name, starts in (
        ("train", data.train_episode_starts),
        ("val", data.val_episode_starts),
        ("test", data.test_episode_starts),
    ):
        by_date[name] = {tapes[int(data.row_tape[s])].session for s in starts}
    summary: dict[str, object] = {
        "format": "marketmaker-l3-experiment-v1",
        "symbols": sorted({tape.symbol for tape in tapes}),
        "sessions": len(tapes),
        "rows": len(data),
        "valid_rows": int(data.valid.sum()),
        "train_episodes": len(data.train_episode_starts),
        "val_episodes": len(data.val_episode_starts),
        "test_episodes": len(data.test_episode_starts),
        "split_dates": {name: sorted(dates) for name, dates in by_date.items()},
        "grids": sorted({json.dumps(tape.grid, sort_keys=True) for tape in tapes}),
        "feature_dim": int(data.features.shape[1]) if data.features is not None else 0,
        "backbone": backbone,
        "trained_under": train_config.fill_mode,
        "config": asdict(config),
        "cppo_updates": cppo_updates,
        "ddqn_steps": ddqn_steps,
        "seed": seed,
        "results": results,
        "results_val": results_val,
        # Chosen on validation dates under the training fill rule; never on test dates.
        "selected_on_validation": select_on_validation(results_val.get(train_config.fill_mode, {})),
        "diagnostics": diagnostics,
        "train_settings": asdict(settings) if settings is not None else None,
        # Mean validation PnL of the greedy policy during training; "selected" marks
        # the checkpoint whose weights were kept.
        "learning_curves": curves,
        "scored": "validation dates only" if validation_only else "validation and test dates",
        "agents": "none (baselines only)"
        if baselines_only
        else "trained in this run"
        if agents_dir is None
        else "loaded from an earlier run",
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not baselines_only:
        import torch

        torch.save(cppo.state_dict(), out / "cppo.pt")
        torch.save(ddqn.state_dict(), out / "ddqn.pt")
    return summary

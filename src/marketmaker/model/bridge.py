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
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from marketmaker.execution.tape import DayTape
from marketmaker.model.dataset import L3ModelData, assign_split, build_model_data
from marketmaker.model.env import FILL_MODES, L3EnvConfig, L3MarketMakingEnv

WINDOW = 50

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
    and are never used as decision rows. Returns a label describing the backbone; with
    ``checkpoint=None`` the backbone is randomly initialised, which is only good for
    checking that the pipeline runs.
    """
    import torch
    from paper_replication.features.lob_state import normalize_lob_state, rolling_windows
    from paper_replication.models.attn_lob import AttnLOB, AttnLOBConfig

    torch.manual_seed(seed)
    model = AttnLOB(AttnLOBConfig(dropout=0.3))
    label = "random-init (pipeline check only)"
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if isinstance(state, dict):
            for key in ("model_state_dict", "state_dict"):
                if key in state:
                    state = state[key]
                    break
        model.load_state_dict(state)
        label = "checkpoint"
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
    return label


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
    seed: int = 0,
    device: str = "cpu",
) -> dict[str, object]:
    """Train once, then evaluate every policy under each fill rule on the test episodes.

    Agents are trained under ``train_mode`` (default: ``config.fill_mode``) and the
    same trained agents and baselines are scored under every rule in ``fill_modes``,
    so differences between rules are differences in execution assumptions only.
    Only aggregate metrics are written.
    """
    data = build_model_data(tapes)
    backbone = attach_features(data, checkpoint, device=device, seed=seed)
    assign_split(
        data, config.episode_len, WINDOW, train_frac=train_frac, test_sessions=test_sessions
    )
    if not data.train_episode_starts or not data.test_episode_starts:
        raise ValueError("not enough valid rows for both training and test episodes")
    train_config = replace(config, fill_mode=train_mode or config.fill_mode)
    with exp4_bound(data, train_config) as exp4:
        cppo = exp4.train_cppo(data, seed=seed, updates=cppo_updates)
        ddqn = exp4.train_ddqn(data, seed=seed, total_steps=ddqn_steps)
    results: dict[str, dict[str, dict[str, float]]] = {}
    for mode in fill_modes:
        with exp4_bound(data, replace(config, fill_mode=mode)) as exp4:
            policies = exp4.make_policies(data, cppo, ddqn)
            results[mode] = {
                name: exp4.evaluate_policy(data, policy) for name, policy in policies.items()
            }
    summary: dict[str, object] = {
        "format": "marketmaker-l3-experiment-v1",
        "symbols": sorted({tape.symbol for tape in tapes}),
        "sessions": len(tapes),
        "rows": len(data),
        "valid_rows": int(data.valid.sum()),
        "train_episodes": len(data.train_episode_starts),
        "test_episodes": len(data.test_episode_starts),
        "backbone": backbone,
        "trained_under": train_config.fill_mode,
        "config": asdict(config),
        "cppo_updates": cppo_updates,
        "ddqn_steps": ddqn_steps,
        "seed": seed,
        "results": results,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    import torch

    torch.save(cppo.state_dict(), out / "cppo.pt")
    torch.save(ddqn.state_dict(), out / "ddqn.pt")
    return summary

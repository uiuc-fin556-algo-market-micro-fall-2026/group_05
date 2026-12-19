"""The reference RL trainers with their settings exposed and model selection added.

``exp4.train_cppo`` and ``exp4.train_ddqn`` fix the learning rate, the discount, the
exploration schedule and the replay size inside the function body and return whatever
the weights are after the last step. The two functions here are the same loops with
those numbers as :class:`TrainSettings` and, when ``checkpoints`` is set, with model
selection: at even intervals the greedy policy is scored on the validation episodes and
the weights with the best score are the ones returned. The scores form the learning
curve that is stored with the run.

With the default settings the weights after the last step are exactly the reference
ones (tested), so the last point of a default learning curve is the reference agent.
Scoring uses neither random-number stream of the training loop, so asking for
checkpoints does not change what is trained.

Selection uses validation episodes only. Test dates are never scored here.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

Policy = Callable[[Any, Any], tuple[float, float, bool]]
Validate = Callable[[Policy], float]
Curve = list[dict[str, float]]


@dataclass(frozen=True)
class TrainSettings:
    """Training settings; every default is the value fixed in the reference code."""

    gamma: float = 0.99  # discount per decision, both agents
    # Decisions an exploratory action is kept. A new quote price joins the back of the
    # queue, so drawing a fresh action every decision (1, the reference) means training
    # never holds a queue place for long, while the greedy policy that is scored does.
    # C-PPO keeps each sampled action this long; D-DQN keeps each random action this long
    # and starts them less often, so the share of random decisions is unchanged.
    hold: int = 1
    cppo_lr: float = 3e-4
    cppo_clip: float = 0.0  # largest gradient norm; 0 = no clipping
    cppo_entropy: float = 0.01  # weight of the entropy bonus
    cppo_episodes: int = 16  # episodes collected per update
    ddqn_lr: float = 3e-4
    ddqn_clip: float = 0.0  # largest gradient norm; 0 = no clipping
    ddqn_eps_steps: int = 100_000  # steps over which exploration falls from 100% to the floor
    ddqn_eps_final: float = 0.05  # share of random decisions after that
    ddqn_replay: int = 50_000  # transitions kept for replay
    ddqn_sync: int = 1_000  # steps between copies to the target network
    checkpoints: int = 0  # validation scorings per agent; 0 = return the last weights

    def __post_init__(self) -> None:
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        if min(self.cppo_lr, self.ddqn_lr) <= 0:
            raise ValueError("learning rates must be positive")
        counts = (self.hold, self.cppo_episodes, self.ddqn_eps_steps, self.ddqn_replay)
        if min(*counts, self.ddqn_sync) < 1:
            raise ValueError("counts must be at least 1")
        if not 0.0 <= self.ddqn_eps_final <= 1.0:
            raise ValueError("ddqn_eps_final must be in [0, 1]")
        if min(self.cppo_clip, self.ddqn_clip, self.cppo_entropy, self.checkpoints) < 0:
            raise ValueError("clips, entropy weight and checkpoints cannot be negative")


def parse_settings(pairs: list[str]) -> TrainSettings:
    """``["gamma=0.999", "ddqn_replay=500000"]`` -> settings; unknown names are errors."""
    kinds = {f.name: f.type for f in fields(TrainSettings)}
    values: dict[str, Any] = {}
    for pair in pairs:
        name, sep, text = pair.partition("=")
        if not sep or name not in kinds:
            raise ValueError(f"unknown training setting: {pair!r} (known: {', '.join(kinds)})")
        values[name] = int(float(text)) if kinds[name] == "int" else float(text)
    return TrainSettings(**values)


def checkpoint_marks(total: int, checkpoints: int) -> list[int]:
    """Step counts (1-based, increasing, ending at ``total``) at which to score."""
    if total <= 0 or checkpoints <= 0:
        return []
    return sorted({max(1, round(total * k / checkpoints)) for k in range(1, checkpoints + 1)})


def cppo_policy(model: Any) -> Policy:
    """Greedy C-PPO policy: the mean of each Beta distribution (as the reference scorer)."""
    import torch

    def policy(obs: Any, _env: Any) -> tuple[float, float, bool]:
        with torch.no_grad():
            dist, _ = model.dist_value(torch.from_numpy(obs).float().unsqueeze(0))
            mean = dist.mean.numpy()[0]
        return float(mean[0]), float(mean[1]), False

    return policy


def ddqn_policy(model: Any, actions: list[tuple[float, float] | None]) -> Policy:
    """Greedy D-DQN policy over the reference action presets."""
    import torch

    def policy(obs: Any, _env: Any) -> tuple[float, float, bool]:
        with torch.no_grad():
            action = int(model(torch.from_numpy(obs).float()).argmax())
        preset = actions[action]
        if preset is None:
            return 0.0, 0.0, True
        return preset[0], preset[1], False

    return policy


class _Selector:
    """Keeps the weights with the best validation score seen so far."""

    def __init__(self, total: int, settings: TrainSettings, validate: Validate | None) -> None:
        self.marks = set(checkpoint_marks(total, settings.checkpoints)) if validate else set()
        self.validate = validate
        self.curve: Curve = []
        self.best: float | None = None
        self.state: dict[str, Any] | None = None

    def after(self, done: int, model: Any, policy: Policy) -> None:
        if done not in self.marks or self.validate is None:
            return
        score = float(self.validate(policy))
        self.curve.append({"step": float(done), "validation_pnl_usd": score})
        if self.best is None or score > self.best:
            self.best = score
            self.state = copy.deepcopy(model.state_dict())

    def finish(self, model: Any) -> Curve:
        if self.state is not None:
            model.load_state_dict(self.state)
        chosen = next(
            (i for i, p in enumerate(self.curve) if p["validation_pnl_usd"] == self.best), -1
        )
        for i, point in enumerate(self.curve):
            point["selected"] = float(i == chosen)
        return self.curve


def train_cppo(
    exp4: Any,
    data: Any,
    *,
    seed: int = 0,
    updates: int = 300,
    settings: TrainSettings | None = None,
    validate: Validate | None = None,
) -> tuple[Any, Curve]:
    """``exp4.train_cppo`` with ``settings``; returns the agent and its learning curve."""
    import torch

    cfg = settings or TrainSettings()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = exp4.QuoteThroughEnv(data, "queue")
    model = exp4.BetaActorCritic(data.features.shape[1] + 2)
    optim = torch.optim.Adam(model.parameters(), lr=cfg.cppo_lr)
    selector = _Selector(updates, cfg, validate)
    policy = cppo_policy(model)

    for update in range(updates):
        obs_b, act_b, logp_b, rew_b, val_b, done_b = [], [], [], [], [], []
        for _episode in range(cfg.cppo_episodes):
            obs = env.reset(int(rng.choice(data.train_episode_starts)))
            done = False
            while not done:
                x = torch.from_numpy(obs).float().unsqueeze(0)
                with torch.no_grad():
                    dist, value = model.dist_value(x)
                    a = dist.sample()
                    logp = dist.log_prob(a).sum(-1)
                obs_b.append(obs)
                act_b.append(a.numpy()[0])
                logp_b.append(float(logp))
                val_b.append(float(value))
                a_np = a.numpy()[0]
                reward, scale = 0.0, 1.0
                for _kept in range(cfg.hold):  # one sampled action, kept ``hold`` decisions
                    obs, r, done, _ = env.step(float(a_np[0]), float(a_np[1]))
                    reward += scale * r
                    scale *= cfg.gamma
                    if done:
                        break
                rew_b.append(reward)
                done_b.append(float(done))

        rewards = np.array(rew_b, dtype=np.float64)
        values = np.array(val_b, dtype=np.float64)
        dones = np.array(done_b, dtype=np.float64)
        adv = np.zeros_like(rewards)
        last = 0.0
        discount = cfg.gamma**cfg.hold  # between two sampled actions
        for t in reversed(range(len(rewards))):
            nonterm = 1.0 - dones[t]
            nv = values[t + 1] if t + 1 < len(values) else 0.0
            delta = rewards[t] + discount * nv * nonterm - values[t]
            last = delta + discount * 0.95 * nonterm * last
            adv[t] = last
        returns = adv + values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_t = torch.from_numpy(np.array(obs_b)).float()
        act_t = torch.from_numpy(np.array(act_b)).float().clamp(1e-4, 1 - 1e-4)
        logp_t = torch.tensor(logp_b).float()
        adv_t = torch.from_numpy(adv).float()
        ret_t = torch.from_numpy(returns).float()

        for _epoch in range(4):
            for idx in torch.split(torch.randperm(len(obs_t)), 128):
                dist, value = model.dist_value(obs_t[idx])
                logp = dist.log_prob(act_t[idx]).sum(-1)
                ratio = (logp - logp_t[idx]).exp()
                a_ = adv_t[idx]
                pg = -torch.min(ratio * a_, ratio.clamp(0.8, 1.2) * a_).mean()
                vf = (value - ret_t[idx]).pow(2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = pg + 0.5 * vf - cfg.cppo_entropy * ent
                optim.zero_grad()
                loss.backward()
                if cfg.cppo_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.cppo_clip)
                optim.step()
        selector.after(update + 1, model, policy)
    return model, selector.finish(model)


class _Replay:
    """Fixed-size replay; index 0 is the oldest transition (as ``deque(maxlen=...)``)."""

    def __init__(self, capacity: int, obs_dim: int, dtype: Any) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=dtype)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=dtype)
        self.action = np.zeros(capacity, dtype=np.int64)
        self.reward = np.zeros(capacity, dtype=np.float64)
        self.done = np.zeros(capacity, dtype=np.float64)
        self.size = 0
        self.head = 0  # physical slot of logical index 0

    def __len__(self) -> int:
        return self.size

    def append(self, obs: Any, action: int, reward: float, next_obs: Any, done: float) -> None:
        if self.size < self.capacity:
            slot = self.size
            self.size += 1
        else:
            slot = self.head
            self.head = (self.head + 1) % self.capacity
        self.obs[slot] = obs
        self.next_obs[slot] = next_obs
        self.action[slot] = action
        self.reward[slot] = reward
        self.done[slot] = done

    def slots(self, logical: Any) -> Any:
        return (self.head + logical) % self.capacity


def train_ddqn(
    exp4: Any,
    data: Any,
    *,
    seed: int = 0,
    total_steps: int = 150_000,
    settings: TrainSettings | None = None,
    validate: Validate | None = None,
) -> tuple[Any, Curve]:
    """``exp4.train_ddqn`` with ``settings``; returns the agent and its learning curve."""
    import torch
    from torch import nn

    cfg = settings or TrainSettings()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = exp4.QuoteThroughEnv(data, "queue")
    obs_dim = data.features.shape[1] + 2
    q = exp4.DuelingQNet(obs_dim)
    q_target = exp4.DuelingQNet(obs_dim)
    q_target.load_state_dict(q.state_dict())
    optim = torch.optim.Adam(q.parameters(), lr=cfg.ddqn_lr)
    actions = exp4.DQN_ACTIONS
    selector = _Selector(total_steps, cfg, validate)
    policy = ddqn_policy(q, actions)

    obs = env.reset(int(rng.choice(data.train_episode_starts)))
    replay = _Replay(cfg.ddqn_replay, obs_dim, obs.dtype)
    floor = cfg.ddqn_eps_final
    slope = 0.95 if floor == 0.05 else 1.0 - floor
    kept, kept_action = 0, 0  # decisions left of the random action being kept
    for step in range(total_steps):
        eps = max(floor, 1.0 - slope * step / cfg.ddqn_eps_steps)
        # Chance of starting a random action so that a share ``eps`` of decisions is random.
        start = eps if cfg.hold == 1 else eps / (cfg.hold * (1.0 - eps) + eps)
        if kept > 0:
            action = kept_action
            kept -= 1
        elif rng.random() < start:
            action = int(rng.integers(0, len(actions)))
            kept, kept_action = cfg.hold - 1, action
        else:
            with torch.no_grad():
                action = int(q(torch.from_numpy(obs).float()).argmax())
        preset = actions[action]
        if preset is None:
            nobs, r, done, _ = env.step(0.0, 0.0, close_position=True)
        else:
            nobs, r, done, _ = env.step(preset[0], preset[1])
        replay.append(obs, action, r, nobs, float(done))
        if done:
            kept = 0
        obs = env.reset(int(rng.choice(data.train_episode_starts))) if done else nobs

        if len(replay) >= 1_000:
            slots = replay.slots(rng.integers(0, len(replay), 128))
            s = torch.from_numpy(replay.obs[slots]).float()
            a = torch.from_numpy(replay.action[slots])
            r_ = torch.from_numpy(replay.reward[slots]).float()
            s2 = torch.from_numpy(replay.next_obs[slots]).float()
            d = torch.from_numpy(replay.done[slots]).float()
            with torch.no_grad():
                # double-DQN target: the online net picks, the target net evaluates
                a2 = q(s2).argmax(dim=1)
                tq = r_ + cfg.gamma * (1 - d) * q_target(s2).gather(1, a2.unsqueeze(1)).squeeze(1)
            pred = q(s).gather(1, a.unsqueeze(1)).squeeze(1)
            loss = nn.functional.smooth_l1_loss(pred, tq)
            optim.zero_grad()
            loss.backward()
            if cfg.ddqn_clip > 0:
                torch.nn.utils.clip_grad_norm_(q.parameters(), cfg.ddqn_clip)
            optim.step()
        if step % cfg.ddqn_sync == 0:
            q_target.load_state_dict(q.state_dict())
        selector.after(step + 1, q, policy)
    return q, selector.finish(q)

"""Market-making environment on order-level history with interchangeable fill rules.

The action space and reward follow the reference design (Guo, Lin and Huang 2023, as
implemented in the group's earlier ``QuoteThroughEnv``): two actions in [0, 1] set the
reservation-price bias against inventory and the quoted width; reward is dampened
mark-to-market PnL plus spread capture minus a quadratic inventory penalty. This class
keeps the same ``reset`` / ``step`` / ``obs`` surface so the existing C-PPO and D-DQN
training loops can drive it unchanged.

What differs is execution, selected by ``fill_mode``:

- ``queue``: order-level price-time priority (:mod:`marketmaker.execution.queue`).
  Quotes persist while their price is unchanged and keep their queue position; a
  re-price cancels and re-joins at the back. Partial fills are accounted in shares.
- ``touch``: a quote fills in full when a later displayed execution prints at or
  through it on its own side. No queue. This is the earlier crypto fill rule.
- ``cross``: a quote fills in full when the next decision's opposite best price is
  strictly through it. No queue. This is the rule as the reference paper states it.

Running one policy under the three rules measures how much the optimistic rules
overstate fills. Prices are snapped to the tick grid and quotes are post-only: a bid
never reaches the displayed ask and an ask never reaches the displayed bid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from marketmaker.execution.queue import QueueFillModel, Quote
from marketmaker.execution.tape import ASK, BID
from marketmaker.model.dataset import PRICE_SCALE, L3ModelData

FILL_MODES = ("queue", "touch", "cross")


@dataclass(frozen=True)
class L3EnvConfig:
    fill_mode: str = "queue"
    episode_len: int = 30
    omega: int = 10  # inventory cap, in trade units
    trade_unit: int = 100  # shares per quote
    tick: int = 100  # 1e-4 USD; one cent
    max_bias: float = 0.05  # USD, reservation-price shift at action 1
    max_spread: float = 0.10  # USD, quoted width at action 1
    touch_floor: bool = True  # never quote inside the displayed spread
    eta: float = 0.5  # dampening of positive mark-to-market PnL
    zeta: float = 0.01  # inventory penalty per squared trade unit
    reward_scale: float = 1.0  # multiplies the USD terms before the penalty
    terminal_close: str = "touch"  # "touch": cross the spread; "mid": legacy
    latency_ns: int = 0
    crossing_adds: bool = True
    hidden_through: bool = False
    maker_rebate: float = 0.0  # USD per share received on passive fills
    taker_fee: float = 0.0  # USD per share paid when closing with market orders

    def __post_init__(self) -> None:
        if self.fill_mode not in FILL_MODES:
            raise ValueError(f"fill_mode must be one of {FILL_MODES}")
        if self.terminal_close not in ("touch", "mid"):
            raise ValueError("terminal_close must be 'touch' or 'mid'")
        if min(self.episode_len, self.omega, self.trade_unit, self.tick) < 1:
            raise ValueError("episode_len, omega, trade_unit and tick must be positive")
        if self.max_bias < 0 or self.max_spread < 0 or self.latency_ns < 0:
            raise ValueError("caps and latency must be nonnegative")


class L3MarketMakingEnv:
    """Episodic environment over :class:`L3ModelData` (features must be attached)."""

    def __init__(self, data: L3ModelData, config: L3EnvConfig | None = None) -> None:
        if data.features is None:
            raise ValueError("attach backbone features to the dataset first")
        self.d = data
        self.cfg = config or L3EnvConfig()
        self._fill_models: dict[int, QueueFillModel] = {}
        self._quotes: dict[int, Quote | None] = {BID: None, ASK: None}
        self.t = 0
        self.start = 0
        self.shares = 0
        self.cash = 0.0
        self.prev_value = 0.0
        # Signed shift of the quote centre in USD, set by a policy before it returns.
        # The reference actions can only lean against inventory; this is the one way a
        # view on direction can move the quotes. Zero unless a policy sets it.
        self.lean_usd = 0.0
        self.stats: dict[str, float] = {}
        self._reset_stats()

    # -- surface shared with the reference environment ---------------------------
    @property
    def inv(self) -> float:
        """Inventory in trade units (fractional after a partial fill)."""
        return self.shares / self.cfg.trade_unit

    def obs(self) -> np.ndarray:
        aux = np.array(
            [self.inv / self.cfg.omega, (self.t - self.start) / self.cfg.episode_len],
            dtype=np.float64,
        )
        assert self.d.features is not None
        return np.concatenate([self.d.features[self.t], aux])

    def reset(self, start: int) -> np.ndarray:
        end = start + self.cfg.episode_len
        if end >= len(self.d) or self.d.row_tape[start] != self.d.row_tape[end]:
            raise ValueError("episode would run past the end of its session")
        self.start = start
        self.t = start
        self.shares = 0
        self.cash = 0.0
        self.prev_value = 0.0
        self.lean_usd = 0.0
        self._quotes = {BID: None, ASK: None}
        self._reset_stats()
        return self.obs()

    def step(
        self, a1: float, a2: float, close_position: bool = False
    ) -> tuple[np.ndarray, float, bool, dict[str, float]]:
        cfg, d, t = self.cfg, self.d, self.t
        nxt = t + 1
        mid = float(d.mid[t])
        mid_next = float(d.mid[nxt])
        spread_capture = 0.0
        volume = 0.0
        bought = sold = 0

        if close_position:
            self._cancel_all(t)
            traded, price = self._flatten(t)
            if traded:
                spread_capture += traded * (price - mid)
                volume += abs(traded) * price
        else:
            bid_i, ask_i = self.quote_prices(a1, a2)
            room_long = cfg.omega * cfg.trade_unit - self.shares
            room_short = cfg.omega * cfg.trade_unit + self.shares
            bid_qty = min(cfg.trade_unit, room_long)
            ask_qty = min(cfg.trade_unit, room_short)
            if cfg.fill_mode == "queue":
                bought = self._work(t, BID, bid_i if bid_qty > 0 else None, bid_qty)
                sold = self._work(t, ASK, ask_i if ask_qty > 0 else None, ask_qty)
            else:
                bid = bid_i * PRICE_SCALE
                ask = ask_i * PRICE_SCALE
                if cfg.fill_mode == "touch":
                    low, high = d.low_on_bids[t], d.high_on_asks[t]
                    bid_hit = bool(low == low and low <= bid)  # NaN-safe
                    ask_hit = bool(high == high and high >= ask)
                else:
                    # Strict, as the paper states it: the quote must be *through* the
                    # opposite best price, not merely equal to it.
                    bid_hit = bool(d.best_ask[nxt] < bid)
                    ask_hit = bool(d.best_bid[nxt] > ask)
                bought = bid_qty if bid_hit and bid_qty > 0 else 0
                sold = ask_qty if ask_hit and ask_qty > 0 else 0
            for qty, price_i, sign in ((bought, bid_i, 1), (sold, ask_i, -1)):
                if not qty:
                    continue
                price = price_i * PRICE_SCALE
                self.shares += sign * qty
                self.cash += -sign * qty * price + qty * cfg.maker_rebate
                spread_capture += sign * qty * (mid_next - price)
                volume += qty * price
            self.stats["quoted_steps"] += 1
            self.stats["bid_fill_shares"] += bought
            self.stats["ask_fill_shares"] += sold

        value = self.cash + self.shares * mid_next
        change = value - self.prev_value
        dampened = change - max(0.0, cfg.eta * change)
        penalty = cfg.zeta * self.inv**2
        reward = (dampened + spread_capture) * cfg.reward_scale - penalty
        self.prev_value = value

        self.t = nxt
        done = self.t - self.start >= cfg.episode_len
        info = {"volume": volume, "inv": self.inv, "bought": float(bought), "sold": float(sold)}
        if done:
            self._cancel_all(self.t)
            if cfg.terminal_close == "mid":
                self.cash += self.shares * float(d.mid[self.t])
                self.shares = 0
            else:
                # The closing market order pays the half spread (and any taker fee).
                # As in the authors' simulator, that trade is rewarded like any other,
                # so holding inventory into the close is not free for the learner.
                traded, price = self._flatten(self.t)
                if traded:
                    close_change = self.cash - self.prev_value
                    close_capture = traded * (price - float(d.mid[self.t]))
                    reward += (
                        close_change - max(0.0, cfg.eta * close_change) + close_capture
                    ) * cfg.reward_scale
                    self.prev_value = self.cash
                    info["volume"] += abs(traded) * price
        return self.obs(), float(reward), done, info

    # -- quoting ------------------------------------------------------------------
    def quote_prices(self, a1: float, a2: float) -> tuple[int, int]:
        """Tick-aligned post-only bid and ask (integer 1e-4 USD) for the two actions."""
        cfg, d, t = self.cfg, self.d, self.t
        mid = float(d.mid[t])
        delta = float(np.clip(a1, 0.0, 1.0)) * cfg.max_bias
        width = float(np.clip(a2, 0.0, 1.0)) * cfg.max_spread
        center = mid - float(np.sign(self.shares)) * delta + self.lean_usd
        tick = cfg.tick
        scale = PRICE_SCALE * tick
        # The small epsilon keeps a price that is exactly on the grid on that tick.
        bid_i = math.floor((center - width / 2) / scale + 1e-9) * tick
        ask_i = math.ceil((center + width / 2) / scale - 1e-9) * tick
        best_bid, best_ask = int(d.bid_i[t]), int(d.ask_i[t])
        bid_i = min(bid_i, best_ask - tick)
        ask_i = max(ask_i, best_bid + tick)
        if cfg.touch_floor:
            bid_i = min(bid_i, best_bid)
            ask_i = max(ask_i, best_ask)
        if ask_i <= bid_i:
            ask_i = bid_i + tick
        return bid_i, ask_i

    # -- internals ------------------------------------------------------------------
    def _reset_stats(self) -> None:
        self.stats = {
            "quoted_steps": 0.0,
            "bid_fill_shares": 0.0,
            "ask_fill_shares": 0.0,
            "requotes": 0.0,
            "kept_quotes": 0.0,
            "queue_ahead_sum": 0.0,
            "queue_ahead_count": 0.0,
            "fill_through_shares": 0.0,
            "fill_behind_shares": 0.0,
            "fill_crossing_shares": 0.0,
            "fill_hidden_shares": 0.0,
        }

    def _count_sources(self, quote: Quote) -> None:
        for name, shares in quote.last_fill.items():
            self.stats[f"fill_{name}_shares"] += shares

    def _model(self, t: int) -> QueueFillModel:
        index = int(self.d.row_tape[t])
        model = self._fill_models.get(index)
        if model is None:
            cfg = self.cfg
            model = QueueFillModel(
                self.d.tapes[index],
                latency_ns=cfg.latency_ns,
                crossing_adds=cfg.crossing_adds,
                hidden_through=cfg.hidden_through,
            )
            self._fill_models[index] = model
        return model

    def _work(self, t: int, side: int, price: int | None, qty: int) -> int:
        """Keep, re-price or cancel one side's quote and collect this interval's fills."""
        model = self._model(t)
        row = int(self.d.row_local[t])
        current = self._quotes[side]
        if current is not None and current.remaining <= 0:
            current = None
        if current is not None and price is not None and current.price == price:
            # Same price: the resting quote keeps its place in the queue. It is topped
            # up only by leaving the unfilled remainder working.
            self.stats["kept_quotes"] += 1
            # Shrinking a resting order keeps its priority; never work more than the
            # inventory cap allows.
            current.remaining = min(current.remaining, qty)
            filled = model.advance(current, row)
            self._count_sources(current)
            self._quotes[side] = current
            return filled
        filled = 0
        replacement: Quote | None = None
        if price is not None:
            replacement = model.place(row, side, price, qty)
            self.stats["requotes"] += 1
            if replacement.queue_ahead is not None:
                self.stats["queue_ahead_sum"] += replacement.queue_ahead
                self.stats["queue_ahead_count"] += 1
        if current is not None and self.cfg.latency_ns:
            # The cancel reaches the venue only after the latency; until then the old
            # quote can still trade.
            stop = int(self.d.time_ns[t]) + self.cfg.latency_ns
            got = model.advance(current, row, until_ns=stop)
            self._count_sources(current)
            filled += got
            if replacement is not None:
                replacement.remaining = max(0, replacement.remaining - got)
        if replacement is not None and replacement.remaining > 0:
            filled += model.advance(replacement, row)
            self._count_sources(replacement)
        self._quotes[side] = replacement
        return filled

    def _cancel_all(self, t: int) -> None:
        # Cancels at an episode boundary or before a market-order close are treated as
        # immediate; latency applies to re-quotes inside the episode.
        self._quotes = {BID: None, ASK: None}

    def _flatten(self, t: int) -> tuple[int, float]:
        """Close the position with a market order at the displayed touch."""
        if not self.shares:
            return 0, 0.0
        shares = self.shares
        price = float(self.d.best_bid[t] if shares > 0 else self.d.best_ask[t])
        self.cash += shares * price - abs(shares) * self.cfg.taker_fee
        self.shares = 0
        return shares, price

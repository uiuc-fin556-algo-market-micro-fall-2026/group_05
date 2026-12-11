"""Synthetic price-time matching engine that emits normalized ITCH-style rows.

Invented data only, for tests and for smoke runs before real sessions are available.
It is not a model of any venue beyond strict price-time priority, and nothing it
produces is an empirical result.

A ``private`` order rests in the book and trades like any other order but is never
published. Replaying the same order flow with and without one private order gives the
ground truth for "what would my quote have received". That ground truth is exact when
an aggressive order never leaves a lasting remainder in the book (then our fill cannot
change what later rests) and its unfilled remainder is nevertheless published; the
generated flows are built that way with ``ioc=True``.
"""

from __future__ import annotations

import random

from marketmaker.execution.tape import ASK, BID

Action = tuple[object, ...]


class SyntheticMarket:
    def __init__(self, symbol: str = "TEST", locate: int = 7, first_sequence: int = 1) -> None:
        self.symbol = symbol
        self.locate = locate
        self.rows: list[dict[str, object]] = []
        self._seq = first_sequence
        self._next_id = 1000
        self._match = 1
        # side -> price -> queue of [order_id, remaining, private]
        self._book: dict[int, dict[int, list[list[int]]]] = {BID: {}, ASK: {}}
        self._where: dict[int, tuple[int, int]] = {}
        self.private_fills: dict[int, list[tuple[int, int]]] = {}
        self._emit({"message_type": "S", "system_event": "O"}, 0, locate=None)
        self._emit({"message_type": "R", "symbol": symbol}, None)

    def _emit(
        self, fields: dict[str, object], time_ns: int | None, locate: int | None = -1
    ) -> None:
        row: dict[str, object] = {
            "message_type": None,
            "sequence": self._seq,
            "exchange_time_ns": time_ns,
            "locate": self.locate if locate == -1 else locate,
            "order_id": None,
            "side": None,
            "quantity": None,
            "price_1e4": None,
            "match_id": None,
            "replacement_id": None,
            "symbol": None,
            "system_event": None,
            "broken_match_id": None,
            "event_valid": True,
            "book_valid_after_event": True,
        }
        row.update(fields)
        self.rows.append(row)
        self._seq += 1

    def best(self, side: int, *, public_only: bool = False) -> int | None:
        prices = [
            price
            for price, queue in self._book[side].items()
            if not public_only or any(not entry[2] for entry in queue)
        ]
        if not prices:
            return None
        return max(prices) if side == BID else min(prices)

    def alive(self, order_id: int) -> bool:
        return order_id in self._where

    def side_of(self, order_id: int) -> int:
        return self._where[order_id][0]

    def marketable(self, side: int, price: int) -> bool:
        best = self.best(-side)
        return best is not None and (price >= best if side == BID else price <= best)

    def _remove(self, order_id: int) -> None:
        side, price = self._where.pop(order_id)
        queue = self._book[side][price]
        queue[:] = [entry for entry in queue if entry[0] != order_id]
        if not queue:
            del self._book[side][price]

    def submit(
        self,
        time_ns: int,
        side: int,
        price: int,
        qty: int,
        *,
        ioc: bool = False,
        private: bool = False,
        replaces: int | None = None,
    ) -> int:
        """Match in price-time order, then rest the remainder.

        With ``ioc`` the remainder is published and deleted in the same instant.
        """
        if replaces is not None:
            self._remove(replaces)
        order_id = self._next_id
        self._next_id += 1
        remaining = qty
        while remaining:
            best = self.best(-side)
            if best is None or (best > price if side == BID else best < price):
                break
            entry = self._book[-side][best][0]
            traded = min(remaining, entry[1])
            remaining -= traded
            entry[1] -= traded
            if entry[2]:
                self.private_fills.setdefault(entry[0], []).append((time_ns, traded))
            else:
                self._emit(
                    {
                        "message_type": "E",
                        "order_id": entry[0],
                        "quantity": traded,
                        "match_id": self._match,
                    },
                    time_ns,
                )
                self._match += 1
            if entry[1] == 0:
                self._remove(entry[0])
        if replaces is not None:
            # The published replace always names the full new quantity, as history did.
            self._emit(
                {
                    "message_type": "U",
                    "order_id": order_id,
                    "replacement_id": replaces,
                    "quantity": qty,
                    "price_1e4": price,
                },
                time_ns,
            )
        if remaining and not (private or replaces is not None):
            self._emit(
                {
                    "message_type": "A",
                    "order_id": order_id,
                    "side": "B" if side == BID else "S",
                    "quantity": remaining,
                    "price_1e4": price,
                },
                time_ns,
            )
        if remaining and not ioc:
            self._book[side].setdefault(price, []).append([order_id, remaining, int(private)])
            self._where[order_id] = (side, price)
        elif remaining and not private:
            # The unfilled remainder is shown and withdrawn at once. A true
            # immediate-or-cancel remainder is invisible in order-level data, and no
            # fill model can recover liquidity that was never published.
            self._emit({"message_type": "D", "order_id": order_id}, time_ns)
        return order_id

    def cancel(self, time_ns: int, order_id: int, qty: int | None = None) -> None:
        """Full delete, or a partial reduction that keeps queue priority."""
        side, price = self._where[order_id]
        entry = next(e for e in self._book[side][price] if e[0] == order_id)
        if qty is None or qty >= entry[1]:
            self._remove(order_id)
            self._emit({"message_type": "D", "order_id": order_id}, time_ns)
        else:
            entry[1] -= qty
            self._emit({"message_type": "X", "order_id": order_id, "quantity": qty}, time_ns)


def random_flow(
    seed: int,
    steps: int,
    *,
    mid: int = 1_000_000,
    tick: int = 100,
    dt_ns: int = 250_000_000,
    start_ns: int = 0,
    max_offset: int = 4,
    seed_levels: int = 0,
    drift: float = 0.4,
) -> list[Action]:
    """Random order flow with absolute prices, so it replays identically.

    Actions refer to earlier orders by the index of the action that created them.
    ``seed_levels`` first rests one order on each of that many levels per side, and
    ``max_offset`` is how far from the moving mid new passive orders are placed; raise
    both to keep a deep book. ``drift`` is the probability that the mid moves one tick.
    """
    rng = random.Random(seed)
    actions: list[Action] = []
    creators: list[int] = []
    t = start_ns
    for level in range(1, seed_levels + 1):
        for side in (BID, ASK):
            price = mid - level * tick if side == BID else mid + level * tick
            creators.append(len(actions))
            actions.append(("limit", t, side, price, rng.choice((200, 300, 500))))
    near = [1, 1, 2, 2, 3, *range(4, max_offset + 1)]
    for _ in range(steps):
        t += rng.choice((0, dt_ns, dt_ns, 2 * dt_ns))
        if rng.random() < drift:
            mid += rng.choice((-tick, tick))
        roll = rng.random()
        side = rng.choice((BID, ASK))
        if roll < 0.50 or not creators:
            offset = rng.choice(near) * tick
            price = mid - offset if side == BID else mid + offset
            creators.append(len(actions))
            actions.append(("limit", t, side, price, rng.choice((100, 100, 200, 300, 500))))
        elif roll < 0.68:
            reach = rng.choice((1, 2, 3)) * tick
            price = mid + reach if side == BID else mid - reach
            actions.append(("ioc", t, side, price, rng.choice((100, 200, 400, 700))))
        elif roll < 0.82:
            actions.append(("cancel", t, rng.choice(creators), None))
        elif roll < 0.90:
            actions.append(("cancel", t, rng.choice(creators), 100))
        else:
            target = rng.choice(creators)
            offset = rng.choice((1, 2, 3)) * tick
            creators.append(len(actions))
            actions.append(("replace", t, target, mid, offset, rng.choice((100, 200))))
    return actions


def synthetic_session(
    seed: int, *, seconds: int = 600, start_ns: int = 34_200_000_000_000, symbol: str = "TEST"
) -> list[dict[str, object]]:
    """Normalized rows of one invented session with a book at least ten levels deep."""
    dt_ns = 50_000_000
    steps = int(seconds * 1_000_000_000 / (dt_ns * 1.0))
    actions = random_flow(
        seed,
        steps,
        dt_ns=dt_ns,
        start_ns=start_ns - 1_000_000_000,
        max_offset=16,
        seed_levels=20,
        drift=0.02,
    )
    market = SyntheticMarket(symbol=symbol)
    play(actions, market)
    return market.rows


def play(
    actions: list[Action],
    market: SyntheticMarket,
    *,
    only: set[int] | None = None,
    private_at: tuple[int, int, int, int] | None = None,
) -> tuple[set[int], int | None]:
    """Apply a flow. Returns the indexes of the actions that applied and the private id.

    Without ``only`` this is the historical run: passive orders and replaces that would
    cross are dropped, so published rests are never marketable. With ``only`` (the set
    returned by the historical run) exactly the same actions are replayed and
    ``private_at = (time_ns, side, price, qty)`` inserts one unpublished resting order
    before the first action stamped at or after ``time_ns``.
    """
    ids: dict[int, int] = {}
    applied: set[int] = set()
    private_id: int | None = None
    pending = private_at
    historical = only is None
    for index, action in enumerate(actions):
        kind, t = action[0], action[1]
        assert isinstance(t, int)
        if pending is not None and t >= pending[0]:
            private_id = market.submit(*pending, private=True)
            pending = None
        if only is not None and index not in only:
            continue
        if kind in ("limit", "ioc"):
            side, price, qty = action[2], action[3], action[4]
            assert isinstance(side, int) and isinstance(price, int) and isinstance(qty, int)
            if kind == "limit" and historical and market.marketable(side, price):
                continue
            ids[index] = market.submit(t, side, price, qty, ioc=kind == "ioc")
            applied.add(index)
            continue
        target = ids.get(action[2])  # type: ignore[arg-type]
        if target is None or not market.alive(target):
            continue
        if kind == "cancel":
            market.cancel(t, target, action[3])  # type: ignore[arg-type]
            applied.add(index)
            continue
        mid, offset, qty = action[3], action[4], action[5]
        assert isinstance(mid, int) and isinstance(offset, int) and isinstance(qty, int)
        side = market.side_of(target)
        price = mid - offset if side == BID else mid + offset
        if historical and market.marketable(side, price):
            continue
        ids[index] = market.submit(t, side, price, qty, replaces=target)
        applied.add(index)
    if pending is not None:
        private_id = market.submit(*pending, private=True)
    return applied, private_id

"""Displayed market-by-order state reconstructed from pcapmbo MBO records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from marketmaker.data.normalization import price_1e9_to_itch


@dataclass
class MboOrder:
    order_id: int
    side: str
    price_1e9: int
    remaining: int
    arrival_sequence: int
    arrival_ts_event_ns: int
    arrival_ts_recv_ns: int


class MboBook:
    """Per-symbol order state; Trade and Fill are informational, Cancel mutates."""

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        self.orders: dict[int, MboOrder] = {}
        self.bids: dict[int, list[int]] = {}
        self.asks: dict[int, list[int]] = {}
        self.reconstruction_valid = False
        self.invalid_reason: str | None = "awaiting_verified_session_start"

    def initialize(self) -> None:
        self.orders.clear()
        self.bids.clear()
        self.asks.clear()
        self.reconstruction_valid = True
        self.invalid_reason = None

    def invalidate(self, reason: str) -> None:
        self.reconstruction_valid = False
        self.invalid_reason = reason

    def apply(self, row: dict[str, Any]) -> None:
        if not self.reconstruction_valid:
            return
        action = row["action"]
        order_id = int(row["order_id"])
        size = int(row["size"])
        side = row["side"]
        price = row["price"]
        seq = int(row["sequence"])
        event_ns = int(row["ts_event_ns"])
        recv_ns = int(row["ts_recv_ns"])

        if action == "A":
            if order_id == 0 or size <= 0 or side not in ("B", "A") or price is None:
                self.invalidate("invalid_add")
                return
            if order_id in self.orders:
                self.invalidate("duplicate_active_order")
                return
            try:
                price_1e9_to_itch(int(price))
            except ValueError:
                self.invalidate("incompatible_price_scale")
                return
            order = MboOrder(order_id, side, int(price), size, seq, event_ns, recv_ns)
            self.orders[order_id] = order
            self._adjust(side, int(price), size, 1)
        elif action == "C":
            order = self.orders.get(order_id)
            if order is None:
                self.invalidate("unknown_order_reference")
                return
            if size <= 0 or size > order.remaining:
                self.invalidate("oversized_cancel")
                return
            if side != order.side or (price is not None and int(price) != order.price_1e9):
                self.invalidate("cancel_state_mismatch")
                return
            order.remaining -= size
            self._adjust(order.side, order.price_1e9, -size, 0)
            if order.remaining == 0:
                del self.orders[order_id]
                self._adjust(order.side, order.price_1e9, 0, -1)
        elif action in ("T", "F"):
            # For an execution's T/F/C triple, this is the sole quantity mutation.
            return
        else:
            self.invalidate("unsupported_mbo_action")

    def _adjust(self, side: str, price: int, size_delta: int, order_delta: int) -> None:
        levels = self.bids if side == "B" else self.asks
        level = levels.setdefault(price, [0, 0])
        level[0] += size_delta
        level[1] += order_delta
        if level[0] < 0 or level[1] < 0:
            raise AssertionError("aggregate level cannot be negative")
        if level == [0, 0]:
            levels.pop(price)

    def snapshot(
        self,
        *,
        depth: int,
        date: str,
        session_id: str,
        instrument_id: int,
        cutoff_ns: int,
        last_event_ns: int | None,
        last_recv_ns: int | None,
        sequence: int | None,
    ) -> dict[str, Any]:
        bids = sorted(self.bids.items(), reverse=True)[:depth]
        asks = sorted(self.asks.items())[:depth]
        all_bids = self.bids
        all_asks = self.asks
        bid = max(all_bids, default=None)
        ask = min(all_asks, default=None)
        if not all_bids and not all_asks:
            market_state = "empty"
        elif not all_bids:
            market_state = "ask_only"
        elif not all_asks:
            market_state = "bid_only"
        elif bid > ask:
            market_state = "crossed"
        elif bid == ask:
            market_state = "locked"
        else:
            market_state = "uncrossed"
        suitable = self.reconstruction_valid and market_state == "uncrossed"
        total_bid = sum(v[0] for v in all_bids.values())
        total_ask = sum(v[0] for v in all_asks.values())
        total = total_bid + total_ask
        return {
            "date": date,
            "session_id": session_id,
            "symbol": self.symbol,
            "instrument_id": instrument_id,
            "observation_ts_event_ns": cutoff_ns,
            "last_event_ts_event_ns": last_event_ns,
            "last_event_ts_recv_ns": last_recv_ns,
            "last_sequence": sequence,
            "bid_levels": [
                {
                    "price_1e9": p,
                    "price_1e4": price_1e9_to_itch(p),
                    "size": v[0],
                    "order_count": v[1],
                }
                for p, v in bids
            ],
            "ask_levels": [
                {
                    "price_1e9": p,
                    "price_1e4": price_1e9_to_itch(p),
                    "size": v[0],
                    "order_count": v[1],
                }
                for p, v in asks
            ],
            "best_bid_1e9": bid,
            "best_ask_1e9": ask,
            "spread_1e9": ask - bid if bid is not None and ask is not None else None,
            "midpoint_1e9_x2": bid + ask if bid is not None and ask is not None else None,
            "total_bid_depth": total_bid,
            "total_ask_depth": total_ask,
            "imbalance": (total_bid - total_ask) / total if total else None,
            "market_state": market_state,
            "reconstruction_valid": self.reconstruction_valid,
            "observation_suitable": suitable,
            "validity_reason": self.invalid_reason
            or (None if market_state == "uncrossed" else market_state),
            "staleness_ns": cutoff_ns - last_event_ns if last_event_ns is not None else None,
        }

    def assert_aggregates_match_orders(self) -> None:
        expected = {"B": {}, "A": {}}
        for order in self.orders.values():
            level = expected[order.side].setdefault(order.price_1e9, [0, 0])
            level[0] += order.remaining
            level[1] += 1
        if expected["B"] != self.bids or expected["A"] != self.asks:
            raise AssertionError("order records and aggregate levels disagree")

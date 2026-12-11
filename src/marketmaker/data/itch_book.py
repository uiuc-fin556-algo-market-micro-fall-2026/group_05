"""Validated Nasdaq ITCH 5.0 order book replay and causal outputs."""

from __future__ import annotations

from dataclasses import dataclass

from marketmaker.data.itch import ItchEvent, ItchSide


@dataclass
class Order:
    locate: int
    side: ItchSide
    price: int
    remaining: int


class ItchBook:
    """Incremental per-instrument MBO state with fail-closed validity."""

    def __init__(self, expected_first_sequence: int = 1) -> None:
        if type(expected_first_sequence) is not int or expected_first_sequence < 0:
            raise ValueError("expected_first_sequence must be a nonnegative integer")
        self.expected_first_sequence = expected_first_sequence
        self.orders: dict[tuple[int, int], Order] = {}
        self.bid_levels: dict[int, dict[int, int]] = {}
        self.ask_levels: dict[int, dict[int, int]] = {}
        self.valid = False
        self.last_sequence: int | None = None
        self._message_count = 0
        self._sequence_clean = True
        self.sequence_gaps = 0
        self.unknown_references = 0
        self.invalid_events = 0
        self.duplicate_or_reversed = 0
        self.invalid_reasons: set[str] = set()

    def apply(self, event: ItchEvent) -> None:
        first_message = self._message_count == 0
        self._message_count += 1
        if self.last_sequence is not None and event.sequence != self.last_sequence + 1:
            if event.sequence <= self.last_sequence:
                self.duplicate_or_reversed += 1
                self.invalid_reasons.add("duplicate_or_reversed_sequence")
            else:
                self.sequence_gaps += event.sequence - self.last_sequence - 1
                self.invalid_reasons.add("sequence_gap")
            self.valid = False
            self._sequence_clean = False
            self._clear_orders()
        self.last_sequence = event.sequence

        if event.message_type == "S" and event.system_event == "O":
            self._clear_orders()
            # Start-of-messages is an initialization marker, not a recovery
            # snapshot. A later marker cannot reconstruct orders missed before it.
            self.valid = (
                first_message
                and self._sequence_clean
                and event.sequence == self.expected_first_sequence
            )
            return

        if event.message_type in ("A", "F"):
            if (
                event.order_id is None
                or event.locate is None
                or event.side is None
                or event.price_1e4 is None
                or not event.quantity
            ):
                self._invalidate("invalid_add")
                return
            key = (event.locate, event.order_id)
            if key in self.orders:
                self._invalidate("duplicate_active_order")
                return
            self.orders[key] = Order(event.locate, event.side, event.price_1e4, event.quantity)
            self._adjust_level(event.locate, event.side, event.price_1e4, event.quantity)
            return

        if event.message_type in ("E", "C", "X", "D"):
            key = (event.locate, event.order_id) if event.locate is not None else None
            order = self.orders.get(key) if key is not None else None
            if order is None:
                self.unknown_references += 1
                self._invalidate("unknown_order_reference")
                return
            if event.message_type == "D":
                self._remove_order(key)
                return
            quantity = event.quantity
            if quantity is None or quantity <= 0 or quantity > order.remaining:
                self._invalidate("oversized_or_invalid_reduction")
                return
            order.remaining -= quantity
            self._adjust_level(order.locate, order.side, order.price, -quantity)
            if order.remaining == 0:
                del self.orders[key]
            return

        if event.message_type == "U":
            key = (event.locate, event.replacement_id) if event.locate is not None else None
            old = self.orders.get(key) if key is not None else None
            if (
                old is None
                or event.order_id is None
                or event.price_1e4 is None
                or event.quantity is None
                or event.quantity <= 0
            ):
                self.unknown_references += int(old is None)
                self._invalidate("invalid_replacement")
                return
            assert key is not None
            replacement_key = (event.locate, event.order_id)
            if replacement_key in self.orders and replacement_key != key:
                self._invalidate("replacement_reference_collision")
                return
            self._remove_order(key)
            self.orders[replacement_key] = Order(
                old.locate, old.side, event.price_1e4, event.quantity
            )
            self._adjust_level(old.locate, old.side, event.price_1e4, event.quantity)

    def _adjust_level(self, locate: int, side: ItchSide, price: int, delta: int) -> None:
        levels_by_locate = self.bid_levels if side is ItchSide.BUY else self.ask_levels
        levels = levels_by_locate.setdefault(locate, {})
        total = levels.get(price, 0) + delta
        if total < 0:
            raise AssertionError("aggregated price level would become negative")
        if total:
            levels[price] = total
        else:
            levels.pop(price, None)
            if not levels:
                levels_by_locate.pop(locate, None)

    def _remove_order(self, key: tuple[int, int]) -> Order:
        order = self.orders.pop(key)
        self._adjust_level(order.locate, order.side, order.price, -order.remaining)
        return order

    def _clear_orders(self) -> None:
        self.orders.clear()
        self.bid_levels.clear()
        self.ask_levels.clear()

    def _invalidate(self, reason: str = "invalid_lifecycle") -> None:
        self.valid = False
        self.invalid_events += 1
        self.invalid_reasons.add(reason)

    def invalidate(self, reason: str) -> None:
        """Permanently invalidate this session's state for an observed defect."""
        if not reason or not reason.strip():
            raise ValueError("reason must be a nonempty string")
        self._invalidate(reason)

    def get_order(self, locate: int | None, order_id: int | None) -> Order | None:
        """Return an order in this transport session and instrument scope."""
        if locate is None or order_id is None:
            return None
        return self.orders.get((locate, order_id))

    def snapshot(self, locate: int, *, depth: int = 10) -> dict[str, object]:
        if type(depth) is not int or depth < 1:
            raise ValueError("depth must be a positive integer")
        bids = self.bid_levels.get(locate, {})
        asks = self.ask_levels.get(locate, {})
        if not bids and not asks:
            market_state = "empty"
        elif not bids:
            market_state = "ask_only"
        elif not asks:
            market_state = "bid_only"
        elif max(bids) > min(asks):
            market_state = "crossed"
        elif max(bids) == min(asks):
            market_state = "locked"
        else:
            market_state = "uncrossed"
        reasons = sorted(self.invalid_reasons)
        if not self.valid and not reasons:
            reasons.append("uninitialized")
        if market_state != "uncrossed":
            reasons.append(market_state)
        return {
            "sequence": self.last_sequence,
            "locate": locate,
            "valid": self.valid and market_state == "uncrossed",
            "reconstruction_valid": self.valid,
            "observation_suitable": self.valid and market_state == "uncrossed",
            "market_state": market_state,
            "validity_reasons": reasons,
            "bids": [[price, bids[price]] for price in sorted(bids, reverse=True)[:depth]],
            "asks": [[price, asks[price]] for price in sorted(asks)[:depth]],
        }

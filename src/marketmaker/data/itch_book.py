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
    """MBO state keyed by ITCH order reference, with fail-closed validity."""

    def __init__(self, expected_first_sequence: int = 1) -> None:
        if type(expected_first_sequence) is not int or expected_first_sequence < 0:
            raise ValueError("expected_first_sequence must be a nonnegative integer")
        self.expected_first_sequence = expected_first_sequence
        self.orders: dict[int, Order] = {}
        self.valid = False
        self.last_sequence: int | None = None
        self.sequence_gaps = 0
        self.unknown_references = 0
        self.invalid_events = 0
        self.duplicate_or_reversed = 0

    def apply(self, event: ItchEvent) -> None:
        if self.last_sequence is not None and event.sequence != self.last_sequence + 1:
            if event.sequence <= self.last_sequence:
                self.duplicate_or_reversed += 1
            else:
                self.sequence_gaps += event.sequence - self.last_sequence - 1
            self.valid = False
            self.orders.clear()
        self.last_sequence = event.sequence

        if event.message_type == "S" and event.system_event == "O":
            self.orders.clear()
            self.valid = event.sequence == self.expected_first_sequence
            return

        if event.message_type in ("A", "F"):
            if (
                event.order_id is None
                or event.locate is None
                or event.side is None
                or event.price_1e4 is None
                or not event.quantity
            ):
                self._invalidate()
                return
            if event.order_id in self.orders:
                self._invalidate()
                return
            self.orders[event.order_id] = Order(
                event.locate, event.side, event.price_1e4, event.quantity
            )
            return

        if event.message_type in ("E", "C", "X", "D"):
            order = self.orders.get(event.order_id or -1)
            if order is None or order.locate != event.locate:
                self.unknown_references += 1
                self._invalidate()
                return
            if event.message_type == "D":
                del self.orders[event.order_id]
                return
            quantity = event.quantity
            if quantity is None or quantity <= 0 or quantity > order.remaining:
                self._invalidate()
                return
            order.remaining -= quantity
            if order.remaining == 0:
                del self.orders[event.order_id]
            return

        if event.message_type == "U":
            old = self.orders.get(event.replacement_id or -1)
            if (
                old is None
                or old.locate != event.locate
                or event.order_id is None
                or event.price_1e4 is None
                or event.quantity is None
                or event.quantity <= 0
            ):
                self.unknown_references += int(old is None)
                self._invalidate()
                return
            del self.orders[event.replacement_id]
            if event.order_id in self.orders:
                self._invalidate()
                return
            self.orders[event.order_id] = Order(
                old.locate, old.side, event.price_1e4, event.quantity
            )

    def _invalidate(self) -> None:
        self.valid = False
        self.invalid_events += 1

    def snapshot(self, locate: int, *, depth: int = 10) -> dict[str, object]:
        if type(depth) is not int or depth < 1:
            raise ValueError("depth must be a positive integer")
        bids: dict[int, int] = {}
        asks: dict[int, int] = {}
        for order in self.orders.values():
            if order.locate != locate:
                continue
            levels = bids if order.side is ItchSide.BUY else asks
            levels[order.price] = levels.get(order.price, 0) + order.remaining
        return {
            "sequence": self.last_sequence,
            "locate": locate,
            "valid": self.valid and bool(bids) and bool(asks) and max(bids) <= min(asks),
            "bids": [[price, bids[price]] for price in sorted(bids, reverse=True)[:depth]],
            "asks": [[price, asks[price]] for price in sorted(asks)[:depth]],
        }

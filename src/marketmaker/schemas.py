"""Small provisional value types, not a canonical exchange event schema.

Prices and sizes use Decimal to avoid binary rounding. Negative prices are valid;
venue rules belong in verified adapters. Missing clocks stay None.
"""

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum


class Side(StrEnum):
    BUY = "buy"
    SELL = "sell"


def finite_decimal(name: str, value: Decimal) -> None:
    if not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError(f"{name} must be a finite Decimal")


@dataclass(frozen=True)
class EventTimes:
    """Integer nanoseconds in source-documented clock domains; no inferred ordering."""

    exchange_ns: int | None = None
    capture_ns: int | None = None
    available_ns: int | None = None

    def __post_init__(self) -> None:
        for name in ("exchange_ns", "capture_ns", "available_ns"):
            value = getattr(self, name)
            if value is not None and type(value) is not int:
                raise ValueError(f"{name} must be integer nanoseconds or None")


@dataclass(frozen=True)
class Instrument:
    symbol: str
    venue: str
    tick_size: Decimal | None = None
    contract_multiplier: Decimal | None = None

    def __post_init__(self) -> None:
        for name in ("symbol", "venue"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be nonempty")
        for name in ("tick_size", "contract_multiplier"):
            value = getattr(self, name)
            if value is not None:
                finite_decimal(name, value)
                if value <= 0:
                    raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class TradeEvent:
    instrument: Instrument
    times: EventTimes
    price: Decimal
    quantity: Decimal
    aggressor_side: Side | None = None
    sequence: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.instrument, Instrument) or not isinstance(self.times, EventTimes):
            raise ValueError("instrument and times must use their domain types")
        finite_decimal("price", self.price)
        finite_decimal("quantity", self.quantity)
        if self.quantity <= 0:
            raise ValueError("trade quantity must be positive")
        if self.aggressor_side is not None and not isinstance(self.aggressor_side, Side):
            raise ValueError("aggressor_side must be Side or None")
        if self.sequence is not None and (type(self.sequence) is not int or self.sequence < 0):
            raise ValueError("sequence must be a nonnegative integer or None")


@dataclass(frozen=True)
class TopOfBook:
    """Validated two-sided input for arithmetic; not an order book reconstruction."""

    bid_price: Decimal
    ask_price: Decimal
    bid_quantity: Decimal
    ask_quantity: Decimal

    def __post_init__(self) -> None:
        for name in ("bid_price", "ask_price", "bid_quantity", "ask_quantity"):
            finite_decimal(name, getattr(self, name))
        if self.bid_price > self.ask_price:
            raise ValueError("crossed book: bid exceeds ask")
        if self.bid_quantity < 0 or self.ask_quantity < 0:
            raise ValueError("book quantities must be nonnegative")

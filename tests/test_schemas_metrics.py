from decimal import Decimal as D

import pytest

from marketmaker.metrics import imbalance, microprice, midprice, relative_spread, spread
from marketmaker.schemas import EventTimes, Instrument, Side, TopOfBook, TradeEvent


def test_exact_clocks_and_missing_semantics():
    timestamp = 1_745_539_200_123_456_789
    trade = TradeEvent(
        Instrument("SYNTHETIC", "TEST"), EventTimes(exchange_ns=timestamp), D("100.01"), D("2")
    )
    assert trade.times.exchange_ns == timestamp
    assert trade.times.capture_ns is None
    assert trade.times.available_ns is None
    assert trade.aggressor_side is None
    assert trade.sequence is None


@pytest.mark.parametrize("value", [1.5, True, "123"])
def test_clocks_reject_lossy_coercion(value):
    with pytest.raises(ValueError):
        EventTimes(exchange_ns=value)


def test_book_arithmetic_known_answers():
    book = TopOfBook(D("99"), D("101"), D("30"), D("10"))
    assert midprice(book) == D("100")
    assert spread(book) == D("2")
    assert relative_spread(book) == D("0.02")
    assert imbalance(book) == D("0.5")
    assert microprice(book) == D("100.5")


def test_locked_negative_prices_and_empty_sizes():
    assert spread(TopOfBook(D("-1"), D("-1"), D("1"), D("2"))) == 0
    empty = TopOfBook(D("99"), D("101"), D("0"), D("0"))
    for function in (imbalance, microprice):
        with pytest.raises(ValueError):
            function(empty)
    with pytest.raises(ValueError):
        relative_spread(TopOfBook(D("-1"), D("1"), D("1"), D("1")))


@pytest.mark.parametrize(
    "values",
    [
        (D("102"), D("101"), D("1"), D("1")),
        (D("99"), D("101"), D("-1"), D("1")),
        (D("NaN"), D("101"), D("1"), D("1")),
        (99.0, D("101"), D("1"), D("1")),
    ],
)
def test_invalid_book(values):
    with pytest.raises(ValueError):
        TopOfBook(*values)


def test_trade_and_instrument_validation():
    instrument = Instrument("SYNTHETIC", "TEST", D("0.01"))
    times = EventTimes(exchange_ns=1, capture_ns=0)  # Clock order is not guessed.
    assert TradeEvent(instrument, times, D("-1"), D("1"), Side.SELL, 0).sequence == 0
    for kwargs in (
        {"quantity": D("0")},
        {"price": D("Infinity")},
        {"aggressor_side": "sell"},
        {"sequence": True},
    ):
        values = dict(instrument=instrument, times=times, price=D("1"), quantity=D("1"))
        values.update(kwargs)
        with pytest.raises(ValueError):
            TradeEvent(**values)
    with pytest.raises(ValueError):
        Instrument("SYNTHETIC", "TEST", D("0"))

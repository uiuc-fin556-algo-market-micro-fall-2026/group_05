"""Exact arithmetic on synthetic or already-validated best quotes."""

from decimal import Decimal

from marketmaker.schemas import TopOfBook


def midprice(book: TopOfBook) -> Decimal:
    return (book.bid_price + book.ask_price) / 2


def spread(book: TopOfBook) -> Decimal:
    return book.ask_price - book.bid_price


def relative_spread(book: TopOfBook) -> Decimal:
    """Spread / absolute midpoint; undefined for a zero midpoint."""
    midpoint = midprice(book)
    if midpoint == 0:
        raise ValueError("relative spread is undefined at zero midpoint")
    return spread(book) / abs(midpoint)


def _total(book: TopOfBook) -> Decimal:
    total = book.bid_quantity + book.ask_quantity
    if total == 0:
        raise ValueError("both book quantities are zero")
    return total


def imbalance(book: TopOfBook) -> Decimal:
    return (book.bid_quantity - book.ask_quantity) / _total(book)


def microprice(book: TopOfBook) -> Decimal:
    return (book.ask_price * book.bid_quantity + book.bid_price * book.ask_quantity) / _total(book)

"""Exact integer conversion between local ITCH and DBN-style units."""

from __future__ import annotations

from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

_NS_PER_SECOND = 1_000_000_000
_NS_PER_DAY = 86_400 * _NS_PER_SECOND
_PRICE_SCALE_RATIO = 100_000
_EASTERN = ZoneInfo("America/New_York")
_EPOCH_DATE = date(1970, 1, 1)


def itch_price_to_1e9(price_1e4: int | None) -> int | None:
    """Convert integer ITCH 1e-4 dollar units to integer 1e-9 units."""
    if price_1e4 is None:
        return None
    if type(price_1e4) is not int:
        raise TypeError("price_1e4 must be an integer or None")
    return price_1e4 * _PRICE_SCALE_RATIO


def price_1e9_to_itch(price_1e9: int | None) -> int | None:
    """Convert 1e-9 units only when exactly representable in ITCH units."""
    if price_1e9 is None:
        return None
    if type(price_1e9) is not int:
        raise TypeError("price_1e9 must be an integer or None")
    quotient, remainder = divmod(price_1e9, _PRICE_SCALE_RATIO)
    if remainder:
        raise ValueError("1e-9 price is not exactly representable in 1e-4 dollar units")
    return quotient


def _eastern_midnight_unix_ns(trading_date: date) -> int:
    if not isinstance(trading_date, date) or isinstance(trading_date, datetime):
        raise TypeError("trading_date must be a date")
    midnight = datetime.combine(trading_date, datetime.min.time(), tzinfo=_EASTERN)
    offset = midnight.utcoffset()
    assert offset is not None
    days_since_epoch = (trading_date - _EPOCH_DATE).days
    return days_since_epoch * _NS_PER_DAY - int(offset.total_seconds()) * _NS_PER_SECOND


def itch_time_to_unix_ns(trading_date: date, exchange_time_ns: int) -> int:
    """Map ITCH nanoseconds since Eastern midnight to UTC Unix nanoseconds.

    Integer arithmetic preserves all nine fractional digits. The date is explicit
    because the Eastern UTC offset depends on daylight-saving time.
    """
    if type(exchange_time_ns) is not int or not 0 <= exchange_time_ns < _NS_PER_DAY:
        raise ValueError("exchange_time_ns must be integer nanoseconds within one day")
    return _eastern_midnight_unix_ns(trading_date) + exchange_time_ns


def unix_ns_to_itch_time(trading_date: date, timestamp_ns: int) -> int:
    """Map UTC Unix nanoseconds to elapsed time from the given Eastern midnight."""
    if type(timestamp_ns) is not int:
        raise TypeError("timestamp_ns must be an integer")
    result = timestamp_ns - _eastern_midnight_unix_ns(trading_date)
    if not 0 <= result < _NS_PER_DAY:
        raise ValueError("timestamp does not fall within the specified Eastern date")
    return result


def unix_ns_to_eastern_date(timestamp_ns: int) -> date:
    """Return the America/New_York calendar date without converting ns via float."""
    if type(timestamp_ns) is not int:
        raise TypeError("timestamp_ns must be an integer")
    seconds, _ = divmod(timestamp_ns, _NS_PER_SECOND)
    instant = datetime.fromtimestamp(seconds, tz=timezone.utc).astimezone(_EASTERN)
    return instant.date()

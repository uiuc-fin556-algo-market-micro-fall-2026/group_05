from datetime import date

import pytest

from marketmaker.data.normalization import (
    itch_price_to_1e9,
    itch_time_to_unix_ns,
    price_1e9_to_itch,
    unix_ns_to_eastern_date,
    unix_ns_to_itch_time,
)


def test_price_scale_conversion_is_exact_integer_arithmetic() -> None:
    assert itch_price_to_1e9(123_456) == 12_345_600_000
    assert price_1e9_to_itch(12_345_600_000) == 123_456
    assert itch_price_to_1e9(None) is None
    assert price_1e9_to_itch(None) is None
    with pytest.raises(ValueError, match="not exactly representable"):
        price_1e9_to_itch(100_001)


@pytest.mark.parametrize("trading_date", [date(2026, 1, 15), date(2026, 7, 15)])
def test_eastern_utc_roundtrip_preserves_nanoseconds(trading_date: date) -> None:
    exchange_time_ns = 9 * 3_600_000_000_000 + 30 * 60_000_000_000 + 123
    unix_ns = itch_time_to_unix_ns(trading_date, exchange_time_ns)
    assert unix_ns_to_itch_time(trading_date, unix_ns) == exchange_time_ns
    assert unix_ns_to_eastern_date(unix_ns) == trading_date


def test_daylight_saving_changes_eastern_to_utc_offset_by_one_hour() -> None:
    exchange_time_ns = 9 * 3_600_000_000_000
    winter = itch_time_to_unix_ns(date(2026, 1, 15), exchange_time_ns)
    summer = itch_time_to_unix_ns(date(2026, 7, 15), exchange_time_ns)
    assert summer - winter == 181 * 86_400_000_000_000 - 3_600_000_000_000


def test_exchange_clock_requires_explicit_in_day_timestamp() -> None:
    with pytest.raises(ValueError):
        itch_time_to_unix_ns(date(2026, 1, 15), 86_400_000_000_000)

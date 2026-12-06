"""IST NSE market-session, weekend, and trading-holiday calendar."""

from datetime import date, datetime, time, timedelta, timezone
from enum import Enum
from typing import FrozenSet, Iterable, Optional


IST = timezone(timedelta(hours=5, minutes=30))
NSE_OPEN_TIME = time(9, 15)
NSE_CLOSE_TIME = time(15, 30)

# Configurable NSE holiday dates (YYYY-MM-DD); callers may override/extend.
DEFAULT_NSE_HOLIDAYS: FrozenSet[date] = frozenset(
    {
        date(2026, 1, 26),   # Republic Day
        date(2026, 3, 3),    # Holi
        date(2026, 3, 26),   # Shri Ram Navami
        date(2026, 3, 31),   # Shri Mahavir Jayanti
        date(2026, 4, 3),    # Good Friday
        date(2026, 4, 14),   # Dr. Baba Saheb Ambedkar Jayanti
        date(2026, 5, 1),    # Maharashtra Day
        date(2026, 5, 28),   # Bakri Id
        date(2026, 6, 26),   # Muharram
        date(2026, 9, 14),   # Ganesh Chaturthi
        date(2026, 10, 2),   # Mahatma Gandhi Jayanti
        date(2026, 10, 20),  # Dussehra
        date(2026, 11, 10),  # Diwali Balipratipada
        date(2026, 11, 24),  # Prakash Gurpurb Sri Guru Nanak Dev
        date(2026, 12, 25),  # Christmas
    }
)


class MarketSessionState(str, Enum):
    OPEN = "open"
    PRE_MARKET = "pre_market"
    POST_MARKET = "post_market"
    WEEKEND = "weekend"
    HOLIDAY = "holiday"


def to_ist(dt):
    """Normalize a datetime to Indian Standard Time (UTC+05:30)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST)
    return dt.astimezone(IST)


class NSEMarketCalendar:
    """Evaluates NSE regular cash-market trading hours (09:15-15:30 IST)."""

    def __init__(self, holidays: Optional[Iterable[date]] = None,
                 open_time: time = NSE_OPEN_TIME,
                 close_time: time = NSE_CLOSE_TIME):
        self.holidays: FrozenSet[date] = (
            frozenset(holidays) if holidays is not None else DEFAULT_NSE_HOLIDAYS
        )
        self.open_time = open_time
        self.close_time = close_time

    def is_weekend(self, dt_or_date) -> bool:
        d = dt_or_date.date() if isinstance(dt_or_date, datetime) else dt_or_date
        return d.weekday() >= 5  # Saturday=5, Sunday=6

    def is_holiday(self, dt_or_date) -> bool:
        d = dt_or_date.date() if isinstance(dt_or_date, datetime) else dt_or_date
        return d in self.holidays

    def is_trading_day(self, dt_or_date) -> bool:
        return not self.is_weekend(dt_or_date) and not self.is_holiday(dt_or_date)

    def session_state(self, dt: datetime) -> MarketSessionState:
        ist_dt = to_ist(dt)
        if self.is_weekend(ist_dt):
            return MarketSessionState.WEEKEND
        if self.is_holiday(ist_dt):
            return MarketSessionState.HOLIDAY
        current_time = ist_dt.time()
        if current_time < self.open_time:
            return MarketSessionState.PRE_MARKET
        if current_time > self.close_time:
            return MarketSessionState.POST_MARKET
        return MarketSessionState.OPEN

    def is_market_open(self, dt: datetime) -> bool:
        return self.session_state(dt) is MarketSessionState.OPEN

    def next_market_open(self, dt: datetime) -> datetime:
        """Return the next NSE session open datetime in IST."""
        ist_dt = to_ist(dt)
        candidate_date = ist_dt.date()
        if self.is_trading_day(candidate_date) and ist_dt.time() < self.open_time:
            return datetime.combine(candidate_date, self.open_time, tzinfo=IST)

        for offset in range(1, 30):
            next_date = candidate_date + timedelta(days=offset)
            if self.is_trading_day(next_date):
                return datetime.combine(next_date, self.open_time, tzinfo=IST)
        raise RuntimeError("Could not find a valid NSE trading day within 30 days.")

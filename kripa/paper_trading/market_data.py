"""Market data abstraction, Yahoo Finance .NS adapter, and offline simulator."""

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Callable, Dict, Optional, Protocol, Sequence, Tuple

from kripa.paper_trading.contracts import (
    PaperTradingError,
    quantize_price,
    to_decimal,
    validate_positive_price,
    validate_symbol,
)


IST = timezone(timedelta(hours=5, minutes=30))

LIQUID_NIFTY50_SYMBOLS: Tuple[str, ...] = (
    "RELIANCE",
    "TCS",
    "HDFCBANK",
    "INFY",
    "ICICIBANK",
    "HINDUNILVR",
    "ITC",
    "SBIN",
    "BHARTIARTL",
    "LT",
    "KOTAKBANK",
    "AXISBANK",
    "BAJFINANCE",
    "MARUTI",
    "SUNPHARMA",
    "TITAN",
    "ASIANPAINT",
    "ULTRACEMCO",
    "NTPC",
    "WIPRO",
)


class MarketDataError(PaperTradingError):
    """Base error for market data retrieval and validation."""


class SymbolNotFoundError(MarketDataError):
    """Raised when a requested NSE symbol is not found by the provider."""


class RateLimitError(MarketDataError):
    """Raised when a market data provider throttles requests."""


class StaleMarketDataError(MarketDataError):
    """Raised when a quote is older than the allowed staleness threshold."""


@dataclass(frozen=True)
class PriceBar:
    """Single OHLCV historical price bar in IST."""

    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int


@dataclass(frozen=True)
class MarketQuote:
    """Point-in-time NSE equity quote with explicit source and staleness metadata."""

    symbol: str
    price: Decimal
    quote_timestamp: datetime
    fetched_at: datetime
    source: str
    is_delayed: bool = True
    previous_close: Optional[Decimal] = None
    open_price: Optional[Decimal] = None
    high: Optional[Decimal] = None
    low: Optional[Decimal] = None
    volume: Optional[int] = None

    def age_seconds(self, now=None):
        """Return age of the quote relative to `now` (in seconds)."""
        ref = _ensure_ist(now or datetime.now(IST))
        ts = _ensure_ist(self.quote_timestamp)
        return max(0.0, (ref - ts).total_seconds())

    def is_stale(self, max_age_seconds=300, now=None):
        """Return True if quote_timestamp is older than max_age_seconds."""
        return self.age_seconds(now=now) > float(max_age_seconds)


class MarketDataProvider(Protocol):
    """Protocol for pluggable NSE market data providers."""

    provider_name: str

    def get_quote(self, symbol: str) -> MarketQuote:
        ...

    def get_historical_bars(
        self, symbol: str, period: str = "1mo", interval: str = "1d"
    ) -> Tuple[PriceBar, ...]:
        ...


def nse_yahoo_ticker(symbol):
    """Convert an NSE symbol (e.g. RELIANCE) to Yahoo Finance ticker (RELIANCE.NS)."""
    sym = validate_symbol(symbol)
    if sym.endswith(".NS") or sym.endswith(".BO") or sym.startswith("^"):
        return sym
    return f"{sym}.NS"


def _ensure_ist(dt):
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST)
    return dt.astimezone(IST)


def _decimal_from_json(value, field_name):
    if value is None:
        return None
    try:
        dec = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise MarketDataError(f"Invalid numeric value for {field_name}.") from None
    if not dec.is_finite() or dec <= Decimal("0"):
        return None
    return quantize_price(dec)


def _default_http_get(url, timeout=10.0, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        body = resp.read().decode("utf-8")
        return status, body


class YahooFinanceNSEProvider:
    """Read-only Yahoo Finance chart API adapter for `.NS` tickers.

    Note: Yahoo Finance is an unofficial, delayed/non-guaranteed feed. It is
    marked `is_delayed=True` and paired with staleness checks in MarketDataEngine.
    """

    provider_name = "yahoo_finance_ns"
    _BASE_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"

    def __init__(self, http_get=None, timeout=10.0, clock=None):
        self._http_get = http_get or _default_http_get
        self._timeout = float(timeout)
        self._clock = clock or (lambda: datetime.now(IST))

    def get_quote(self, symbol):
        sym = validate_symbol(symbol)
        payload = self._fetch_chart(sym, range_str="1d", interval="1m")
        result = self._extract_result(payload, sym)
        meta = result.get("meta") or {}

        raw_price = meta.get("regularMarketPrice")
        if raw_price is None:
            raise MarketDataError(f"Missing regularMarketPrice for {sym}.")
        price = _decimal_from_json(raw_price, "regularMarketPrice")
        if price is None:
            raise MarketDataError(f"Invalid regularMarketPrice for {sym}.")

        market_time = meta.get("regularMarketTime")
        if not isinstance(market_time, (int, float)):
            raise MarketDataError(f"Missing regularMarketTime for {sym}.")
        quote_ts = datetime.fromtimestamp(float(market_time), tz=timezone.utc).astimezone(IST)
        fetched_at = _ensure_ist(self._clock())

        return MarketQuote(
            symbol=sym,
            price=price,
            quote_timestamp=quote_ts,
            fetched_at=fetched_at,
            source=self.provider_name,
            is_delayed=True,
            previous_close=_decimal_from_json(meta.get("chartPreviousClose"), "chartPreviousClose"),
            open_price=_decimal_from_json(meta.get("regularMarketOpen"), "regularMarketOpen"),
            high=_decimal_from_json(meta.get("regularMarketDayHigh"), "regularMarketDayHigh"),
            low=_decimal_from_json(meta.get("regularMarketDayLow"), "regularMarketDayLow"),
            volume=int(meta["regularMarketVolume"]) if isinstance(meta.get("regularMarketVolume"), (int, float)) else None,
        )

    def get_historical_bars(self, symbol, period="1mo", interval="1d"):
        sym = validate_symbol(symbol)
        payload = self._fetch_chart(sym, range_str=period, interval=interval)
        result = self._extract_result(payload, sym)

        timestamps = result.get("timestamp") or []
        indicators = result.get("indicators") or {}
        quote_list = indicators.get("quote") or []
        if not timestamps or not quote_list:
            return ()

        ohlcv = quote_list[0] or {}
        opens = ohlcv.get("open") or []
        highs = ohlcv.get("high") or []
        lows = ohlcv.get("low") or []
        closes = ohlcv.get("close") or []
        volumes = ohlcv.get("volume") or []

        bars = []
        for idx, ts in enumerate(timestamps):
            if idx >= len(closes):
                break
            c = _decimal_from_json(closes[idx], "close")
            o = _decimal_from_json(opens[idx] if idx < len(opens) else None, "open") or c
            h = _decimal_from_json(highs[idx] if idx < len(highs) else None, "high") or c
            l = _decimal_from_json(lows[idx] if idx < len(lows) else None, "low") or c
            if c is None:
                continue
            vol_raw = volumes[idx] if idx < len(volumes) else 0
            vol = int(vol_raw) if isinstance(vol_raw, (int, float)) and vol_raw >= 0 else 0
            bar_dt = datetime.fromtimestamp(float(ts), tz=timezone.utc).astimezone(IST)
            bars.append(PriceBar(timestamp=bar_dt, open=o, high=h, low=l, close=c, volume=vol))
        return tuple(bars)

    def _fetch_chart(self, symbol, range_str, interval):
        ticker = urllib.parse.quote(nse_yahoo_ticker(symbol))
        params = urllib.parse.urlencode({"range": range_str, "interval": interval})
        url = f"{self._BASE_URL.format(ticker=ticker)}?{params}"
        headers = {"User-Agent": "KripaPaperTrading/1.0"}
        try:
            status, body = self._http_get(url, timeout=self._timeout, headers=headers)
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                raise RateLimitError("Yahoo Finance rate limit exceeded (HTTP 429).") from None
            if exc.code == 404:
                raise SymbolNotFoundError(f"Symbol {symbol} not found on Yahoo Finance.") from None
            raise MarketDataError(f"Market data HTTP error {exc.code} for {symbol}.") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise MarketDataError(
                f"Market data network failure for {symbol}: {exc.__class__.__name__}"
            ) from None

        if status == 429:
            raise RateLimitError("Yahoo Finance rate limit exceeded (HTTP 429).")
        if status == 404:
            raise SymbolNotFoundError(f"Symbol {symbol} not found on Yahoo Finance.")
        if status >= 400:
            raise MarketDataError(f"Market data HTTP status {status} for {symbol}.")

        try:
            return json.loads(body)
        except ValueError:
            raise MarketDataError(f"Malformed JSON response for {symbol}.") from None

    @staticmethod
    def _extract_result(payload, symbol):
        chart = payload.get("chart") if isinstance(payload, dict) else None
        if not isinstance(chart, dict):
            raise MarketDataError(f"Malformed chart payload for {symbol}.")
        if chart.get("error"):
            err_desc = chart["error"].get("description") or "Unknown symbol error"
            raise SymbolNotFoundError(f"Market data error for {symbol}: {err_desc}")
        results = chart.get("result") or []
        if not results or not isinstance(results[0], dict):
            raise SymbolNotFoundError(f"No market data returned for {symbol}.")
        return results[0]


class SimulatedMarketDataProvider:
    """Deterministic offline market data simulator for testing and dry-runs."""

    provider_name = "offline_simulator"

    def __init__(self, quotes=None, bars=None, clock=None):
        self._clock = clock or (lambda: datetime.now(IST))
        self._quotes: Dict[str, MarketQuote] = {}
        self._bars: Dict[str, Tuple[PriceBar, ...]] = {}
        self._failures: Dict[str, Exception] = {}

        if quotes:
            for sym, price in quotes.items():
                self.set_price(sym, price)
        if bars:
            for sym, series in bars.items():
                self.set_bars(sym, series)

    def set_price(self, symbol, price, quote_timestamp=None, volume=100000, previous_close=None):
        sym = validate_symbol(symbol)
        prc = validate_positive_price(price, f"price[{sym}]")
        now = _ensure_ist(self._clock())
        q_ts = _ensure_ist(quote_timestamp or now)
        prev = validate_positive_price(previous_close, "previous_close") if previous_close is not None else prc
        self._failures.pop(sym, None)
        self._quotes[sym] = MarketQuote(
            symbol=sym,
            price=quantize_price(prc),
            quote_timestamp=q_ts,
            fetched_at=now,
            source=self.provider_name,
            is_delayed=False,
            previous_close=quantize_price(prev),
            open_price=quantize_price(prc),
            high=quantize_price(prc),
            low=quantize_price(prc),
            volume=int(volume),
        )

    def set_bars(self, symbol, bars):
        sym = validate_symbol(symbol)
        self._bars[sym] = tuple(bars)

    def set_failure(self, symbol, error):
        sym = validate_symbol(symbol)
        self._failures[sym] = error

    def get_quote(self, symbol):
        sym = validate_symbol(symbol)
        if sym in self._failures:
            raise self._failures[sym]
        if sym not in self._quotes:
            raise SymbolNotFoundError(f"Simulated symbol {sym} not found.")
        return self._quotes[sym]

    def get_historical_bars(self, symbol, period="1mo", interval="1d"):
        sym = validate_symbol(symbol)
        if sym in self._failures:
            raise self._failures[sym]
        if sym not in self._bars:
            if sym in self._quotes:
                q = self._quotes[sym]
                return (
                    PriceBar(
                        timestamp=q.quote_timestamp,
                        open=q.open_price or q.price,
                        high=q.high or q.price,
                        low=q.low or q.price,
                        close=q.price,
                        volume=q.volume or 0,
                    ),
                )
            raise SymbolNotFoundError(f"No historical bars for simulated symbol {sym}.")
        return self._bars[sym]


@dataclass(frozen=True)
class MarketDataHealth:
    """Snapshot of market data connection health for System Status."""

    provider_name: str
    connected: bool
    last_successful_update: Optional[datetime]
    consecutive_failures: int
    last_error: Optional[str]


class MarketDataEngine:
    """Coordinates market data providers, caching, staleness policy, and health tracking."""

    def __init__(self, primary_provider, fallback_provider=None,
                 max_age_seconds=300, cache_ttl_seconds=15, clock=None):
        self.primary = primary_provider
        self.fallback = fallback_provider
        self.max_age_seconds = int(max_age_seconds)
        self.cache_ttl_seconds = int(cache_ttl_seconds)
        self._clock = clock or (lambda: datetime.now(IST))
        self._cache: Dict[str, MarketQuote] = {}
        self.last_successful_update: Optional[datetime] = None
        self.consecutive_failures: int = 0
        self.last_error: Optional[str] = None

    def get_quote(self, symbol, allow_stale=False, use_cache=True):
        """Retrieve a quote, enforcing staleness policy unless allow_stale=True."""
        sym = validate_symbol(symbol)
        now = _ensure_ist(self._clock())

        if use_cache and self.cache_ttl_seconds > 0 and sym in self._cache:
            cached = self._cache[sym]
            cache_age = (now - _ensure_ist(cached.fetched_at)).total_seconds()
            if cache_age < self.cache_ttl_seconds:
                return self._check_staleness(cached, now, allow_stale)

        quote = self._fetch_with_fallback(sym)
        self._cache[sym] = quote
        self.last_successful_update = now
        self.consecutive_failures = 0
        self.last_error = None
        return self._check_staleness(quote, now, allow_stale)

    def get_historical_bars(self, symbol, period="1mo", interval="1d"):
        sym = validate_symbol(symbol)
        try:
            bars = self.primary.get_historical_bars(sym, period=period, interval=interval)
            self.last_successful_update = _ensure_ist(self._clock())
            self.consecutive_failures = 0
            self.last_error = None
            return bars
        except MarketDataError as primary_err:
            if self.fallback is not None:
                try:
                    bars = self.fallback.get_historical_bars(sym, period=period, interval=interval)
                    self.last_successful_update = _ensure_ist(self._clock())
                    self.consecutive_failures = 0
                    self.last_error = None
                    return bars
                except MarketDataError:
                    pass
            self.consecutive_failures += 1
            self.last_error = str(primary_err)
            raise

    def get_batch_quotes(self, symbols, allow_stale=False):
        """Fetch quotes for multiple symbols; returns (quotes_dict, errors_dict)."""
        quotes = {}
        errors = {}
        for sym in symbols:
            try:
                quotes[validate_symbol(sym)] = self.get_quote(sym, allow_stale=allow_stale)
            except MarketDataError as exc:
                errors[validate_symbol(sym)] = str(exc)
        return quotes, errors

    def health(self):
        return MarketDataHealth(
            provider_name=self.primary.provider_name,
            connected=self.consecutive_failures == 0 and self.last_successful_update is not None,
            last_successful_update=self.last_successful_update,
            consecutive_failures=self.consecutive_failures,
            last_error=self.last_error,
        )

    def _fetch_with_fallback(self, sym):
        try:
            return self.primary.get_quote(sym)
        except MarketDataError as primary_err:
            if self.fallback is not None:
                try:
                    return self.fallback.get_quote(sym)
                except MarketDataError:
                    pass
            self.consecutive_failures += 1
            self.last_error = str(primary_err)
            raise

    def _check_staleness(self, quote, now, allow_stale):
        if quote.is_stale(self.max_age_seconds, now=now) and not allow_stale:
            age = int(quote.age_seconds(now=now))
            raise StaleMarketDataError(
                f"Quote for {quote.symbol} is stale ({age}s old, max {self.max_age_seconds}s); "
                "refusing to use stale price for trading."
            )
        return quote

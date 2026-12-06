"""Offline unit tests for Stage A: NSE Market Data Integration."""

import json
import unittest
import urllib.error
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from kripa.paper_trading.market_data import (
    LIQUID_NIFTY50_SYMBOLS,
    MarketDataEngine,
    MarketDataError,
    RateLimitError,
    SimulatedMarketDataProvider,
    StaleMarketDataError,
    SymbolNotFoundError,
    YahooFinanceNSEProvider,
    nse_yahoo_ticker,
)


IST = timezone(timedelta(hours=5, minutes=30))


class _Clock:
    def __init__(self, dt):
        self.dt = dt

    def __call__(self):
        return self.dt


class MarketDataTests(unittest.TestCase):
    def test_nse_ticker_normalization_and_nifty50_universe(self):
        self.assertEqual(nse_yahoo_ticker("reliance"), "RELIANCE.NS")
        self.assertEqual(nse_yahoo_ticker("TCS.NS"), "TCS.NS")
        self.assertIn("RELIANCE", LIQUID_NIFTY50_SYMBOLS)
        self.assertIn("TCS", LIQUID_NIFTY50_SYMBOLS)

    def test_yahoo_provider_parses_quote_and_historical_bars_offline(self):
        now = datetime(2026, 12, 7, 10, 30, tzinfo=IST)
        market_epoch = int(datetime(2026, 12, 7, 10, 29, tzinfo=IST).timestamp())
        payload = {
            "chart": {
                "result": [
                    {
                        "meta": {
                            "regularMarketPrice": 1525.75,
                            "regularMarketTime": market_epoch,
                            "chartPreviousClose": 1510.00,
                            "regularMarketOpen": 1512.00,
                            "regularMarketDayHigh": 1530.00,
                            "regularMarketDayLow": 1508.50,
                            "regularMarketVolume": 1234567,
                        },
                        "timestamp": [market_epoch - 86400, market_epoch],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [1500.0, 1512.0],
                                    "high": [1515.0, 1530.0],
                                    "low": [1495.0, 1508.5],
                                    "close": [1510.0, 1525.75],
                                    "volume": [1000000, 1234567],
                                }
                            ]
                        },
                    }
                ],
                "error": None,
            }
        }

        def fake_http_get(url, timeout=10.0, headers=None):
            self.assertIn("RELIANCE.NS", url)
            return 200, json.dumps(payload)

        provider = YahooFinanceNSEProvider(http_get=fake_http_get, clock=_Clock(now))
        quote = provider.get_quote("RELIANCE")
        self.assertEqual(quote.symbol, "RELIANCE")
        self.assertEqual(quote.price, Decimal("1525.7500"))
        self.assertEqual(quote.previous_close, Decimal("1510.0000"))
        self.assertEqual(quote.volume, 1234567)
        self.assertTrue(quote.is_delayed)
        self.assertEqual(quote.quote_timestamp.tzinfo, IST)
        self.assertFalse(quote.is_stale(max_age_seconds=300, now=now))

        bars = provider.get_historical_bars("RELIANCE", period="5d", interval="1d")
        self.assertEqual(len(bars), 2)
        self.assertEqual(bars[-1].close, Decimal("1525.7500"))
        self.assertEqual(bars[-1].volume, 1234567)

    def test_yahoo_provider_handles_rate_limit_missing_symbol_and_network_errors(self):
        def raise_429(url, timeout=10.0, headers=None):
            return 429, "{}"

        def raise_404(url, timeout=10.0, headers=None):
            return 404, "{}"

        def raise_timeout(url, timeout=10.0, headers=None):
            raise TimeoutError("timed out")

        def bad_json(url, timeout=10.0, headers=None):
            return 200, "not-json"

        with self.assertRaises(RateLimitError):
            YahooFinanceNSEProvider(http_get=raise_429).get_quote("RELIANCE")

        with self.assertRaises(SymbolNotFoundError):
            YahooFinanceNSEProvider(http_get=raise_404).get_quote("INVALIDSYM")

        with self.assertRaises(MarketDataError):
            YahooFinanceNSEProvider(http_get=raise_timeout).get_quote("RELIANCE")

        with self.assertRaises(MarketDataError):
            YahooFinanceNSEProvider(http_get=bad_json).get_quote("RELIANCE")

    def test_stale_price_rejected_by_default_and_allowed_when_explicit(self):
        now = datetime(2026, 12, 7, 11, 0, tzinfo=IST)
        clock = _Clock(now)
        sim = SimulatedMarketDataProvider(clock=clock)
        stale_ts = now - timedelta(seconds=600)
        sim.set_price("TCS", Decimal("3500.00"), quote_timestamp=stale_ts)

        engine = MarketDataEngine(sim, max_age_seconds=300, clock=clock)
        with self.assertRaises(StaleMarketDataError):
            engine.get_quote("TCS", allow_stale=False)

        quote = engine.get_quote("TCS", allow_stale=True)
        self.assertEqual(quote.price, Decimal("3500.0000"))
        self.assertTrue(quote.is_stale(max_age_seconds=300, now=now))

    def test_engine_fallback_batch_and_health_tracking(self):
        now = datetime(2026, 12, 7, 11, 0, tzinfo=IST)
        clock = _Clock(now)
        primary = SimulatedMarketDataProvider(clock=clock)
        fallback = SimulatedMarketDataProvider(clock=clock)

        primary.set_price("RELIANCE", Decimal("1500.00"))
        primary.set_failure("TCS", RateLimitError("throttled"))
        fallback.set_price("TCS", Decimal("3500.00"))

        engine = MarketDataEngine(primary, fallback_provider=fallback, clock=clock)
        quotes, errors = engine.get_batch_quotes(["RELIANCE", "TCS", "MISSING"])

        self.assertIn("RELIANCE", quotes)
        self.assertIn("TCS", quotes)  # recovered via fallback
        self.assertIn("MISSING", errors)

        health = engine.health()
        self.assertFalse(health.connected)  # last call (MISSING) failed
        self.assertEqual(health.consecutive_failures, 1)
        self.assertIsNotNone(health.last_error)

        # Successful fetch resets failure counter
        q = engine.get_quote("RELIANCE", use_cache=False)
        self.assertEqual(q.price, Decimal("1500.0000"))
        self.assertTrue(engine.health().connected)
        self.assertEqual(engine.health().consecutive_failures, 0)

    def test_zero_cache_ttl_disables_quote_cache(self):
        now = datetime(2026, 12, 7, 11, 0, tzinfo=IST)
        clock = _Clock(now)
        sim = SimulatedMarketDataProvider(clock=clock)
        sim.set_price("RELIANCE", Decimal("1500.00"))

        engine = MarketDataEngine(sim, cache_ttl_seconds=0, clock=clock)
        self.assertEqual(engine.get_quote("RELIANCE").price, Decimal("1500.0000"))

        sim.set_price("RELIANCE", Decimal("1510.00"))
        self.assertEqual(engine.get_quote("RELIANCE").price, Decimal("1510.0000"))


if __name__ == "__main__":
    unittest.main()

"""Comprehensive offline unit tests for kripa.paper_trading."""

import json
import os
import stat
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from kripa.paper_trading import (
    DEFAULT_INITIAL_CAPITAL,
    CorruptedStateError,
    InsufficientFundsError,
    InsufficientHoldingsError,
    InvalidOrderError,
    OrderSide,
    PaperTradingEngine,
    PaperTradingStore,
    RiskConfig,
    RiskLimitError,
)


IST = timezone(timedelta(hours=5, minutes=30))


class _MutableClock:
    def __init__(self, current):
        self.current = current

    def __call__(self):
        return self.current

    def advance_days(self, days):
        self.current = self.current + timedelta(days=days)


class PaperTradingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = PaperTradingStore(directory=self.tmp.name)
        self.clock = _MutableClock(datetime(2026, 12, 6, 10, 0, tzinfo=IST))
        self.engine = PaperTradingEngine(store=self.store, clock=self.clock)

    def tearDown(self):
        self.tmp.cleanup()

    def test_initial_portfolio_defaults(self):
        portfolio = self.engine.get_portfolio()
        self.assertEqual(portfolio.initial_capital, Decimal("100000.00"))
        self.assertEqual(portfolio.cash, Decimal("100000.00"))
        self.assertEqual(portfolio.holdings, {})
        self.assertEqual(portfolio.realized_pnl, Decimal("0.00"))
        self.assertEqual(portfolio.trades, ())

        valuation = self.engine.get_valuation()
        self.assertEqual(valuation.total_value, DEFAULT_INITIAL_CAPITAL)
        self.assertEqual(valuation.unrealized_pnl, Decimal("0.00"))

    def test_default_store_directory_is_isolated(self):
        default_store = PaperTradingStore()
        self.assertTrue(
            default_store.directory.endswith(os.path.join(".kripa", "paper_trading"))
        )

    def test_decimal_strictness_and_invalid_orders_rejected(self):
        with self.assertRaises(InvalidOrderError):
            self.engine.buy("RELIANCE", 1, 2500.5)  # float rejected
        with self.assertRaises(InvalidOrderError):
            self.engine.buy("RELIANCE", True, Decimal("2500.00"))  # bool qty rejected
        with self.assertRaises(InvalidOrderError):
            self.engine.buy("RELIANCE", 0, Decimal("2500.00"))
        with self.assertRaises(InvalidOrderError):
            self.engine.buy("RELIANCE", -5, Decimal("2500.00"))
        with self.assertRaises(InvalidOrderError):
            self.engine.buy("RELIANCE", 1, Decimal("0.00"))
        with self.assertRaises(InvalidOrderError):
            self.engine.buy("RELIANCE", 1, Decimal("NaN"))
        with self.assertRaises(InvalidOrderError):
            self.engine.buy("RELIANCE", 1, Decimal("Infinity"))
        with self.assertRaises(InvalidOrderError):
            self.engine.buy("../BAD", 1, Decimal("100.00"))
        with self.assertRaises(InvalidOrderError):
            self.engine.buy("RELIANCE", 1, Decimal("1000.00"), stop_loss=Decimal("1000.00"))
        with self.assertRaises(InvalidOrderError):
            self.engine.buy("RELIANCE", 1, Decimal("1000.00"), stop_loss=Decimal("1050.00"))

    def test_buy_weighted_average_and_partial_sell_pnl(self):
        # Allow up to 50% allocation so we can test multi-buy averaging cleanly
        self.engine.update_risk_config(RiskConfig(max_position_allocation=Decimal("0.50")))

        t1 = self.engine.buy("tcs", 10, Decimal("1000.00"))
        self.assertEqual(t1.symbol, "TCS")
        self.assertEqual(t1.side, OrderSide.BUY)
        self.assertEqual(t1.total_value, Decimal("10000.00"))

        t2 = self.engine.buy("TCS", 10, Decimal("1100.00"))
        self.assertEqual(t2.total_value, Decimal("11000.00"))

        portfolio = self.engine.get_portfolio()
        self.assertEqual(portfolio.cash, Decimal("79000.00"))
        self.assertEqual(portfolio.holdings["TCS"].quantity, 20)
        self.assertEqual(portfolio.holdings["TCS"].average_price, Decimal("1050.0000"))

        # Partial sell: 5 shares at 1200 -> realized P&L = (1200 - 1050) * 5 = 750.00
        s1 = self.engine.sell("TCS", 5, Decimal("1200.00"))
        self.assertEqual(s1.side, OrderSide.SELL)
        self.assertEqual(s1.realized_pnl, Decimal("750.00"))

        portfolio = self.engine.get_portfolio()
        self.assertEqual(portfolio.cash, Decimal("85000.00"))
        self.assertEqual(portfolio.holdings["TCS"].quantity, 15)
        self.assertEqual(portfolio.holdings["TCS"].average_price, Decimal("1050.0000"))
        self.assertEqual(portfolio.realized_pnl, Decimal("750.00"))

        # Unrealized P&L at 1250: (1250 - 1050) * 15 = 3000.00
        val = self.engine.get_valuation({"TCS": Decimal("1250.00")})
        self.assertEqual(val.holdings_value, Decimal("18750.00"))
        self.assertEqual(val.total_value, Decimal("103750.00"))
        self.assertEqual(val.unrealized_pnl, Decimal("3000.00"))
        self.assertEqual(val.total_pnl, Decimal("3750.00"))

        # Full exit of remaining 15 shares at 1050 -> realized P&L unchanged
        self.engine.sell("TCS", 15, Decimal("1050.00"))
        portfolio = self.engine.get_portfolio()
        self.assertNotIn("TCS", portfolio.holdings)
        self.assertEqual(portfolio.cash, Decimal("100750.00"))
        self.assertEqual(portfolio.realized_pnl, Decimal("750.00"))

    def test_prevent_insufficient_cash_and_short_selling(self):
        self.engine.update_risk_config(RiskConfig(max_position_allocation=Decimal("1.0")))
        with self.assertRaises(InsufficientFundsError):
            self.engine.buy("INFY", 101, Decimal("1000.00"))

        with self.assertRaises(InsufficientHoldingsError):
            self.engine.sell("INFY", 1, Decimal("1000.00"))

        self.engine.buy("INFY", 5, Decimal("1000.00"))
        with self.assertRaises(InsufficientHoldingsError):
            self.engine.sell("INFY", 6, Decimal("1000.00"))

    def test_risk_max_position_allocation(self):
        # Default max_position_allocation = 0.25 (25,000 on 1,00,000)
        self.engine.buy("HDFCBANK", 10, Decimal("2000.00"))  # 20,000 <= 25,000
        with self.assertRaises(RiskLimitError):
            self.engine.buy("HDFCBANK", 3, Decimal("2000.00"))  # 26,000 > 25,000

    def test_risk_max_daily_loss_blocks_buy_but_allows_sell_and_resets_next_day(self):
        self.engine.update_risk_config(
            RiskConfig(
                max_position_allocation=Decimal("0.50"),
                max_daily_loss=Decimal("2000.00"),
            )
        )
        self.engine.buy("SBIN", 20, Decimal("500.00"))
        self.engine.buy("ITC", 10, Decimal("400.00"))

        # Realize a loss of 2000.00 on SBIN (sold 20 @ 400 vs avg 500)
        self.engine.sell("SBIN", 20, Decimal("400.00"))

        # New BUY must be rejected due to daily loss limit
        with self.assertRaises(RiskLimitError):
            self.engine.buy("RELIANCE", 1, Decimal("2000.00"))

        # Existing position SELL must still be allowed to reduce risk
        exit_trade = self.engine.sell("ITC", 10, Decimal("410.00"))
        self.assertEqual(exit_trade.realized_pnl, Decimal("100.00"))

        # Next trading day resets daily realized loss check
        self.clock.advance_days(1)
        next_day_buy = self.engine.buy("RELIANCE", 1, Decimal("2000.00"))
        self.assertEqual(next_day_buy.symbol, "RELIANCE")

    def test_stop_loss_set_and_automatic_trigger(self):
        self.engine.buy("WIPRO", 20, Decimal("500.00"), stop_loss=Decimal("470.00"))
        self.engine.buy("LT", 5, Decimal("3000.00"))

        # Update stop-loss on LT
        updated_lt = self.engine.set_stop_loss("LT", Decimal("2850.00"))
        self.assertEqual(updated_lt.stop_loss, Decimal("2850.00"))

        # Invalid stop-loss above reference price
        with self.assertRaises(InvalidOrderError):
            self.engine.set_stop_loss("LT", Decimal("3100.00"))

        # Price tick above stop-loss triggers nothing
        triggered_none = self.engine.evaluate_stop_losses(
            {"WIPRO": Decimal("480.00"), "LT": Decimal("2900.00")}
        )
        self.assertEqual(triggered_none, ())

        # WIPRO hits stop-loss at 470.00 -> auto-liquidated
        triggered = self.engine.evaluate_stop_losses(
            {"WIPRO": Decimal("470.00"), "LT": Decimal("2950.00")}
        )
        self.assertEqual(len(triggered), 1)
        self.assertEqual(triggered[0].symbol, "WIPRO")
        self.assertEqual(triggered[0].trigger, "stop_loss")
        self.assertEqual(triggered[0].realized_pnl, Decimal("-600.00"))

        portfolio = self.engine.get_portfolio()
        self.assertNotIn("WIPRO", portfolio.holdings)
        self.assertIn("LT", portfolio.holdings)
        self.assertEqual(portfolio.holdings["LT"].last_price, Decimal("2950.00"))

    def test_persistence_permissions_and_restart_recovery(self):
        self.engine.buy("RELIANCE", 5, Decimal("2500.00"), stop_loss=Decimal("2400.00"))
        self.engine.sell("RELIANCE", 2, Decimal("2600.00"))

        dir_mode = stat.S_IMODE(os.stat(self.store.directory).st_mode)
        file_mode = stat.S_IMODE(os.stat(self.store.portfolio_path).st_mode)
        audit_mode = stat.S_IMODE(os.stat(self.store.audit_path).st_mode)
        self.assertEqual(dir_mode, 0o700)
        self.assertEqual(file_mode, 0o600)
        self.assertEqual(audit_mode, 0o600)

        # Simulate restart with brand-new store & engine instances
        restarted_store = PaperTradingStore(directory=self.tmp.name)
        restarted_engine = PaperTradingEngine(store=restarted_store, clock=self.clock)

        portfolio = restarted_engine.get_portfolio()
        self.assertEqual(portfolio.cash, Decimal("92700.00"))
        self.assertEqual(portfolio.realized_pnl, Decimal("200.00"))
        self.assertEqual(portfolio.holdings["RELIANCE"].quantity, 3)
        self.assertEqual(portfolio.holdings["RELIANCE"].stop_loss, Decimal("2400.00"))
        self.assertEqual(len(restarted_engine.get_trade_history()), 2)

        with open(self.store.audit_path, "r", encoding="utf-8") as handle:
            lines = [json.loads(line) for line in handle if line.strip()]
        self.assertEqual(len(lines), 2)

    def test_corrupted_state_fails_closed_without_overwriting(self):
        self.engine.buy("TCS", 2, Decimal("3000.00"))

        # Corrupt portfolio.json with invalid JSON
        with open(self.store.portfolio_path, "w", encoding="utf-8") as handle:
            handle.write("{corrupted json")

        with self.assertRaises(CorruptedStateError):
            self.engine.get_portfolio()
        with self.assertRaises(CorruptedStateError):
            self.engine.buy("TCS", 1, Decimal("3000.00"))

        # Corrupt with negative cash
        bad_payload = {
            "schema_version": 1,
            "initial_capital": "100000.00",
            "cash": "-50.00",
            "realized_pnl": "0.00",
            "daily_realized_pnl": {},
            "risk_config": {"max_position_allocation": "0.25", "max_daily_loss": "5000.00"},
            "holdings": {},
            "trades": [],
        }
        with open(self.store.portfolio_path, "w", encoding="utf-8") as handle:
            json.dump(bad_payload, handle)

        with self.assertRaises(CorruptedStateError):
            self.engine.get_portfolio()

    def test_symlink_portfolio_fails_closed(self):
        real_target = os.path.join(self.tmp.name, "other.json")
        with open(real_target, "w", encoding="utf-8") as handle:
            handle.write("{}")
        os.symlink(real_target, self.store.portfolio_path)

        with self.assertRaises(CorruptedStateError):
            self.store.load()

    def test_concurrent_buys_preserve_all_updates(self):
        self.engine.update_risk_config(RiskConfig(max_position_allocation=Decimal("1.0")))

        def _worker(idx):
            eng = PaperTradingEngine(
                store=PaperTradingStore(directory=self.tmp.name, lock_timeout=5.0),
                clock=self.clock,
            )
            return eng.buy("INFY", 1, Decimal("1000.00"))

        with ThreadPoolExecutor(max_workers=8) as pool:
            trades = list(pool.map(_worker, range(12)))

        self.assertEqual(len(trades), 12)
        portfolio = self.engine.get_portfolio()
        self.assertEqual(portfolio.holdings["INFY"].quantity, 12)
        self.assertEqual(portfolio.cash, Decimal("88000.00"))
        self.assertEqual(len(portfolio.trades), 12)


if __name__ == "__main__":
    unittest.main()

"""Offline CLI tests for `python -m kripa paper ...` and app dispatcher."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import patch

from kripa.app import main
from kripa.paper_trading import PaperTradingEngine, PaperTradingStore
from kripa.paper_trading.cli import run_paper


IST = timezone(timedelta(hours=5, minutes=30))


class PaperTradingCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = PaperTradingStore(directory=self.tmp.name)
        self.clock = lambda: datetime(2026, 12, 6, 11, 0, tzinfo=IST)
        self.engine = PaperTradingEngine(store=self.store, clock=self.clock)

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, *args):
        out = io.StringIO()
        err = io.StringIO()
        code = run_paper(list(args), engine=self.engine, stdout=out, stderr=err)
        return code, out.getvalue(), err.getvalue()

    def test_init_and_non_destructive_reinit_and_reset_confirmation(self):
        code, out, err = self._run("init")
        self.assertEqual(code, 0)
        self.assertIn("Initialized virtual portfolio", out)
        self.assertIn("₹100,000.00", out)
        self.assertEqual(err, "")

        # Buy something so portfolio has state & trade history
        code, _, _ = self._run("buy", "RELIANCE", "5", "--price", "1500")
        self.assertEqual(code, 0)

        # Re-running init must NOT overwrite existing portfolio
        code, out, _ = self._run("init")
        self.assertEqual(code, 0)
        self.assertIn("already exists and was NOT overwritten", out)
        self.assertEqual(len(self.engine.get_trade_history()), 1)

        # Reset without --confirm must fail
        code, _, err = self._run("reset")
        self.assertEqual(code, 2)
        self.assertIn("--confirm", err)
        self.assertEqual(len(self.engine.get_trade_history()), 1)

        # Reset with --confirm clears state
        code, out, _ = self._run("reset", "--confirm")
        self.assertEqual(code, 0)
        self.assertIn("Portfolio reset", out)
        self.assertEqual(len(self.engine.get_trade_history()), 0)
        self.assertEqual(self.engine.get_portfolio().cash, Decimal("100000.00"))

    def test_buy_sell_status_history_quote_and_check(self):
        code, _, _ = self._run("init")
        self.assertEqual(code, 0)

        code, out, _ = self._run("buy", "RELIANCE", "5", "--price", "1500", "--stop-loss", "1400")
        self.assertEqual(code, 0)
        self.assertIn("[PAPER BUY] 5 RELIANCE @ ₹1,500.00", out)
        self.assertIn("₹92,500.00", out)

        code, out, _ = self._run("sell", "RELIANCE", "2", "--price", "1550")
        self.assertEqual(code, 0)
        self.assertIn("[PAPER SELL] 2 RELIANCE @ ₹1,550.00", out)
        self.assertIn("Realized P&L    : ₹100.00", out)

        code, out, _ = self._run("quote", "RELIANCE", "--price", "1500")
        self.assertEqual(code, 0)
        self.assertIn("[PAPER QUOTE] RELIANCE: ₹1,500.00", out)
        self.assertIn("qty=3", out)

        code, out, _ = self._run("status")
        self.assertEqual(code, 0)
        self.assertIn("Available Cash  : ₹95,600.00", out)
        self.assertIn("Realized P&L    : ₹100.00", out)
        self.assertIn("Unrealized P&L  : ₹0.00", out)
        self.assertIn("RELIANCE: qty=3", out)

        code, out, _ = self._run("history")
        self.assertEqual(code, 0)
        self.assertIn("Trade History (2 trade(s))", out)
        self.assertIn("BUY 5 RELIANCE", out)
        self.assertIn("SELL 2 RELIANCE", out)

        # Trigger stop-loss via check
        code, out, _ = self._run("check", "--price", "RELIANCE=1400")
        self.assertEqual(code, 0)
        self.assertIn("Stop-loss triggered for 1 position(s)", out)
        self.assertIn("[STOP-LOSS SELL] 3 RELIANCE @ ₹1,400.00", out)
        self.assertEqual(self.engine.get_portfolio().holdings, {})

    def test_missing_prices_and_invalid_arguments(self):
        # Missing --price on buy, sell, quote
        for cmd in (["buy", "RELIANCE", "5"], ["sell", "RELIANCE", "2"], ["quote", "RELIANCE"]):
            code, _, err = self._run(*cmd)
            self.assertEqual(code, 2)
            self.assertIn("--price", err)

        # Malformed --price on status/check
        for cmd in (["status", "--price", "RELIANCE"], ["check", "--price", "RELIANCE=abc"]):
            code, _, err = self._run(*cmd)
            self.assertEqual(code, 2)
            self.assertIn("Argument error", err)

        # Domain error: selling unowned stock
        code, _, err = self._run("sell", "RELIANCE", "1", "--price", "1500")
        self.assertEqual(code, 1)
        self.assertIn("Paper trading error", err)

        # Check with no open holdings
        code, out, _ = self._run("check")
        self.assertEqual(code, 0)
        self.assertIn("No open holdings", out)

    def test_app_main_dispatches_paper_and_preserves_existing_usage(self):
        with patch("kripa.paper_trading.cli.PaperTradingEngine", return_value=self.engine):
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main(["paper", "status"])
            self.assertEqual(code, 0)
            self.assertIn("[PAPER TRADING] Portfolio Status", buf.getvalue())

        # Unknown command shows usage including paper and existing commands
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["unknown-cmd"])
        self.assertEqual(code, 2)
        usage = buf.getvalue()
        self.assertIn("agents", usage)
        self.assertIn("models report", usage)
        self.assertIn("router status", usage)
        self.assertIn("arena", usage)
        self.assertIn("paper", usage)


if __name__ == "__main__":
    unittest.main()

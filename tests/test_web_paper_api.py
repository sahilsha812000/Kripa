"""Offline unit & security tests for Stage D2A: Read-Only Paper Trading API."""

import csv
import io
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from argon2 import PasswordHasher

from kripa.paper_trading import (
    AutoTrader,
    MarketDataEngine,
    NSEMarketCalendar,
    PaperTradingEngine,
    PaperTradingScheduler,
    PaperTradingStore,
    PriceBar,
    RiskConfig,
    SimulatedMarketDataProvider,
    StrategyConfig,
    StrategyEngine,
    TransactionCostConfig,
)
from kripa.web import CSRF_HEADER_NAME, WebAuthConfig, create_app


IST = timezone(timedelta(hours=5, minutes=30))


class WebPaperApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.now = datetime(2026, 12, 7, 10, 30, tzinfo=IST)
        self.clock = lambda: self.now
        self.store = PaperTradingStore(directory=self.tmp.name)
        self.engine = PaperTradingEngine(
            store=self.store,
            clock=self.clock,
            risk_config=RiskConfig(max_position_allocation=Decimal("0.50")),
            cost_config=TransactionCostConfig(slippage_bps=Decimal("0")),
        )
        self.sim = SimulatedMarketDataProvider(clock=self.clock)
        self.md = MarketDataEngine(self.sim, cache_ttl_seconds=0, clock=self.clock)
        self.strategy = StrategyEngine(config=StrategyConfig(symbols=("RELIANCE",)), clock=self.clock)
        self.trader = AutoTrader(self.md, self.strategy, self.engine, clock=self.clock)
        self.scheduler = PaperTradingScheduler(
            self.trader,
            calendar=NSEMarketCalendar(),
            clock=self.clock,
        )

        self.password = "Kripa-Paper-API-Test-2026!"
        pw_hash = PasswordHasher().hash(self.password)
        self.auth_config = WebAuthConfig(username="nitin", password_hash=pw_hash)

    def tearDown(self):
        self.tmp.cleanup()

    def _build_client(self):
        app = create_app(
            auth_config=self.auth_config,
            paper_engine=self.engine,
            paper_scheduler=self.scheduler,
            market_data_engine=self.md,
            paper_clock=self.clock,
        )
        return app.test_client()

    def _login(self, client):
        resp = client.post(
            "/api/auth/login",
            json={"username": "nitin", "password": self.password},
        )
        self.assertEqual(resp.status_code, 200)
        return resp.get_json()["csrf_token"]

    def test_all_paper_endpoints_require_authentication(self):
        client = self._build_client()
        endpoints = (
            "/api/paper/overview",
            "/api/paper/risk",
            "/api/paper/positions",
            "/api/paper/trades",
            "/api/paper/trades.csv",
            "/api/paper/performance",
            "/api/paper/status",
        )
        for path in endpoints:
            self.assertEqual(client.get(path).status_code, 401, f"{path} must deny unauthenticated GET")
            self.assertEqual(client.post(path).status_code, 401, f"{path} must deny unauthenticated POST")

    def test_paper_endpoints_are_strictly_read_only(self):
        client = self._build_client()
        csrf = self._login(client)

        for method in ("post", "put", "patch", "delete"):
            resp = getattr(client, method)(
                "/api/paper/overview",
                headers={CSRF_HEADER_NAME: csrf},
            )
            self.assertEqual(resp.status_code, 405)

    def test_overview_risk_positions_trades_csv_performance_and_status(self):
        # Populate isolated paper portfolio with 1 BUY and 1 partial SELL
        self.engine.buy("RELIANCE", 10, Decimal("1000.00"), stop_loss=Decimal("950.00"), reason="entry", strategy="test")
        self.engine.sell("RELIANCE", 4, Decimal("980.00"), reason="trim", strategy="test")
        self.sim.set_price("RELIANCE", Decimal("980.00"))
        self.md.get_quote("RELIANCE")

        client = self._build_client()
        self._login(client)

        # Overview
        ov = client.get("/api/paper/overview")
        self.assertEqual(ov.status_code, 200)
        ov_data = ov.get_json()
        self.assertTrue(ov_data["initialized"])
        self.assertTrue(ov_data["paper_trading_only"])
        self.assertEqual(ov_data["initial_capital"], "100000.00")
        self.assertEqual(ov_data["open_positions"], 1)
        self.assertEqual(ov_data["completed_trades"], 2)
        self.assertEqual(ov_data["total_equity"], ov_data["portfolio_value"])

        # Risk (realized loss + unrealized loss > Rs 100 -> CUTOFF)
        rk = client.get("/api/paper/risk")
        self.assertEqual(rk.status_code, 200)
        rk_data = rk.get_json()
        self.assertEqual(rk_data["warning_loss"], "50.00")
        self.assertEqual(rk_data["cutoff_loss"], "100.00")
        self.assertEqual(rk_data["status"], "cutoff")
        self.assertFalse(rk_data["allow_new_buys"])
        self.assertTrue(rk_data["allow_risk_reducing_sells"])

        # Positions
        pos = client.get("/api/paper/positions")
        self.assertEqual(pos.status_code, 200)
        pos_data = pos.get_json()
        self.assertEqual(pos_data["count"], 1)
        self.assertEqual(pos_data["positions"][0]["symbol"], "RELIANCE")
        self.assertEqual(pos_data["positions"][0]["quantity"], 6)
        self.assertEqual(pos_data["positions"][0]["stop_loss"], "950.00")

        # Trades + filtering + validation
        tr = client.get("/api/paper/trades?symbol=RELIANCE&limit=1")
        self.assertEqual(tr.status_code, 200)
        self.assertEqual(tr.get_json()["count"], 1)
        self.assertEqual(tr.get_json()["trades"][0]["side"], "SELL")
        self.assertEqual(client.get("/api/paper/trades?symbol=../BAD").status_code, 400)
        self.assertEqual(client.get("/api/paper/trades?limit=abc").status_code, 400)

        # CSV export
        csv_resp = client.get("/api/paper/trades.csv")
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("text/csv", csv_resp.content_type)
        rows = list(csv.reader(io.StringIO(csv_resp.get_data(as_text=True))))
        self.assertEqual(len(rows), 3)  # header + 2 trades

        # Performance
        perf = client.get("/api/paper/performance")
        self.assertEqual(perf.status_code, 200)
        perf_data = perf.get_json()
        self.assertEqual(perf_data["daily"]["trading_day"], "2026-12-07")
        self.assertEqual(perf_data["experiment"]["total_trades"], 2)

        # Status
        st = client.get("/api/paper/status")
        self.assertEqual(st.status_code, 200)
        st_data = st.get_json()
        self.assertEqual(st_data["session_state"], "open")
        self.assertTrue(st_data["is_market_open"])
        self.assertTrue(st_data["market_data"]["connected"])
        self.assertTrue(st_data["paper_trading_only"])
        self.assertFalse(st_data["real_money_trading"])

    def test_corrupted_portfolio_returns_safe_500_without_leaking_paths(self):
        with open(self.store.portfolio_path, "w", encoding="utf-8") as handle:
            handle.write("{broken json")

        client = self._build_client()
        self._login(client)
        resp = client.get("/api/paper/overview")
        self.assertEqual(resp.status_code, 500)
        body = resp.get_json()
        self.assertEqual(body, {"error": "portfolio_state_corrupted"})


if __name__ == "__main__":
    unittest.main()

"""Offline tests for Stage D2B: Paper Trading Dashboard UI & Static Assets."""

import os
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
    RiskConfig,
    SimulatedMarketDataProvider,
    StrategyConfig,
    StrategyEngine,
)
from kripa.web import SessionStore, WebAuthConfig, create_app


IST = timezone(timedelta(hours=5, minutes=30))


class _MutableMonotonic:
    def __init__(self, value=1000.0):
        self.value = value

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class WebDashboardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.now = datetime(2026, 12, 7, 10, 30, tzinfo=IST)
        self.clock = lambda: self.now
        self.mono_clock = _MutableMonotonic(1000.0)

        self.store = PaperTradingStore(directory=self.tmp.name)
        self.engine = PaperTradingEngine(
            store=self.store,
            clock=self.clock,
            risk_config=RiskConfig(max_position_allocation=Decimal("0.50")),
        )
        self.sim = SimulatedMarketDataProvider(clock=self.clock)
        self.md = MarketDataEngine(self.sim, cache_ttl_seconds=0, clock=self.clock)
        self.strategy = StrategyEngine(config=StrategyConfig(symbols=("RELIANCE",)), clock=self.clock)
        self.trader = AutoTrader(self.md, self.strategy, self.engine, clock=self.clock)
        self.scheduler = PaperTradingScheduler(
            self.trader, calendar=NSEMarketCalendar(), clock=self.clock
        )

        self.password = "Kripa-Dashboard-Test-2026!"
        self.auth_config = WebAuthConfig(
            username="nitin",
            password_hash=PasswordHasher().hash(self.password),
            session_ttl_seconds=300,
        )
        self.sessions = SessionStore(ttl_seconds=300, clock=self.mono_clock)

    def tearDown(self):
        self.tmp.cleanup()

    def _build_client(self):
        app = create_app(
            auth_config=self.auth_config,
            session_store=self.sessions,
            paper_engine=self.engine,
            paper_scheduler=self.scheduler,
            market_data_engine=self.md,
            paper_clock=self.clock,
        )
        return app.test_client()

    def test_dashboard_html_and_static_assets_served_safely(self):
        client = self._build_client()

        with client.get("/") as index_resp:
            self.assertEqual(index_resp.status_code, 200)
            html = index_resp.get_data(as_text=True)
            self.assertIn("Kripa Terminal", html)
            self.assertIn("/static/styles.css", html)
            self.assertIn("/static/app.js", html)
            self.assertIn("PAPER TRADING ONLY", html)
            self.assertIn("Content-Security-Policy", index_resp.headers)
            # No inline script or leaked portfolio data in public shell
            self.assertNotIn("100000.00", html)

        with client.get("/static/styles.css") as css_resp:
            self.assertEqual(css_resp.status_code, 200)
            self.assertIn("--bg:", css_resp.get_data(as_text=True))

        with client.get("/static/app.js") as js_resp:
            self.assertEqual(js_resp.status_code, 200)
            js = js_resp.get_data(as_text=True)
            # Safe DOM rendering: no innerHTML or eval, no mutating trade endpoints
            self.assertNotIn("innerHTML", js)
            self.assertNotIn("eval(", js)
            self.assertNotIn("/api/paper/buy", js)
            self.assertNotIn("/api/paper/sell", js)
            self.assertNotIn("/api/paper/tick", js)

    def test_unauthenticated_api_denied_even_with_public_ui_shell(self):
        client = self._build_client()
        with client.get("/") as root_resp:
            self.assertEqual(root_resp.status_code, 200)
        self.assertEqual(client.get("/api/paper/overview").status_code, 401)
        self.assertEqual(client.get("/api/paper/trades.csv").status_code, 401)

    def test_login_api_integration_csv_expired_session_and_read_only_guarantee(self):
        self.engine.buy("RELIANCE", 5, Decimal("1500.00"), stop_loss=Decimal("1400.00"))
        before_portfolio = self.engine.get_portfolio()
        before_sched = self.scheduler.load_state()

        client = self._build_client()
        login_resp = client.post(
            "/api/auth/login",
            json={"username": "nitin", "password": self.password},
        )
        self.assertEqual(login_resp.status_code, 200)

        # Simulate dashboard refresh fetching all endpoints
        for path in (
            "/api/paper/overview",
            "/api/paper/risk",
            "/api/paper/positions",
            "/api/paper/trades",
            "/api/paper/performance",
            "/api/paper/status",
        ):
            r = client.get(path)
            self.assertEqual(r.status_code, 200, f"{path} failed")

        csv_resp = client.get("/api/paper/trades.csv")
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("RELIANCE", csv_resp.get_data(as_text=True))

        # Verify zero mutation to portfolio or scheduler state
        after_portfolio = self.engine.get_portfolio()
        after_sched = self.scheduler.load_state()
        self.assertEqual(before_portfolio.cash, after_portfolio.cash)
        self.assertEqual(before_portfolio.trades, after_portfolio.trades)
        self.assertEqual(before_sched.cycle_count, after_sched.cycle_count)

        # Simulate session expiration -> returns 401 so UI returns to login
        self.mono_clock.advance(301)
        self.assertEqual(client.get("/api/auth/me").status_code, 401)
        self.assertEqual(client.get("/api/paper/overview").status_code, 401)

    def test_corrupted_state_safe_error_on_dashboard_api(self):
        with open(self.store.portfolio_path, "w", encoding="utf-8") as handle:
            handle.write("{corrupted")

        client = self._build_client()
        client.post("/api/auth/login", json={"username": "nitin", "password": self.password})
        resp = client.get("/api/paper/overview")
        self.assertEqual(resp.status_code, 500)
        self.assertEqual(resp.get_json(), {"error": "portfolio_state_corrupted"})


if __name__ == "__main__":
    unittest.main()

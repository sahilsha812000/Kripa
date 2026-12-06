"""Offline unit tests for Stage C: IST Calendar, Daily Risk, Scheduler, Reports, CSV."""

import csv
import io
import json
import os
import stat
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

from kripa.paper_trading import (
    AutoTrader,
    DailyRiskConfig,
    DailyRiskMonitor,
    DailyRiskStatus,
    MarketDataEngine,
    MarketSessionState,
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
    export_trades_csv,
    generate_daily_report,
    generate_experiment_report,
)


IST = timezone(timedelta(hours=5, minutes=30))


def _bars(closes, volumes, ref_dt):
    return tuple(
        PriceBar(
            timestamp=ref_dt - timedelta(days=len(closes) - idx),
            open=Decimal(str(c)),
            high=Decimal(str(c)),
            low=Decimal(str(c)),
            close=Decimal(str(c)),
            volume=v,
        )
        for idx, (c, v) in enumerate(zip(closes, volumes))
    )


class StageCTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.now = datetime(2026, 12, 7, 9, 20, tzinfo=IST)  # Monday
        self.clock = lambda: self.now
        self.store = PaperTradingStore(directory=self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_ist_market_session_weekends_and_holidays(self):
        cal = NSEMarketCalendar(holidays={date(2026, 12, 8)})

        # Monday 09:14 -> PRE_MARKET; 09:15 -> OPEN; 15:30 -> OPEN; 15:31 -> POST_MARKET
        self.assertEqual(cal.session_state(datetime(2026, 12, 7, 9, 14, tzinfo=IST)), MarketSessionState.PRE_MARKET)
        self.assertEqual(cal.session_state(datetime(2026, 12, 7, 9, 15, tzinfo=IST)), MarketSessionState.OPEN)
        self.assertEqual(cal.session_state(datetime(2026, 12, 7, 15, 30, tzinfo=IST)), MarketSessionState.OPEN)
        self.assertEqual(cal.session_state(datetime(2026, 12, 7, 15, 31, tzinfo=IST)), MarketSessionState.POST_MARKET)

        # Sunday -> WEEKEND
        self.assertEqual(cal.session_state(datetime(2026, 12, 6, 11, 0, tzinfo=IST)), MarketSessionState.WEEKEND)
        # Tuesday holiday -> HOLIDAY
        self.assertEqual(cal.session_state(datetime(2026, 12, 8, 11, 0, tzinfo=IST)), MarketSessionState.HOLIDAY)

        # Next market open from Sunday skips Sunday & goes to Monday 09:15 IST
        nxt = cal.next_market_open(datetime(2026, 12, 6, 11, 0, tzinfo=IST))
        self.assertEqual(nxt, datetime(2026, 12, 7, 9, 15, tzinfo=IST))

    def test_daily_loss_warning_50_cutoff_100_and_no_profit_ceiling(self):
        engine = PaperTradingEngine(
            store=self.store,
            clock=self.clock,
            risk_config=RiskConfig(max_position_allocation=Decimal("0.50")),
        )
        monitor = DailyRiskMonitor(DailyRiskConfig(), clock=self.clock)

        # Buy 10 @ 1000, sell 5 @ 994 -> realized loss = -30.00
        engine.buy("RELIANCE", 10, Decimal("1000.00"))
        engine.sell("RELIANCE", 5, Decimal("994.00"))

        # Unrealized on remaining 5 @ 995 = -25.00 -> combined = -55.00 (>= 50 warning)
        ev_warn = monitor.evaluate(engine.get_portfolio(), prices={"RELIANCE": Decimal("995.00")}, now=self.now)
        self.assertEqual(ev_warn.status, DailyRiskStatus.WARNING)
        self.assertTrue(ev_warn.allow_new_buys)
        self.assertIn("WARNING", ev_warn.warning_message)

        # Unrealized on remaining 5 @ 986 = -70.00 -> combined = -100.00 (CUTOFF)
        ev_cut = monitor.evaluate(engine.get_portfolio(), prices={"RELIANCE": Decimal("986.00")}, now=self.now)
        self.assertEqual(ev_cut.status, DailyRiskStatus.CUTOFF)
        self.assertFalse(ev_cut.allow_new_buys)
        self.assertTrue(ev_cut.allow_risk_reducing_sells)
        self.assertEqual(ev_cut.remaining_loss_allowance, Decimal("0.00"))

        # Large profit (+10,000) has no upper ceiling
        ev_profit = monitor.evaluate(engine.get_portfolio(), prices={"RELIANCE": Decimal("3000.00")}, now=self.now)
        self.assertEqual(ev_profit.status, DailyRiskStatus.NORMAL)
        self.assertTrue(ev_profit.allow_new_buys)

    def test_scheduler_duplicate_prevention_restart_recovery_and_daily_report(self):
        sim = SimulatedMarketDataProvider(clock=self.clock)
        md = MarketDataEngine(sim, max_age_seconds=300, cache_ttl_seconds=0, clock=self.clock)
        engine = PaperTradingEngine(
            store=self.store,
            clock=self.clock,
            cost_config=TransactionCostConfig(),
        )
        bull_closes = [1000 + i * 5 for i in range(15)]
        bull_vols = [100000] * 14 + [150000]
        sim.set_bars("RELIANCE", _bars(bull_closes, bull_vols, self.now))
        sim.set_price("RELIANCE", Decimal("1085.00"), volume=160000)

        strategy = StrategyEngine(config=StrategyConfig(symbols=("RELIANCE",)), clock=self.clock)
        trader = AutoTrader(md, strategy, engine, clock=self.clock)
        cal = NSEMarketCalendar()
        sched = PaperTradingScheduler(trader, calendar=cal, interval_minutes=5, clock=self.clock)

        # 1. Weekend skipped
        res_wknd = sched.tick(datetime(2026, 12, 6, 11, 0, tzinfo=IST))
        self.assertFalse(res_wknd.executed)
        self.assertEqual(res_wknd.session_state, MarketSessionState.WEEKEND)

        # 2. Monday 09:20 IST -> executes once
        res1 = sched.tick(self.now)
        self.assertTrue(res1.executed)
        self.assertEqual(len(res1.cycle_result.executed_trades), 1)

        # 3. Restart scheduler in same 5-min slot (09:22 IST) -> duplicate prevented
        restarted_sched = PaperTradingScheduler(trader, calendar=cal, interval_minutes=5, clock=self.clock)
        res_dup = restarted_sched.tick(datetime(2026, 12, 7, 9, 22, tzinfo=IST))
        self.assertFalse(res_dup.executed)
        self.assertIn("Duplicate cycle prevented", res_dup.skipped_reason)
        self.assertEqual(len(engine.get_trade_history()), 1)

        # 4. Post-market (15:35 IST) -> generates daily report once
        res_post = restarted_sched.tick(datetime(2026, 12, 7, 15, 35, tzinfo=IST))
        self.assertIsNotNone(res_post.daily_report)
        self.assertEqual(res_post.daily_report.trades_count, 1)
        report_file = os.path.join(self.tmp.name, "reports", "daily_2026-12-07.json")
        self.assertTrue(os.path.exists(report_file))
        self.assertEqual(stat.S_IMODE(os.stat(report_file).st_mode), 0o600)

        # Second post-market tick does not duplicate report
        res_post2 = restarted_sched.tick(datetime(2026, 12, 7, 15, 45, tzinfo=IST))
        self.assertIsNone(res_post2.daily_report)

    def test_cutoff_blocks_buy_in_autotrader_but_allows_sell(self):
        sim = SimulatedMarketDataProvider(clock=self.clock)
        md = MarketDataEngine(sim, max_age_seconds=300, cache_ttl_seconds=0, clock=self.clock)
        engine = PaperTradingEngine(
            store=self.store,
            clock=self.clock,
            risk_config=RiskConfig(max_position_allocation=Decimal("0.50")),
        )
        bull_closes = [1000 + i * 5 for i in range(15)]
        bull_vols = [100000] * 14 + [150000]
        sim.set_bars("TCS", _bars(bull_closes, bull_vols, self.now))
        sim.set_price("TCS", Decimal("1085.00"), volume=160000)

        # Realize a -120 loss today to trigger Rs 100 cutoff
        engine.buy("INFY", 10, Decimal("1000.00"))
        engine.sell("INFY", 10, Decimal("988.00"))

        strategy = StrategyEngine(config=StrategyConfig(symbols=("TCS",)), clock=self.clock)
        trader = AutoTrader(md, strategy, engine, clock=self.clock)
        sched = PaperTradingScheduler(trader, calendar=NSEMarketCalendar(), clock=self.clock)

        tick_res = sched.tick(self.now)
        self.assertTrue(tick_res.executed)
        self.assertEqual(tick_res.risk_evaluation.status, DailyRiskStatus.CUTOFF)
        self.assertEqual(len(tick_res.cycle_result.executed_trades), 0)
        self.assertEqual(len(tick_res.cycle_result.rejected_trades), 1)
        self.assertIn("daily loss cutoff", tick_res.cycle_result.rejected_trades[0].reason)

    def test_7_day_experiment_report_and_csv_export(self):
        engine = PaperTradingEngine(
            store=self.store,
            clock=self.clock,
            risk_config=RiskConfig(max_position_allocation=Decimal("0.50")),
            cost_config=TransactionCostConfig(slippage_bps=Decimal("0")),
        )
        engine.buy("RELIANCE", 10, Decimal("1000.00"), reason="entry", strategy="sma_v1")
        engine.sell("RELIANCE", 10, Decimal("1050.00"), reason="exit", strategy="sma_v1")

        portfolio = engine.get_portfolio()
        d1 = generate_daily_report(portfolio, "2026-12-07", starting_capital=Decimal("100000.00"))
        exp = generate_experiment_report(portfolio, daily_reports=[d1])

        self.assertEqual(exp.initial_capital, Decimal("100000.00"))
        self.assertEqual(exp.total_trades, 2)
        self.assertEqual(exp.winning_trades, 1)
        self.assertEqual(exp.win_rate_pct, Decimal("100.00"))
        self.assertEqual(exp.best_performing_stocks[0].symbol, "RELIANCE")

        csv_path = os.path.join(self.tmp.name, "trades.csv")
        csv_text = export_trades_csv(portfolio.trades, output_path=csv_path)
        self.assertEqual(stat.S_IMODE(os.stat(csv_path).st_mode), 0o600)
        rows = list(csv.reader(io.StringIO(csv_text)))
        self.assertEqual(len(rows), 3)  # header + 2 trades
        self.assertEqual(rows[0][0], "trade_id")
        self.assertEqual(rows[1][2], "RELIANCE")


if __name__ == "__main__":
    unittest.main()

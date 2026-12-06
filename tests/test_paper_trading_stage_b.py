"""Offline unit tests for Stage B: StrategyEngine, TransactionCosts, and AutoTrader."""

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from kripa.paper_trading import (
    AutoTrader,
    MarketDataEngine,
    OrderSide,
    PaperTradingEngine,
    PaperTradingStore,
    PriceBar,
    RiskConfig,
    SignalAction,
    SimulatedMarketDataProvider,
    StrategyConfig,
    StrategyEngine,
    TransactionCostConfig,
    apply_slippage,
    calculate_transaction_costs,
)


IST = timezone(timedelta(hours=5, minutes=30))


def _make_bars(closes, volumes, start_dt):
    bars = []
    for idx, (c, v) in enumerate(zip(closes, volumes)):
        price = Decimal(str(c))
        bars.append(
            PriceBar(
                timestamp=start_dt - timedelta(days=len(closes) - idx),
                open=price,
                high=price,
                low=price,
                close=price,
                volume=v,
            )
        )
    return tuple(bars)


class StageBTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.now = datetime(2026, 12, 7, 10, 30, tzinfo=IST)
        self.clock = lambda: self.now
        self.store = PaperTradingStore(directory=self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_transaction_costs_and_slippage_decimal_calculation(self):
        cfg = TransactionCostConfig()
        buy_prc = apply_slippage(Decimal("1000.00"), OrderSide.BUY, cfg.slippage_bps)
        sell_prc = apply_slippage(Decimal("1000.00"), OrderSide.SELL, cfg.slippage_bps)
        self.assertEqual(buy_prc, Decimal("1000.5000"))
        self.assertEqual(sell_prc, Decimal("999.5000"))

        costs_buy = calculate_transaction_costs(Decimal("10000.00"), OrderSide.BUY, cfg)
        self.assertGreater(costs_buy.total_charges, Decimal("0.00"))
        self.assertGreater(costs_buy.stamp_duty, Decimal("0.00"))
        self.assertEqual(costs_buy.net_amount, Decimal("10000.00") + costs_buy.total_charges)

        costs_sell = calculate_transaction_costs(Decimal("10000.00"), OrderSide.SELL, cfg)
        self.assertEqual(costs_sell.stamp_duty, Decimal("0.00"))
        self.assertEqual(costs_sell.net_amount, Decimal("10000.00") - costs_sell.total_charges)

    def test_engine_records_charges_and_net_pnl_when_cost_config_enabled(self):
        cfg = TransactionCostConfig(slippage_bps=Decimal("0"))
        engine = PaperTradingEngine(store=self.store, clock=self.clock, cost_config=cfg)
        buy_trade = engine.buy("RELIANCE", 10, Decimal("1000.00"), reason="test", strategy="test_strat")
        self.assertGreater(buy_trade.charges, Decimal("0.00"))
        self.assertEqual(buy_trade.net_amount, Decimal("10000.00") + buy_trade.charges)
        self.assertEqual(buy_trade.cash_after, Decimal("100000.00") - buy_trade.net_amount)

        sell_trade = engine.sell("RELIANCE", 10, Decimal("1000.00"), reason="exit", strategy="test_strat")
        # Same price round-trip loses total_charges (buy charges weren't in cost basis, sell charges reduce net_credit)
        self.assertEqual(sell_trade.realized_pnl, -sell_trade.charges)
        self.assertEqual(sell_trade.strategy, "test_strat")

    def test_strategy_generates_buy_hold_sell_and_rejects_stale_data(self):
        sim = SimulatedMarketDataProvider(clock=self.clock)
        md = MarketDataEngine(sim, max_age_seconds=300, clock=self.clock)
        engine = PaperTradingEngine(store=self.store, clock=self.clock)

        # Bullish series for RELIANCE: 15 bars rising steadily + strong volume
        bull_closes = [1000 + i * 5 for i in range(15)]  # 1000 .. 1070
        bull_vols = [100000] * 14 + [150000]
        sim.set_bars("RELIANCE", _make_bars(bull_closes, bull_vols, self.now))
        sim.set_price("RELIANCE", Decimal("1085.00"), volume=160000)

        # Stale quote for TCS
        sim.set_bars("TCS", _make_bars(bull_closes, bull_vols, self.now))
        sim.set_price(
            "TCS",
            Decimal("3500.00"),
            quote_timestamp=self.now - timedelta(seconds=600),
            volume=160000,
        )

        strat_cfg = StrategyConfig(symbols=("RELIANCE", "TCS"))
        strategy = StrategyEngine(config=strat_cfg, clock=self.clock)
        signals = strategy.scan_universe(engine.get_portfolio(), md)

        rel_sig = next(s for s in signals if s.symbol == "RELIANCE")
        tcs_sig = next(s for s in signals if s.symbol == "TCS")

        self.assertEqual(rel_sig.action, SignalAction.BUY)
        self.assertGreater(rel_sig.suggested_quantity, 0)
        self.assertIsNotNone(rel_sig.stop_loss)
        self.assertLess(rel_sig.stop_loss, rel_sig.entry_price)

        self.assertEqual(tcs_sig.action, SignalAction.HOLD)
        self.assertTrue(tcs_sig.rejected_stale)

        # Execute BUY -> re-evaluating RELIANCE must HOLD (no duplicate BUY)
        engine.buy("RELIANCE", rel_sig.suggested_quantity, rel_sig.entry_price, stop_loss=rel_sig.stop_loss)
        sig_held = strategy.evaluate_symbol("RELIANCE", engine.get_portfolio(), md)
        self.assertEqual(sig_held.action, SignalAction.HOLD)

        # Bearish reversal -> emits SELL (advance clock past 15s quote cache TTL)
        self.now = self.now + timedelta(seconds=20)
        bear_closes = [1100 - i * 8 for i in range(15)]
        sim.set_bars("RELIANCE", _make_bars(bear_closes, bull_vols, self.now))
        sim.set_price("RELIANCE", Decimal("950.00"), volume=160000)
        sig_sell = strategy.evaluate_symbol("RELIANCE", engine.get_portfolio(), md)
        self.assertEqual(sig_sell.action, SignalAction.SELL)
        self.assertEqual(sig_sell.suggested_quantity, rel_sig.suggested_quantity)

    def test_autotrader_respects_risk_limits_and_records_rejections(self):
        sim = SimulatedMarketDataProvider(clock=self.clock)
        md = MarketDataEngine(sim, max_age_seconds=300, clock=self.clock)
        # Tight 5% max_position_allocation while strategy targets 10% -> RiskManager must reject!
        engine = PaperTradingEngine(
            store=self.store,
            clock=self.clock,
            risk_config=RiskConfig(max_position_allocation=Decimal("0.05")),
            cost_config=TransactionCostConfig(),
        )
        bull_closes = [1000 + i * 5 for i in range(15)]
        bull_vols = [100000] * 15
        sim.set_bars("INFY", _make_bars(bull_closes, bull_vols, self.now))
        sim.set_price("INFY", Decimal("1085.00"), volume=160000)

        strategy = StrategyEngine(
            config=StrategyConfig(symbols=("INFY",), target_allocation_pct=Decimal("0.10")),
            clock=self.clock,
        )
        trader = AutoTrader(md, strategy, engine, clock=self.clock)
        result = trader.run_cycle()

        self.assertEqual(len(result.executed_trades), 0)
        self.assertEqual(len(result.rejected_trades), 1)
        self.assertEqual(result.rejected_trades[0].symbol, "INFY")
        self.assertIn("exceeds max allocation", result.rejected_trades[0].reason)

        # Now raise risk allocation to 25% -> AutoTrader executes BUY with strategy metadata
        engine.update_risk_config(RiskConfig(max_position_allocation=Decimal("0.25")))
        result_ok = trader.run_cycle()
        self.assertEqual(len(result_ok.executed_trades), 1)
        self.assertEqual(result_ok.executed_trades[0].trigger, "strategy")
        self.assertEqual(result_ok.executed_trades[0].strategy, "sma_momentum_volume_v1")
        self.assertGreater(result_ok.executed_trades[0].charges, Decimal("0.00"))


if __name__ == "__main__":
    unittest.main()

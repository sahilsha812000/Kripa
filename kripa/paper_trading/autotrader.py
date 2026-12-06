"""Automated trading cycle orchestrating MarketData, Strategy, Risk, and Execution."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Tuple

from kripa.paper_trading.contracts import PaperTradingError, TradeRecord
from kripa.paper_trading.market_data import MarketDataError
from kripa.paper_trading.strategy import SignalAction, StrategySignal


IST = timezone(timedelta(hours=5, minutes=30))


@dataclass(frozen=True)
class RejectedSignal:
    """Record of a strategy signal rejected by risk or execution checks."""

    symbol: str
    action: SignalAction
    reason: str
    strategy_name: str
    timestamp: str


@dataclass(frozen=True)
class AutoTradeCycleResult:
    """Complete audit summary of a single automated trading scan/execution cycle."""

    timestamp: str
    signals: Tuple[StrategySignal, ...]
    stop_loss_trades: Tuple[TradeRecord, ...]
    executed_trades: Tuple[TradeRecord, ...]
    rejected_trades: Tuple[RejectedSignal, ...]
    warnings: Tuple[str, ...]


class AutoTrader:
    """Connects MarketDataEngine -> StrategyEngine -> RiskManager -> PaperTradingEngine."""

    def __init__(self, market_data_engine, strategy_engine, trading_engine,
                 max_trades_per_cycle=3, clock=None):
        self.market_data = market_data_engine
        self.strategy = strategy_engine
        self.engine = trading_engine
        self.max_trades_per_cycle = int(max_trades_per_cycle)
        self.clock = clock or (lambda: datetime.now(IST))

    def _now_iso(self):
        dt = self.clock()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=IST)
        return dt.astimezone(IST).isoformat()

    def run_cycle(self, allow_new_buys=True):
        """Run one full market-scan, stop-loss check, and risk-gated execution cycle."""
        now_iso = self._now_iso()
        warnings = []
        stop_loss_trades = ()

        portfolio = self.engine.get_portfolio()
        if portfolio.holdings:
            held_symbols = sorted(portfolio.holdings.keys())
            quotes, quote_errors = self.market_data.get_batch_quotes(
                held_symbols, allow_stale=False
            )
            for sym, err in quote_errors.items():
                warnings.append(f"Held symbol {sym} quote skipped: {err}")
            if quotes:
                fresh_prices = {sym: q.price for sym, q in quotes.items()}
                stop_loss_trades = self.engine.evaluate_stop_losses(fresh_prices)
                portfolio = self.engine.get_portfolio()

        signals = self.strategy.scan_universe(portfolio, self.market_data)

        traded_this_cycle = {t.symbol for t in stop_loss_trades}
        executed = []
        rejected = []
        new_buys = 0

        # Process SELL signals first to free cash and reduce risk
        sell_signals = [s for s in signals if s.action is SignalAction.SELL]
        buy_signals = [s for s in signals if s.action is SignalAction.BUY]

        for sig in sell_signals:
            if sig.symbol in traded_this_cycle:
                continue
            try:
                trade = self.engine.sell(
                    sig.symbol,
                    sig.suggested_quantity,
                    sig.entry_price,
                    trigger="strategy",
                    reason=sig.reason,
                    strategy=sig.strategy_name,
                )
                executed.append(trade)
                traded_this_cycle.add(sig.symbol)
            except PaperTradingError as exc:
                rejected.append(
                    RejectedSignal(
                        symbol=sig.symbol,
                        action=sig.action,
                        reason=str(exc),
                        strategy_name=sig.strategy_name,
                        timestamp=now_iso,
                    )
                )

        for sig in buy_signals:
            if sig.symbol in traded_this_cycle:
                continue
            if not allow_new_buys:
                rejected.append(
                    RejectedSignal(
                        symbol=sig.symbol,
                        action=sig.action,
                        reason="New BUY orders blocked by daily loss cutoff.",
                        strategy_name=sig.strategy_name,
                        timestamp=now_iso,
                    )
                )
                continue
            if new_buys >= self.max_trades_per_cycle:
                rejected.append(
                    RejectedSignal(
                        symbol=sig.symbol,
                        action=sig.action,
                        reason=f"Max trades per cycle ({self.max_trades_per_cycle}) reached.",
                        strategy_name=sig.strategy_name,
                        timestamp=now_iso,
                    )
                )
                continue
            try:
                trade = self.engine.buy(
                    sig.symbol,
                    sig.suggested_quantity,
                    sig.entry_price,
                    stop_loss=sig.stop_loss,
                    trigger="strategy",
                    reason=sig.reason,
                    strategy=sig.strategy_name,
                )
                executed.append(trade)
                traded_this_cycle.add(sig.symbol)
                new_buys += 1
            except PaperTradingError as exc:
                rejected.append(
                    RejectedSignal(
                        symbol=sig.symbol,
                        action=sig.action,
                        reason=str(exc),
                        strategy_name=sig.strategy_name,
                        timestamp=now_iso,
                    )
                )

        return AutoTradeCycleResult(
            timestamp=now_iso,
            signals=signals,
            stop_loss_trades=stop_loss_trades,
            executed_trades=tuple(executed),
            rejected_trades=tuple(rejected),
            warnings=tuple(warnings),
        )

"""Explainable, rule-based NSE trading strategy engine (no LLM execution)."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from typing import Optional, Tuple

from kripa.paper_trading.contracts import (
    InvalidOrderError,
    quantize_price,
    to_decimal,
    validate_symbol,
)
from kripa.paper_trading.market_data import (
    LIQUID_NIFTY50_SYMBOLS,
    MarketDataError,
    StaleMarketDataError,
)


IST = timezone(timedelta(hours=5, minutes=30))


class SignalAction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass(frozen=True)
class StrategyConfig:
    """Configurable parameters for the SMA + Momentum + Volume strategy."""

    symbols: Tuple[str, ...] = LIQUID_NIFTY50_SYMBOLS
    short_window: int = 5
    long_window: int = 15
    momentum_lookback: int = 5
    min_momentum_pct: Decimal = Decimal("0.005")
    sell_momentum_pct: Decimal = Decimal("-0.01")
    min_volume_ratio: Decimal = Decimal("1.10")
    stop_loss_pct: Decimal = Decimal("0.02")
    target_allocation_pct: Decimal = Decimal("0.10")
    strategy_name: str = "sma_momentum_volume_v1"

    def __post_init__(self):
        syms = tuple(validate_symbol(s) for s in self.symbols)
        if not syms:
            raise InvalidOrderError("StrategyConfig.symbols must not be empty.")
        if self.short_window < 2 or self.long_window <= self.short_window:
            raise InvalidOrderError("short_window must be >= 2 and < long_window.")
        if self.momentum_lookback < 1:
            raise InvalidOrderError("momentum_lookback must be >= 1.")

        min_mom = to_decimal(self.min_momentum_pct, "min_momentum_pct")
        sell_mom = to_decimal(self.sell_momentum_pct, "sell_momentum_pct")
        min_vol = to_decimal(self.min_volume_ratio, "min_volume_ratio")
        sl_pct = to_decimal(self.stop_loss_pct, "stop_loss_pct")
        alloc_pct = to_decimal(self.target_allocation_pct, "target_allocation_pct")

        if sl_pct <= Decimal("0") or sl_pct >= Decimal("0.50"):
            raise InvalidOrderError("stop_loss_pct must be in (0, 0.50).")
        if alloc_pct <= Decimal("0") or alloc_pct > Decimal("1"):
            raise InvalidOrderError("target_allocation_pct must be in (0, 1].")
        if min_vol < Decimal("0"):
            raise InvalidOrderError("min_volume_ratio must be >= 0.")

        object.__setattr__(self, "symbols", syms)
        object.__setattr__(self, "min_momentum_pct", min_mom)
        object.__setattr__(self, "sell_momentum_pct", sell_mom)
        object.__setattr__(self, "min_volume_ratio", min_vol)
        object.__setattr__(self, "stop_loss_pct", sl_pct)
        object.__setattr__(self, "target_allocation_pct", alloc_pct)


@dataclass(frozen=True)
class StrategySignal:
    """Explainable trading signal produced by StrategyEngine."""

    symbol: str
    action: SignalAction
    entry_price: Optional[Decimal]
    suggested_quantity: int
    stop_loss: Optional[Decimal]
    reason: str
    strategy_name: str
    timestamp: str
    sma_short: Optional[Decimal] = None
    sma_long: Optional[Decimal] = None
    momentum_pct: Optional[Decimal] = None
    volume_ratio: Optional[Decimal] = None
    rejected_stale: bool = False


class StrategyEngine:
    """Evaluates NSE stocks using SMA crossover, momentum, and volume confirmation."""

    def __init__(self, config=None, clock=None):
        self.config = config or StrategyConfig()
        self.clock = clock or (lambda: datetime.now(IST))

    def _now_iso(self):
        dt = self.clock()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=IST)
        return dt.astimezone(IST).isoformat()

    def scan_universe(self, portfolio, market_data_engine):
        """Evaluate configured universe plus any currently held symbols."""
        ordered_symbols = list(self.config.symbols)
        for held_sym in sorted(portfolio.holdings.keys()):
            if held_sym not in ordered_symbols:
                ordered_symbols.append(held_sym)
        return tuple(
            self.evaluate_symbol(sym, portfolio, market_data_engine)
            for sym in ordered_symbols
        )

    def evaluate_symbol(self, symbol, portfolio, market_data_engine):
        """Produce a BUY, SELL, or HOLD signal with explicit reasoning."""
        sym = validate_symbol(symbol)
        now_iso = self._now_iso()

        try:
            quote = market_data_engine.get_quote(sym, allow_stale=False)
        except StaleMarketDataError as exc:
            return StrategySignal(
                symbol=sym,
                action=SignalAction.HOLD,
                entry_price=None,
                suggested_quantity=0,
                stop_loss=None,
                reason=f"Rejected: {exc}",
                strategy_name=self.config.strategy_name,
                timestamp=now_iso,
                rejected_stale=True,
            )
        except MarketDataError as exc:
            return StrategySignal(
                symbol=sym,
                action=SignalAction.HOLD,
                entry_price=None,
                suggested_quantity=0,
                stop_loss=None,
                reason=f"Market data unavailable: {exc}",
                strategy_name=self.config.strategy_name,
                timestamp=now_iso,
            )

        try:
            bars = market_data_engine.get_historical_bars(sym, period="1mo", interval="1d")
        except MarketDataError as exc:
            return StrategySignal(
                symbol=sym,
                action=SignalAction.HOLD,
                entry_price=quote.price,
                suggested_quantity=0,
                stop_loss=None,
                reason=f"Historical data unavailable: {exc}",
                strategy_name=self.config.strategy_name,
                timestamp=now_iso,
            )

        if len(bars) < self.config.long_window:
            return StrategySignal(
                symbol=sym,
                action=SignalAction.HOLD,
                entry_price=quote.price,
                suggested_quantity=0,
                stop_loss=None,
                reason=(
                    f"Insufficient historical bars ({len(bars)}/{self.config.long_window})."
                ),
                strategy_name=self.config.strategy_name,
                timestamp=now_iso,
            )

        closes = [b.close for b in bars]
        volumes = [b.volume for b in bars]
        sma_short = quantize_price(
            sum(closes[-self.config.short_window:]) / Decimal(self.config.short_window)
        )
        sma_long = quantize_price(
            sum(closes[-self.config.long_window:]) / Decimal(self.config.long_window)
        )

        lookback_idx = max(0, len(closes) - 1 - self.config.momentum_lookback)
        base_close = closes[lookback_idx]
        momentum_pct = (
            ((quote.price - base_close) / base_close).quantize(Decimal("0.0001"))
            if base_close > Decimal("0")
            else Decimal("0")
        )

        avg_vol_window = volumes[-self.config.long_window:]
        avg_vol = (
            Decimal(sum(avg_vol_window)) / Decimal(len(avg_vol_window))
            if avg_vol_window
            else Decimal("0")
        )
        current_vol = Decimal(quote.volume) if quote.volume is not None else Decimal(volumes[-1])
        volume_ratio = (
            (current_vol / avg_vol).quantize(Decimal("0.01"))
            if avg_vol > Decimal("0")
            else Decimal("0")
        )

        holding = portfolio.holdings.get(sym)
        if holding is not None:
            if sma_short < sma_long and momentum_pct <= self.config.sell_momentum_pct:
                return StrategySignal(
                    symbol=sym,
                    action=SignalAction.SELL,
                    entry_price=quote.price,
                    suggested_quantity=holding.quantity,
                    stop_loss=None,
                    reason=(
                        f"Bearish SMA crossover ({sma_short} < {sma_long}) and "
                        f"negative momentum ({momentum_pct * 100:.2f}%)."
                    ),
                    strategy_name=self.config.strategy_name,
                    timestamp=now_iso,
                    sma_short=sma_short,
                    sma_long=sma_long,
                    momentum_pct=momentum_pct,
                    volume_ratio=volume_ratio,
                )
            return StrategySignal(
                symbol=sym,
                action=SignalAction.HOLD,
                entry_price=quote.price,
                suggested_quantity=0,
                stop_loss=holding.stop_loss,
                reason=(
                    f"Holding {holding.quantity} shares; trend intact "
                    f"(SMA{self.config.short_window}={sma_short}, SMA{self.config.long_window}={sma_long})."
                ),
                strategy_name=self.config.strategy_name,
                timestamp=now_iso,
                sma_short=sma_short,
                sma_long=sma_long,
                momentum_pct=momentum_pct,
                volume_ratio=volume_ratio,
            )

        # Not currently held: evaluate BUY conditions
        if (
            sma_short > sma_long
            and quote.price > sma_short
            and momentum_pct >= self.config.min_momentum_pct
            and volume_ratio >= self.config.min_volume_ratio
        ):
            portfolio_val = portfolio.total_value({sym: quote.price})
            target_value = portfolio_val * self.config.target_allocation_pct
            suggested_qty = int(target_value // quote.price)
            if suggested_qty < 1:
                return StrategySignal(
                    symbol=sym,
                    action=SignalAction.HOLD,
                    entry_price=quote.price,
                    suggested_quantity=0,
                    stop_loss=None,
                    reason=(
                        f"Bullish signal but target allocation ({target_value:.2f}) "
                        f"< 1 share price ({quote.price})."
                    ),
                    strategy_name=self.config.strategy_name,
                    timestamp=now_iso,
                    sma_short=sma_short,
                    sma_long=sma_long,
                    momentum_pct=momentum_pct,
                    volume_ratio=volume_ratio,
                )

            stop_loss = quantize_price(quote.price * (Decimal("1") - self.config.stop_loss_pct))
            return StrategySignal(
                symbol=sym,
                action=SignalAction.BUY,
                entry_price=quote.price,
                suggested_quantity=suggested_qty,
                stop_loss=stop_loss,
                reason=(
                    f"Bullish SMA({sma_short} > {sma_long}), momentum {momentum_pct * 100:.2f}%, "
                    f"volume ratio {volume_ratio}x."
                ),
                strategy_name=self.config.strategy_name,
                timestamp=now_iso,
                sma_short=sma_short,
                sma_long=sma_long,
                momentum_pct=momentum_pct,
                volume_ratio=volume_ratio,
            )

        return StrategySignal(
            symbol=sym,
            action=SignalAction.HOLD,
            entry_price=quote.price,
            suggested_quantity=0,
            stop_loss=None,
            reason=(
                f"No entry setup (SMA{self.config.short_window}={sma_short}, "
                f"SMA{self.config.long_window}={sma_long}, mom={momentum_pct * 100:.2f}%, "
                f"vol={volume_ratio}x)."
            ),
            strategy_name=self.config.strategy_name,
            timestamp=now_iso,
            sma_short=sma_short,
            sma_long=sma_long,
            momentum_pct=momentum_pct,
            volume_ratio=volume_ratio,
        )

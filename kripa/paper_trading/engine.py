"""Core offline-first Paper Trading Engine."""

import uuid
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from kripa.paper_trading.contracts import (
    DEFAULT_INITIAL_CAPITAL,
    Holding,
    InsufficientFundsError,
    InsufficientHoldingsError,
    OrderSide,
    PaperPortfolio,
    PortfolioValuation,
    RiskConfig,
    TradeRecord,
    quantize_money,
    quantize_price,
    validate_positive_price,
    validate_quantity,
    validate_symbol,
)
from kripa.paper_trading.costs import (
    ZERO_COST_CONFIG,
    TransactionCostConfig,
    apply_slippage,
    calculate_transaction_costs,
)
from kripa.paper_trading.risk import RiskManager
from kripa.paper_trading.store import PaperTradingStore


IST = timezone(timedelta(hours=5, minutes=30))


class PaperTradingEngine:
    """Simulated NSE equity trading engine with Decimal accounting and risk limits.

    Operates completely offline with atomic, lock-protected persistence under
    `.kripa/paper_trading/`. Never connects to any real broker.
    """

    def __init__(self, store=None, initial_capital=DEFAULT_INITIAL_CAPITAL,
                 risk_config=None, clock=None, cost_config=None):
        self.store = store or PaperTradingStore()
        self.initial_capital = quantize_money(
            validate_positive_price(initial_capital, "initial_capital")
        )
        self.default_risk_config = risk_config or RiskConfig()
        self.clock = clock or (lambda: datetime.now(IST))
        self.risk_manager = RiskManager()
        self.cost_config = cost_config or ZERO_COST_CONFIG

    def _now(self):
        current = self.clock()
        if current.tzinfo is None:
            current = current.replace(tzinfo=IST)
        return current

    def _now_iso(self):
        return self._now().isoformat()

    def _today_key(self):
        return self._now().astimezone(IST).date().isoformat()

    def initialize(self, initial_capital=None, risk_config=None):
        """Initialize persistence if absent; returns existing portfolio if already present."""
        cap = (
            quantize_money(validate_positive_price(initial_capital, "initial_capital"))
            if initial_capital is not None
            else self.initial_capital
        )
        rc = risk_config or self.default_risk_config
        now_iso = self._now_iso()

        def _op(portfolio):
            if not self.store.exists():
                return portfolio, (), portfolio
            return None, (), portfolio

        return self.store.transaction(
            _op,
            default_initial_capital=cap,
            default_risk_config=rc,
            now_iso=now_iso,
        )

    def reset(self, initial_capital=None, risk_config=None):
        """Reset the virtual portfolio to a fresh starting state."""
        cap = (
            quantize_money(validate_positive_price(initial_capital, "initial_capital"))
            if initial_capital is not None
            else self.initial_capital
        )
        rc = risk_config or self.default_risk_config
        now_iso = self._now_iso()

        def _op(_portfolio):
            fresh = PaperPortfolio(
                initial_capital=cap,
                cash=cap,
                risk_config=rc,
                created_at=now_iso,
                updated_at=now_iso,
            )
            return fresh, (), fresh

        return self.store.transaction(
            _op,
            default_initial_capital=cap,
            default_risk_config=rc,
            now_iso=now_iso,
        )

    def buy(self, symbol, quantity, price, stop_loss=None, trigger="manual",
            reason="", strategy="manual"):
        """Execute a simulated BUY order after cash and risk validation."""
        sym = validate_symbol(symbol)
        qty = validate_quantity(quantity)
        raw_prc = validate_positive_price(price, "price")
        prc = apply_slippage(raw_prc, OrderSide.BUY, self.cost_config.slippage_bps)
        sl = validate_positive_price(stop_loss, "stop_loss") if stop_loss is not None else None
        now_iso = self._now_iso()
        today = self._today_key()

        def _op(portfolio):
            order_value = quantize_money(prc * Decimal(qty))
            cost_breakdown = calculate_transaction_costs(order_value, OrderSide.BUY, self.cost_config)
            net_debit = cost_breakdown.net_amount
            if net_debit > portfolio.cash:
                raise InsufficientFundsError(
                    f"Insufficient virtual cash: need {net_debit}, have {portfolio.cash}."
                )

            self.risk_manager.validate_buy(portfolio, sym, qty, prc, sl, today)

            existing = portfolio.holdings.get(sym)
            if existing is not None:
                total_cost = (existing.average_price * Decimal(existing.quantity)) + (
                    prc * Decimal(qty)
                )
                new_qty = existing.quantity + qty
                new_avg = quantize_price(total_cost / Decimal(new_qty))
                new_sl = sl if sl is not None else existing.stop_loss
            else:
                new_qty = qty
                new_avg = quantize_price(prc)
                new_sl = sl

            updated_holding = Holding(
                symbol=sym,
                quantity=new_qty,
                average_price=new_avg,
                stop_loss=new_sl,
                last_price=prc,
                updated_at=now_iso,
            )
            new_holdings = dict(portfolio.holdings)
            new_holdings[sym] = updated_holding
            new_cash = quantize_money(portfolio.cash - net_debit)

            pre_trade_updated = replace(
                portfolio,
                cash=new_cash,
                holdings=new_holdings,
                updated_at=now_iso,
            )
            pv_after = pre_trade_updated.total_value()

            trade = TradeRecord(
                trade_id=f"trd-{uuid.uuid4().hex}",
                timestamp=now_iso,
                symbol=sym,
                side=OrderSide.BUY,
                quantity=qty,
                price=prc,
                total_value=order_value,
                realized_pnl=Decimal("0.00"),
                trigger=trigger,
                stop_loss=sl,
                charges=cost_breakdown.total_charges,
                net_amount=net_debit,
                cash_after=new_cash,
                portfolio_value_after=pv_after,
                reason=reason,
                strategy=strategy,
            )

            updated = replace(
                pre_trade_updated,
                trades=portfolio.trades + (trade,),
            )
            return updated, (trade,), trade

        return self.store.transaction(
            _op,
            default_initial_capital=self.initial_capital,
            default_risk_config=self.default_risk_config,
            now_iso=now_iso,
        )

    def sell(self, symbol, quantity, price, trigger="manual", reason="", strategy="manual"):
        """Execute a simulated SELL order (supports partial or full exit)."""
        sym = validate_symbol(symbol)
        qty = validate_quantity(quantity)
        raw_prc = validate_positive_price(price, "price")
        prc = apply_slippage(raw_prc, OrderSide.SELL, self.cost_config.slippage_bps)
        now_iso = self._now_iso()
        today = self._today_key()

        def _op(portfolio):
            return self._apply_sell(
                portfolio, sym, qty, prc, trigger, now_iso, today,
                cost_config=self.cost_config, reason=reason, strategy=strategy,
            )

        return self.store.transaction(
            _op,
            default_initial_capital=self.initial_capital,
            default_risk_config=self.default_risk_config,
            now_iso=now_iso,
        )

    def set_stop_loss(self, symbol, stop_loss):
        """Set or clear (stop_loss=None) the stop-loss on an existing holding."""
        sym = validate_symbol(symbol)
        now_iso = self._now_iso()

        def _op(portfolio):
            if sym not in portfolio.holdings:
                raise InsufficientHoldingsError(f"No open holding for {sym}.")
            holding = portfolio.holdings[sym]
            sl = (
                self.risk_manager.validate_stop_loss(holding, stop_loss)
                if stop_loss is not None
                else None
            )
            updated_holding = replace(holding, stop_loss=sl, updated_at=now_iso)
            new_holdings = dict(portfolio.holdings)
            new_holdings[sym] = updated_holding
            updated = replace(portfolio, holdings=new_holdings, updated_at=now_iso)
            return updated, (), updated_holding

        return self.store.transaction(
            _op,
            default_initial_capital=self.initial_capital,
            default_risk_config=self.default_risk_config,
            now_iso=now_iso,
        )

    def update_prices(self, prices):
        """Update mark-to-market last_price for held symbols without executing orders."""
        normalized_prices = _normalize_price_map(prices)
        now_iso = self._now_iso()

        def _op(portfolio):
            new_holdings = dict(portfolio.holdings)
            changed = False
            for sym, prc in normalized_prices.items():
                if sym in new_holdings:
                    new_holdings[sym] = replace(
                        new_holdings[sym], last_price=prc, updated_at=now_iso
                    )
                    changed = True
            if not changed:
                return None, (), portfolio
            updated = replace(portfolio, holdings=new_holdings, updated_at=now_iso)
            return updated, (), updated

        return self.store.transaction(
            _op,
            default_initial_capital=self.initial_capital,
            default_risk_config=self.default_risk_config,
            now_iso=now_iso,
        )

    def evaluate_stop_losses(self, prices):
        """Update prices and automatically liquidate any holdings hitting stop-loss."""
        normalized_prices = _normalize_price_map(prices)
        now_iso = self._now_iso()
        today = self._today_key()

        def _op(portfolio):
            current = portfolio
            new_holdings = dict(current.holdings)
            price_changed = False
            for sym, prc in normalized_prices.items():
                if sym in new_holdings:
                    new_holdings[sym] = replace(
                        new_holdings[sym], last_price=prc, updated_at=now_iso
                    )
                    price_changed = True
            if price_changed:
                current = replace(current, holdings=new_holdings, updated_at=now_iso)

            triggers = self.risk_manager.triggered_stop_losses(current, normalized_prices)
            executed_trades = []
            for sym, trigger_price in triggers:
                qty = current.holdings[sym].quantity
                exec_prc = apply_slippage(trigger_price, OrderSide.SELL, self.cost_config.slippage_bps)
                current, trade_tuple, trade = self._apply_sell(
                    current, sym, qty, exec_prc, "stop_loss", now_iso, today,
                    cost_config=self.cost_config,
                    reason=f"Stop-loss triggered at {trigger_price}",
                    strategy="stop_loss",
                )
                executed_trades.extend(trade_tuple)

            if not price_changed and not executed_trades:
                return None, (), ()
            return current, tuple(executed_trades), tuple(executed_trades)

        return self.store.transaction(
            _op,
            default_initial_capital=self.initial_capital,
            default_risk_config=self.default_risk_config,
            now_iso=now_iso,
        )

    def update_risk_config(self, risk_config):
        """Persist updated RiskConfig thresholds."""
        if not isinstance(risk_config, RiskConfig):
            raise TypeError("risk_config must be a RiskConfig instance.")
        now_iso = self._now_iso()

        def _op(portfolio):
            updated = replace(portfolio, risk_config=risk_config, updated_at=now_iso)
            return updated, (), risk_config

        return self.store.transaction(
            _op,
            default_initial_capital=self.initial_capital,
            default_risk_config=self.default_risk_config,
            now_iso=now_iso,
        )

    def get_portfolio(self):
        """Load current portfolio or return an unpersisted initial snapshot."""
        loaded = self.store.load()
        if loaded is not None:
            return loaded
        return PaperPortfolio(
            initial_capital=self.initial_capital,
            cash=self.initial_capital,
            risk_config=self.default_risk_config,
        )

    def get_valuation(self, prices=None):
        """Compute point-in-time valuation and realized/unrealized P&L."""
        normalized = _normalize_price_map(prices) if prices is not None else None
        portfolio = self.get_portfolio()
        holdings_val = portfolio.holdings_value(normalized)
        total_val = quantize_money(portfolio.cash + holdings_val)
        unrealized = portfolio.unrealized_pnl(normalized)
        total_pnl = quantize_money(portfolio.realized_pnl + unrealized)
        return PortfolioValuation(
            initial_capital=portfolio.initial_capital,
            cash=portfolio.cash,
            holdings_value=holdings_val,
            total_value=total_val,
            realized_pnl=portfolio.realized_pnl,
            unrealized_pnl=unrealized,
            total_pnl=total_pnl,
            open_positions=len(portfolio.holdings),
            total_trades=len(portfolio.trades),
        )

    def get_trade_history(self, symbol=None):
        """Return persisted trade records, optionally filtered by symbol."""
        portfolio = self.get_portfolio()
        if symbol is None:
            return portfolio.trades
        sym = validate_symbol(symbol)
        return tuple(t for t in portfolio.trades if t.symbol == sym)

    @staticmethod
    def _apply_sell(portfolio, sym, qty, prc, trigger, now_iso, today,
                    cost_config=None, reason="", strategy="manual"):
        holding = portfolio.holdings.get(sym)
        if holding is None:
            raise InsufficientHoldingsError(f"Cannot sell {sym}: no shares owned.")
        if qty > holding.quantity:
            raise InsufficientHoldingsError(
                f"Cannot sell {qty} shares of {sym}: only {holding.quantity} owned."
            )

        cfg = cost_config or ZERO_COST_CONFIG
        proceeds = quantize_money(prc * Decimal(qty))
        cost_breakdown = calculate_transaction_costs(proceeds, OrderSide.SELL, cfg)
        net_credit = cost_breakdown.net_amount
        cost_basis = quantize_money(holding.average_price * Decimal(qty))
        trade_pnl = quantize_money(net_credit - cost_basis)

        new_holdings = dict(portfolio.holdings)
        remaining = holding.quantity - qty
        if remaining == 0:
            del new_holdings[sym]
        else:
            new_holdings[sym] = replace(
                holding, quantity=remaining, last_price=prc, updated_at=now_iso
            )

        new_daily = dict(portfolio.daily_realized_pnl)
        new_daily[today] = quantize_money(
            new_daily.get(today, Decimal("0.00")) + trade_pnl
        )

        new_cash = quantize_money(portfolio.cash + net_credit)
        pre_trade_updated = replace(
            portfolio,
            cash=new_cash,
            holdings=new_holdings,
            realized_pnl=quantize_money(portfolio.realized_pnl + trade_pnl),
            daily_realized_pnl=new_daily,
            updated_at=now_iso,
        )
        pv_after = pre_trade_updated.total_value()

        trade = TradeRecord(
            trade_id=f"trd-{uuid.uuid4().hex}",
            timestamp=now_iso,
            symbol=sym,
            side=OrderSide.SELL,
            quantity=qty,
            price=prc,
            total_value=proceeds,
            realized_pnl=trade_pnl,
            trigger=trigger,
            stop_loss=None,
            charges=cost_breakdown.total_charges,
            net_amount=net_credit,
            cash_after=new_cash,
            portfolio_value_after=pv_after,
            reason=reason,
            strategy=strategy,
        )

        updated = replace(
            pre_trade_updated,
            trades=portfolio.trades + (trade,),
        )
        return updated, (trade,), trade


def _normalize_price_map(prices):
    if not isinstance(prices, dict):
        raise ValueError("prices must be a mapping of symbol -> price.")
    return {
        validate_symbol(sym): validate_positive_price(prc, f"prices[{sym}]")
        for sym, prc in prices.items()
    }

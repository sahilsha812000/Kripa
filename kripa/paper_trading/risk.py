"""Risk management rules for simulated NSE paper trading."""

from decimal import Decimal

from kripa.paper_trading.contracts import (
    InvalidOrderError,
    RiskLimitError,
    quantize_money,
    validate_positive_price,
)


class RiskManager:
    """Enforce position allocation, daily loss limits, and stop-loss rules."""

    @staticmethod
    def validate_buy(portfolio, symbol, quantity, price, stop_loss, trading_day):
        """Raise RiskLimitError or InvalidOrderError if a BUY violates risk policy."""
        config = portfolio.risk_config

        if stop_loss is not None:
            sl = validate_positive_price(stop_loss, "stop_loss")
            if sl >= price:
                raise InvalidOrderError(
                    "stop_loss must be strictly less than the BUY price."
                )

        daily_pnl = portfolio.daily_realized_pnl.get(trading_day, Decimal("0.00"))
        if config.max_daily_loss == Decimal("0.00"):
            if daily_pnl < Decimal("0.00"):
                raise RiskLimitError(
                    "Daily loss limit reached (max_daily_loss=0.00); BUY orders are blocked."
                )
        elif daily_pnl <= -config.max_daily_loss:
            raise RiskLimitError(
                f"Daily realized loss limit of {config.max_daily_loss} reached "
                f"(today: {daily_pnl}); BUY orders are blocked."
            )

        portfolio_value = portfolio.total_value({symbol: price})
        if portfolio_value <= Decimal("0.00"):
            raise RiskLimitError("Portfolio value must be positive to open positions.")

        order_value = quantize_money(price * Decimal(quantity))
        existing_value = (
            portfolio.holdings[symbol].market_value(price)
            if symbol in portfolio.holdings
            else Decimal("0.00")
        )
        projected_value = existing_value + order_value
        max_allowed = quantize_money(portfolio_value * config.max_position_allocation)

        if projected_value > max_allowed:
            raise RiskLimitError(
                f"Position value {projected_value} for {symbol} exceeds max allocation "
                f"limit of {max_allowed} ({config.max_position_allocation * 100}% of {portfolio_value})."
            )

    @staticmethod
    def validate_stop_loss(holding, stop_loss):
        """Validate a new stop-loss price against the holding's reference price."""
        sl = validate_positive_price(stop_loss, "stop_loss")
        ref = holding.mark_price()
        if sl >= ref:
            raise InvalidOrderError(
                f"stop_loss ({sl}) must be strictly below reference price ({ref})."
            )
        return sl

    @staticmethod
    def triggered_stop_losses(portfolio, prices):
        """Return list of (symbol, market_price) pairs whose stop-loss has triggered."""
        triggered = []
        for sym in sorted(portfolio.holdings.keys()):
            holding = portfolio.holdings[sym]
            if holding.stop_loss is None or sym not in prices:
                continue
            market_price = validate_positive_price(prices[sym], f"prices[{sym}]")
            if market_price <= holding.stop_loss:
                triggered.append((sym, market_price))
        return triggered

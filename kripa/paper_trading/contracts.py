"""Domain contracts, Decimal helpers, and exceptions for Paper Trading."""

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from enum import Enum
from typing import Dict, Optional, Tuple


DEFAULT_INITIAL_CAPITAL = Decimal("100000.00")
MONEY_QUANT = Decimal("0.01")
PRICE_QUANT = Decimal("0.0001")

_SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9._&-]{0,19}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class PaperTradingError(Exception):
    """Base exception for all paper trading errors."""


class InvalidOrderError(PaperTradingError):
    """Raised when order parameters (symbol, quantity, price, stop-loss) are invalid."""


class InsufficientFundsError(PaperTradingError):
    """Raised when virtual cash is insufficient for a BUY order."""


class InsufficientHoldingsError(PaperTradingError):
    """Raised when owned shares are insufficient for a SELL order."""


class RiskLimitError(PaperTradingError):
    """Raised when an order violates configured risk management limits."""


class CorruptedStateError(PaperTradingError):
    """Raised when persisted portfolio state is malformed or fails integrity checks."""


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


def to_decimal(value, field_name="value"):
    """Convert int, str, or Decimal to a finite Decimal; reject floats and booleans."""
    if isinstance(value, bool):
        raise InvalidOrderError(f"{field_name} must be a Decimal, int, or numeric string, not bool.")
    if isinstance(value, float):
        raise InvalidOrderError(
            f"{field_name} must not be a float; pass Decimal or string for exact precision."
        )
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, (int, str)):
        if isinstance(value, str) and not value.strip():
            raise InvalidOrderError(f"{field_name} must not be empty.")
        try:
            result = Decimal(str(value).strip())
        except (InvalidOperation, ValueError):
            raise InvalidOrderError(f"{field_name} is not a valid decimal number.")
    else:
        raise InvalidOrderError(f"{field_name} must be a Decimal, int, or numeric string.")

    if not result.is_finite():
        raise InvalidOrderError(f"{field_name} must be finite.")
    return result


def quantize_money(value):
    """Round monetary amount to 2 decimal places (paise) using ROUND_HALF_UP."""
    return value.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)


def quantize_price(value):
    """Round price/average cost to 4 decimal places using ROUND_HALF_UP."""
    return value.quantize(PRICE_QUANT, rounding=ROUND_HALF_UP)


def validate_symbol(symbol):
    """Normalize and validate an NSE-style ticker symbol."""
    if not isinstance(symbol, str):
        raise InvalidOrderError("symbol must be a non-empty string.")
    normalized = symbol.strip().upper()
    if not _SYMBOL_RE.match(normalized):
        raise InvalidOrderError(
            "symbol must be 1-20 uppercase alphanumeric characters (., _, &, - allowed)."
        )
    return normalized


def validate_quantity(quantity):
    """Validate integer share quantity (> 0, no booleans or fractions)."""
    if isinstance(quantity, bool) or not isinstance(quantity, int):
        raise InvalidOrderError("quantity must be a positive integer.")
    if quantity <= 0:
        raise InvalidOrderError("quantity must be greater than zero.")
    return quantity


def validate_positive_price(price, field_name="price"):
    """Validate that a price is a finite positive Decimal."""
    dec = to_decimal(price, field_name=field_name)
    if dec <= Decimal("0"):
        raise InvalidOrderError(f"{field_name} must be greater than zero.")
    return dec


@dataclass(frozen=True)
class RiskConfig:
    """Risk management thresholds for simulated trading."""

    max_position_allocation: Decimal = Decimal("0.25")
    max_daily_loss: Decimal = Decimal("5000.00")

    def __post_init__(self):
        alloc = to_decimal(self.max_position_allocation, "max_position_allocation")
        loss = to_decimal(self.max_daily_loss, "max_daily_loss")
        if alloc <= Decimal("0") or alloc > Decimal("1"):
            raise InvalidOrderError("max_position_allocation must be in (0, 1].")
        if loss < Decimal("0"):
            raise InvalidOrderError("max_daily_loss must be >= 0.")
        object.__setattr__(self, "max_position_allocation", alloc)
        object.__setattr__(self, "max_daily_loss", quantize_money(loss))


@dataclass(frozen=True)
class Holding:
    """An open equity position in the virtual portfolio."""

    symbol: str
    quantity: int
    average_price: Decimal
    stop_loss: Optional[Decimal] = None
    last_price: Optional[Decimal] = None
    updated_at: str = ""

    def __post_init__(self):
        sym = validate_symbol(self.symbol)
        qty = validate_quantity(self.quantity)
        avg = validate_positive_price(self.average_price, "average_price")
        sl = None
        if self.stop_loss is not None:
            sl = validate_positive_price(self.stop_loss, "stop_loss")
        lp = None
        if self.last_price is not None:
            lp = validate_positive_price(self.last_price, "last_price")
        object.__setattr__(self, "symbol", sym)
        object.__setattr__(self, "quantity", qty)
        object.__setattr__(self, "average_price", avg)
        object.__setattr__(self, "stop_loss", sl)
        object.__setattr__(self, "last_price", lp)

    def mark_price(self, market_price=None):
        """Return explicit market_price if given, else last_price, else average_price."""
        if market_price is not None:
            return validate_positive_price(market_price, "market_price")
        if self.last_price is not None:
            return self.last_price
        return self.average_price

    def market_value(self, market_price=None):
        return quantize_money(self.mark_price(market_price) * Decimal(self.quantity))

    def unrealized_pnl(self, market_price=None):
        return quantize_money(
            (self.mark_price(market_price) - self.average_price) * Decimal(self.quantity)
        )


@dataclass(frozen=True)
class TradeRecord:
    """Immutable record of a simulated BUY or SELL execution."""

    trade_id: str
    timestamp: str
    symbol: str
    side: OrderSide
    quantity: int
    price: Decimal
    total_value: Decimal
    realized_pnl: Decimal
    trigger: str = "manual"
    stop_loss: Optional[Decimal] = None
    charges: Decimal = Decimal("0.00")
    net_amount: Optional[Decimal] = None
    cash_after: Optional[Decimal] = None
    portfolio_value_after: Optional[Decimal] = None
    reason: str = ""
    strategy: str = "manual"

    def __post_init__(self):
        if not isinstance(self.trade_id, str) or not self.trade_id.strip():
            raise InvalidOrderError("trade_id must be a non-empty string.")
        if not isinstance(self.timestamp, str) or not self.timestamp.strip():
            raise InvalidOrderError("timestamp must be a non-empty string.")
        sym = validate_symbol(self.symbol)
        side = self.side if isinstance(self.side, OrderSide) else OrderSide(str(self.side))
        qty = validate_quantity(self.quantity)
        prc = validate_positive_price(self.price, "price")
        val = quantize_money(to_decimal(self.total_value, "total_value"))
        rpnl = quantize_money(to_decimal(self.realized_pnl, "realized_pnl"))
        chg = quantize_money(to_decimal(self.charges, "charges"))
        if chg < Decimal("0"):
            raise InvalidOrderError("charges cannot be negative.")
        net = (
            quantize_money(to_decimal(self.net_amount, "net_amount"))
            if self.net_amount is not None
            else (quantize_money(val + chg) if side is OrderSide.BUY else quantize_money(val - chg))
        )
        c_after = (
            quantize_money(to_decimal(self.cash_after, "cash_after"))
            if self.cash_after is not None
            else None
        )
        pv_after = (
            quantize_money(to_decimal(self.portfolio_value_after, "portfolio_value_after"))
            if self.portfolio_value_after is not None
            else None
        )
        sl = None
        if self.stop_loss is not None:
            sl = validate_positive_price(self.stop_loss, "stop_loss")
        if self.trigger not in {"manual", "stop_loss", "strategy"}:
            raise InvalidOrderError("trigger must be 'manual', 'stop_loss', or 'strategy'.")
        object.__setattr__(self, "symbol", sym)
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "quantity", qty)
        object.__setattr__(self, "price", prc)
        object.__setattr__(self, "total_value", val)
        object.__setattr__(self, "realized_pnl", rpnl)
        object.__setattr__(self, "stop_loss", sl)
        object.__setattr__(self, "charges", chg)
        object.__setattr__(self, "net_amount", net)
        object.__setattr__(self, "cash_after", c_after)
        object.__setattr__(self, "portfolio_value_after", pv_after)
        object.__setattr__(self, "reason", str(self.reason or ""))
        object.__setattr__(self, "strategy", str(self.strategy or "manual"))


@dataclass(frozen=True)
class PaperPortfolio:
    """Complete persisted state of the virtual paper trading account."""

    initial_capital: Decimal = DEFAULT_INITIAL_CAPITAL
    cash: Decimal = DEFAULT_INITIAL_CAPITAL
    holdings: Dict[str, Holding] = field(default_factory=dict)
    realized_pnl: Decimal = Decimal("0.00")
    daily_realized_pnl: Dict[str, Decimal] = field(default_factory=dict)
    risk_config: RiskConfig = field(default_factory=RiskConfig)
    trades: Tuple[TradeRecord, ...] = ()
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self):
        init_cap = quantize_money(validate_positive_price(self.initial_capital, "initial_capital"))
        cash_val = quantize_money(to_decimal(self.cash, "cash"))
        if cash_val < Decimal("0"):
            raise CorruptedStateError("cash cannot be negative.")
        rpnl = quantize_money(to_decimal(self.realized_pnl, "realized_pnl"))
        clean_daily = {}
        for day_key, amount in dict(self.daily_realized_pnl).items():
            if not isinstance(day_key, str) or not _DATE_RE.match(day_key):
                raise CorruptedStateError("Invalid date key in daily_realized_pnl.")
            clean_daily[day_key] = quantize_money(to_decimal(amount, "daily_realized_pnl"))
        clean_holdings = {}
        for sym, holding in dict(self.holdings).items():
            if not isinstance(holding, Holding):
                raise CorruptedStateError("Holdings must contain Holding instances.")
            if sym != holding.symbol:
                raise CorruptedStateError("Holding key mismatch.")
            clean_holdings[holding.symbol] = holding
        object.__setattr__(self, "initial_capital", init_cap)
        object.__setattr__(self, "cash", cash_val)
        object.__setattr__(self, "holdings", clean_holdings)
        object.__setattr__(self, "realized_pnl", rpnl)
        object.__setattr__(self, "daily_realized_pnl", clean_daily)
        object.__setattr__(self, "trades", tuple(self.trades))

    def holdings_value(self, prices=None):
        """Sum of current market values of all open holdings."""
        price_map = prices or {}
        total = Decimal("0.00")
        for sym, holding in self.holdings.items():
            total += holding.market_value(price_map.get(sym))
        return quantize_money(total)

    def total_value(self, prices=None):
        """Total portfolio value (cash + holdings market value)."""
        return quantize_money(self.cash + self.holdings_value(prices))

    def unrealized_pnl(self, prices=None):
        """Total unrealized P&L across all open holdings."""
        price_map = prices or {}
        total = Decimal("0.00")
        for sym, holding in self.holdings.items():
            total += holding.unrealized_pnl(price_map.get(sym))
        return quantize_money(total)


@dataclass(frozen=True)
class PortfolioValuation:
    """Point-in-time valuation summary of the paper portfolio."""

    initial_capital: Decimal
    cash: Decimal
    holdings_value: Decimal
    total_value: Decimal
    realized_pnl: Decimal
    unrealized_pnl: Decimal
    total_pnl: Decimal
    open_positions: int
    total_trades: int

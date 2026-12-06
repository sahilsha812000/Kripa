"""Simulated NSE equity transaction costs and slippage models."""

from dataclasses import dataclass
from decimal import Decimal

from kripa.paper_trading.contracts import (
    InvalidOrderError,
    OrderSide,
    quantize_money,
    quantize_price,
    to_decimal,
)


@dataclass(frozen=True)
class TransactionCostConfig:
    """Configurable Indian NSE equity cash-market transaction cost parameters."""

    brokerage_rate: Decimal = Decimal("0.0003")  # 0.03%
    brokerage_cap: Decimal = Decimal("20.00")    # Max Rs 20 per executed order
    stt_rate_buy: Decimal = Decimal("0.001")     # 0.1% delivery STT on BUY
    stt_rate_sell: Decimal = Decimal("0.001")    # 0.1% delivery STT on SELL
    exchange_txn_rate: Decimal = Decimal("0.0000297")  # NSE ~0.00297%
    sebi_rate: Decimal = Decimal("0.000001")     # Rs 10 per crore (0.0001%)
    stamp_duty_buy_rate: Decimal = Decimal("0.00015")  # 0.015% on BUY
    gst_rate: Decimal = Decimal("0.18")          # 18% GST on brokerage + exchange + SEBI
    slippage_bps: Decimal = Decimal("5")         # 5 bps (0.05%) simulated market impact

    def __post_init__(self):
        for name in (
            "brokerage_rate", "brokerage_cap", "stt_rate_buy", "stt_rate_sell",
            "exchange_txn_rate", "sebi_rate", "stamp_duty_buy_rate", "gst_rate",
            "slippage_bps",
        ):
            val = to_decimal(getattr(self, name), name)
            if val < Decimal("0"):
                raise InvalidOrderError(f"{name} must be >= 0.")
            object.__setattr__(self, name, val)


ZERO_COST_CONFIG = TransactionCostConfig(
    brokerage_rate=Decimal("0"),
    brokerage_cap=Decimal("0"),
    stt_rate_buy=Decimal("0"),
    stt_rate_sell=Decimal("0"),
    exchange_txn_rate=Decimal("0"),
    sebi_rate=Decimal("0"),
    stamp_duty_buy_rate=Decimal("0"),
    gst_rate=Decimal("0"),
    slippage_bps=Decimal("0"),
)


@dataclass(frozen=True)
class TransactionCostBreakdown:
    """Itemized simulated charges for a single executed order."""

    gross_amount: Decimal
    brokerage: Decimal
    stt: Decimal
    exchange_charges: Decimal
    sebi_charges: Decimal
    stamp_duty: Decimal
    gst: Decimal
    total_charges: Decimal
    net_amount: Decimal


def apply_slippage(price, side, slippage_bps=Decimal("0")):
    """Apply adverse simulated slippage in basis points (BUY higher, SELL lower)."""
    prc = to_decimal(price, "price")
    bps = to_decimal(slippage_bps, "slippage_bps")
    if bps == Decimal("0"):
        return quantize_price(prc)
    factor = bps / Decimal("10000")
    order_side = side if isinstance(side, OrderSide) else OrderSide(str(side))
    if order_side is OrderSide.BUY:
        return quantize_price(prc * (Decimal("1") + factor))
    return quantize_price(prc * (Decimal("1") - factor))


def calculate_transaction_costs(gross_amount, side, config=None):
    """Calculate itemized Indian equity transaction costs using Decimal."""
    cfg = config or TransactionCostConfig()
    gross = quantize_money(to_decimal(gross_amount, "gross_amount"))
    if gross <= Decimal("0"):
        raise InvalidOrderError("gross_amount must be positive.")
    order_side = side if isinstance(side, OrderSide) else OrderSide(str(side))

    raw_brokerage = quantize_money(gross * cfg.brokerage_rate)
    brokerage = min(raw_brokerage, quantize_money(cfg.brokerage_cap)) if cfg.brokerage_cap > Decimal("0") else raw_brokerage

    stt_rate = cfg.stt_rate_buy if order_side is OrderSide.BUY else cfg.stt_rate_sell
    stt = quantize_money(gross * stt_rate)
    exchange_charges = quantize_money(gross * cfg.exchange_txn_rate)
    sebi_charges = quantize_money(gross * cfg.sebi_rate)
    stamp_duty = quantize_money(gross * cfg.stamp_duty_buy_rate) if order_side is OrderSide.BUY else Decimal("0.00")
    gst = quantize_money((brokerage + exchange_charges + sebi_charges) * cfg.gst_rate)

    total_charges = quantize_money(
        brokerage + stt + exchange_charges + sebi_charges + stamp_duty + gst
    )
    if order_side is OrderSide.BUY:
        net_amount = quantize_money(gross + total_charges)
    else:
        net_amount = quantize_money(gross - total_charges)

    return TransactionCostBreakdown(
        gross_amount=gross,
        brokerage=brokerage,
        stt=stt,
        exchange_charges=exchange_charges,
        sebi_charges=sebi_charges,
        stamp_duty=stamp_duty,
        gst=gst,
        total_charges=total_charges,
        net_amount=net_amount,
    )

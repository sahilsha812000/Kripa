"""Daily risk monitor enforcing Rs 50 warning and Rs 100 combined loss cutoff."""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Optional

from kripa.paper_trading.contracts import (
    InvalidOrderError,
    quantize_money,
    to_decimal,
)
from kripa.paper_trading.session import IST, to_ist


class DailyRiskStatus(str, Enum):
    NORMAL = "normal"
    WARNING = "warning"
    CUTOFF = "cutoff"


@dataclass(frozen=True)
class DailyRiskConfig:
    """Thresholds for combined (realized + unrealized) daily P&L monitoring."""

    warning_loss: Decimal = Decimal("50.00")
    cutoff_loss: Decimal = Decimal("100.00")

    def __post_init__(self):
        warn = quantize_money(to_decimal(self.warning_loss, "warning_loss"))
        cut = quantize_money(to_decimal(self.cutoff_loss, "cutoff_loss"))
        if warn <= Decimal("0.00") or cut <= Decimal("0.00"):
            raise InvalidOrderError("warning_loss and cutoff_loss must be positive.")
        if warn > cut:
            raise InvalidOrderError("warning_loss must be <= cutoff_loss.")
        object.__setattr__(self, "warning_loss", warn)
        object.__setattr__(self, "cutoff_loss", cut)


@dataclass(frozen=True)
class DailyRiskEvaluation:
    """Point-in-time evaluation of daily loss rules."""

    trading_day: str
    daily_realized_pnl: Decimal
    unrealized_pnl: Decimal
    combined_daily_pnl: Decimal
    status: DailyRiskStatus
    allow_new_buys: bool
    allow_risk_reducing_sells: bool
    remaining_loss_allowance: Decimal
    warning_message: Optional[str]


class DailyRiskMonitor:
    """Evaluates Rs 50 warning and Rs 100 combined realized+unrealized daily cutoff."""

    def __init__(self, config: Optional[DailyRiskConfig] = None, clock=None):
        self.config = config or DailyRiskConfig()
        self.clock = clock or (lambda: datetime.now(IST))

    def evaluate(self, portfolio, prices=None, now=None) -> DailyRiskEvaluation:
        ist_now = to_ist(now or self.clock())
        trading_day = ist_now.date().isoformat()
        daily_realized = quantize_money(
            portfolio.daily_realized_pnl.get(trading_day, Decimal("0.00"))
        )
        unrealized = quantize_money(portfolio.unrealized_pnl(prices))
        combined = quantize_money(daily_realized + unrealized)

        remaining = max(Decimal("0.00"), quantize_money(self.config.cutoff_loss + combined))

        if combined <= -self.config.cutoff_loss:
            return DailyRiskEvaluation(
                trading_day=trading_day,
                daily_realized_pnl=daily_realized,
                unrealized_pnl=unrealized,
                combined_daily_pnl=combined,
                status=DailyRiskStatus.CUTOFF,
                allow_new_buys=False,
                allow_risk_reducing_sells=True,
                remaining_loss_allowance=Decimal("0.00"),
                warning_message=(
                    f"CUTOFF: Combined daily P&L ({combined}) reached/exceeded "
                    f"-₹{self.config.cutoff_loss}. New BUY orders blocked for {trading_day}; "
                    "open positions continue to be monitored."
                ),
            )

        if combined <= -self.config.warning_loss:
            return DailyRiskEvaluation(
                trading_day=trading_day,
                daily_realized_pnl=daily_realized,
                unrealized_pnl=unrealized,
                combined_daily_pnl=combined,
                status=DailyRiskStatus.WARNING,
                allow_new_buys=True,
                allow_risk_reducing_sells=True,
                remaining_loss_allowance=remaining,
                warning_message=(
                    f"WARNING: Combined daily P&L ({combined}) reached/exceeded "
                    f"-₹{self.config.warning_loss}. Review open positions."
                ),
            )

        return DailyRiskEvaluation(
            trading_day=trading_day,
            daily_realized_pnl=daily_realized,
            unrealized_pnl=unrealized,
            combined_daily_pnl=combined,
            status=DailyRiskStatus.NORMAL,
            allow_new_buys=True,
            allow_risk_reducing_sells=True,
            remaining_loss_allowance=remaining,
            warning_message=None,
        )

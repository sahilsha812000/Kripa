"""Daily reports, 7-day experiment report, and CSV ledger export."""

import csv
import io
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import Dict, Optional, Sequence, Tuple

from kripa.paper_trading.contracts import OrderSide, quantize_money
from kripa.paper_trading.session import IST


@dataclass(frozen=True)
class DailyReport:
    """End-of-session daily performance and risk summary."""

    trading_day: str
    starting_capital: Decimal
    ending_capital: Decimal
    realized_pnl: Decimal
    unrealized_pnl: Decimal
    total_daily_pnl: Decimal
    trades_count: int
    winning_trades: int
    losing_trades: int
    open_positions_count: int
    risk_events: Tuple[str, ...]
    rejected_trades: Tuple[str, ...]


@dataclass(frozen=True)
class StockPerformance:
    symbol: str
    realized_pnl: Decimal
    trades_count: int


@dataclass(frozen=True)
class ExperimentReport:
    """Seven-day paper trading experiment summary report."""

    start_date: str
    end_date: str
    initial_capital: Decimal
    final_portfolio_value: Decimal
    total_realized_pnl: Decimal
    total_unrealized_pnl: Decimal
    net_return_pct: Decimal
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: Decimal
    largest_daily_loss: Decimal
    largest_daily_profit: Decimal
    max_drawdown_pct: Decimal
    best_performing_stocks: Tuple[StockPerformance, ...]
    worst_performing_stocks: Tuple[StockPerformance, ...]
    daily_reports: Tuple[DailyReport, ...]


def generate_daily_report(
    portfolio,
    trading_day: str,
    starting_capital: Optional[Decimal] = None,
    prices: Optional[Dict[str, Decimal]] = None,
    risk_events: Sequence[str] = (),
    rejected_trades: Sequence[str] = (),
) -> DailyReport:
    """Build a DailyReport for a specific IST trading day (YYYY-MM-DD)."""
    day_trades = [t for t in portfolio.trades if t.timestamp.startswith(trading_day)]
    sell_trades = [t for t in day_trades if t.side is OrderSide.SELL]
    winning = sum(1 for t in sell_trades if t.realized_pnl > Decimal("0.00"))
    losing = sum(1 for t in sell_trades if t.realized_pnl < Decimal("0.00"))

    ending_val = portfolio.total_value(prices)
    start_val = quantize_money(starting_capital) if starting_capital is not None else portfolio.initial_capital
    realized = quantize_money(portfolio.daily_realized_pnl.get(trading_day, Decimal("0.00")))
    unrealized = quantize_money(portfolio.unrealized_pnl(prices))
    total_daily = quantize_money(realized + unrealized)

    return DailyReport(
        trading_day=trading_day,
        starting_capital=start_val,
        ending_capital=ending_val,
        realized_pnl=realized,
        unrealized_pnl=unrealized,
        total_daily_pnl=total_daily,
        trades_count=len(day_trades),
        winning_trades=winning,
        losing_trades=losing,
        open_positions_count=len(portfolio.holdings),
        risk_events=tuple(risk_events),
        rejected_trades=tuple(rejected_trades),
    )


def generate_experiment_report(
    portfolio,
    daily_reports: Sequence[DailyReport] = (),
    start_date: str = "",
    end_date: str = "",
    prices: Optional[Dict[str, Decimal]] = None,
) -> ExperimentReport:
    """Build a 7-day experiment summary report with drawdown and stock rankings."""
    initial = portfolio.initial_capital
    final_val = portfolio.total_value(prices)
    total_realized = portfolio.realized_pnl
    total_unrealized = portfolio.unrealized_pnl(prices)
    net_return_pct = (
        ((final_val - initial) / initial * Decimal("100")).quantize(Decimal("0.01"))
        if initial > Decimal("0")
        else Decimal("0.00")
    )

    sell_trades = [t for t in portfolio.trades if t.side is OrderSide.SELL]
    winning = sum(1 for t in sell_trades if t.realized_pnl > Decimal("0.00"))
    losing = sum(1 for t in sell_trades if t.realized_pnl < Decimal("0.00"))
    closed_count = winning + losing
    win_rate = (
        (Decimal(winning) / Decimal(closed_count) * Decimal("100")).quantize(Decimal("0.01"))
        if closed_count > 0
        else Decimal("0.00")
    )

    daily_pnls = [r.total_daily_pnl for r in daily_reports] or list(portfolio.daily_realized_pnl.values())
    largest_loss = min((p for p in daily_pnls if p < Decimal("0")), default=Decimal("0.00"))
    largest_profit = max((p for p in daily_pnls if p > Decimal("0")), default=Decimal("0.00"))

    # Max drawdown from equity curve (daily ending capitals or trade portfolio_value_after)
    equity_curve = [initial]
    if daily_reports:
        equity_curve.extend(r.ending_capital for r in daily_reports)
    else:
        for t in portfolio.trades:
            if t.portfolio_value_after is not None:
                equity_curve.append(t.portfolio_value_after)
    equity_curve.append(final_val)

    peak = equity_curve[0]
    max_dd = Decimal("0.00")
    for val in equity_curve:
        if val > peak:
            peak = val
        if peak > Decimal("0"):
            dd = ((peak - val) / peak * Decimal("100")).quantize(Decimal("0.01"))
            if dd > max_dd:
                max_dd = dd

    by_symbol: Dict[str, Decimal] = {}
    counts_by_symbol: Dict[str, int] = {}
    for t in portfolio.trades:
        counts_by_symbol[t.symbol] = counts_by_symbol.get(t.symbol, 0) + 1
        if t.side is OrderSide.SELL:
            by_symbol[t.symbol] = quantize_money(by_symbol.get(t.symbol, Decimal("0.00")) + t.realized_pnl)
        else:
            by_symbol.setdefault(t.symbol, Decimal("0.00"))

    stock_perf = [
        StockPerformance(symbol=sym, realized_pnl=pnl, trades_count=counts_by_symbol[sym])
        for sym, pnl in by_symbol.items()
    ]
    best = tuple(sorted(stock_perf, key=lambda s: (-s.realized_pnl, s.symbol))[:5])
    worst = tuple(sorted(stock_perf, key=lambda s: (s.realized_pnl, s.symbol))[:5])

    return ExperimentReport(
        start_date=start_date or (daily_reports[0].trading_day if daily_reports else ""),
        end_date=end_date or (daily_reports[-1].trading_day if daily_reports else ""),
        initial_capital=initial,
        final_portfolio_value=final_val,
        total_realized_pnl=total_realized,
        total_unrealized_pnl=total_unrealized,
        net_return_pct=net_return_pct,
        total_trades=len(portfolio.trades),
        winning_trades=winning,
        losing_trades=losing,
        win_rate_pct=win_rate,
        largest_daily_loss=quantize_money(largest_loss),
        largest_daily_profit=quantize_money(largest_profit),
        max_drawdown_pct=max_dd,
        best_performing_stocks=best,
        worst_performing_stocks=worst,
        daily_reports=tuple(daily_reports),
    )


def export_trades_csv(trades, output_path=None) -> str:
    """Export TradeRecords to CSV (and optionally write atomically with 0o600)."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "trade_id",
            "timestamp_ist",
            "symbol",
            "side",
            "quantity",
            "price",
            "gross_amount",
            "charges",
            "net_amount",
            "cash_after",
            "portfolio_value_after",
            "realized_pnl",
            "trigger",
            "reason",
            "strategy",
        ]
    )
    for t in trades:
        writer.writerow(
            [
                t.trade_id,
                t.timestamp,
                t.symbol,
                t.side.value,
                t.quantity,
                str(t.price),
                str(t.total_value),
                str(t.charges),
                str(t.net_amount if t.net_amount is not None else t.total_value),
                str(t.cash_after) if t.cash_after is not None else "",
                str(t.portfolio_value_after) if t.portfolio_value_after is not None else "",
                str(t.realized_pnl),
                t.trigger,
                t.reason,
                t.strategy,
            ]
        )
    content = buf.getvalue()
    if output_path is not None:
        _atomic_write_text(output_path, content)
    return content


def save_report_json(report, output_path: str) -> None:
    """Persist a DailyReport or ExperimentReport atomically as JSON (0o600)."""
    payload = _to_json_safe(asdict(report))
    _atomic_write_text(output_path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _to_json_safe(obj):
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return obj


def _atomic_write_text(path: str, content: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, mode=0o700, exist_ok=True)
    os.chmod(directory, 0o700)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=directory,
            prefix=".report.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            os.chmod(tmp_path, 0o600)
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, path)
        os.chmod(path, 0o600)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

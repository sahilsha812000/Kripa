"""Authenticated, strictly read-only Paper Trading API endpoints (Stage D2A)."""

from datetime import datetime
from decimal import Decimal
from typing import Optional

from flask import Blueprint, Response, current_app, jsonify, request

from kripa.paper_trading.contracts import (
    CorruptedStateError,
    InvalidOrderError,
    validate_symbol,
)
from kripa.paper_trading.daily_risk import DailyRiskMonitor
from kripa.paper_trading.market_data import LIQUID_NIFTY50_SYMBOLS
from kripa.paper_trading.reports import (
    export_trades_csv,
    generate_daily_report,
    generate_experiment_report,
)
from kripa.paper_trading.scheduler import SchedulerState
from kripa.paper_trading.session import IST, NSEMarketCalendar, to_ist


paper_bp = Blueprint("paper_readonly", __name__, url_prefix="/api/paper")


def _get_components():
    ext = current_app.extensions
    engine = ext["kripa_paper_engine"]
    risk_monitor = ext["kripa_daily_risk_monitor"]
    calendar = ext["kripa_market_calendar"]
    scheduler = ext.get("kripa_paper_scheduler")
    market_data = ext.get("kripa_market_data_engine")
    clock = ext.get("kripa_paper_clock") or (lambda: datetime.now(IST))
    return engine, risk_monitor, calendar, scheduler, market_data, clock


def _load_scheduler_state(scheduler) -> SchedulerState:
    if scheduler is None:
        return SchedulerState()
    return scheduler.load_state()


def _serialize_trade_row(trade):
    return {
        "trade_id": trade.trade_id,
        "timestamp": trade.timestamp,
        "symbol": trade.symbol,
        "side": trade.side.value,
        "quantity": trade.quantity,
        "price": str(trade.price),
        "gross_amount": str(trade.total_value),
        "charges": str(trade.charges),
        "net_amount": str(trade.net_amount if trade.net_amount is not None else trade.total_value),
        "cash_after": str(trade.cash_after) if trade.cash_after is not None else None,
        "portfolio_value_after": (
            str(trade.portfolio_value_after) if trade.portfolio_value_after is not None else None
        ),
        "realized_pnl": str(trade.realized_pnl),
        "trigger": trade.trigger,
        "stop_loss": str(trade.stop_loss) if trade.stop_loss is not None else None,
        "reason": trade.reason,
        "strategy": trade.strategy,
    }


@paper_bp.route("/overview", methods=["GET"])
def overview():
    engine, risk_monitor, _cal, _sched, _md, clock = _get_components()
    try:
        now = to_ist(clock())
        portfolio = engine.get_portfolio()
        valuation = engine.get_valuation()
        risk_eval = risk_monitor.evaluate(portfolio, now=now)
        return (
            jsonify(
                {
                    "initialized": engine.store.exists(),
                    "initial_capital": str(valuation.initial_capital),
                    "cash": str(valuation.cash),
                    "holdings_value": str(valuation.holdings_value),
                    "portfolio_value": str(valuation.total_value),
                    "total_equity": str(valuation.total_value),
                    "realized_pnl": str(valuation.realized_pnl),
                    "unrealized_pnl": str(valuation.unrealized_pnl),
                    "total_pnl": str(valuation.total_pnl),
                    "today_pnl": str(risk_eval.combined_daily_pnl),
                    "open_positions": valuation.open_positions,
                    "completed_trades": valuation.total_trades,
                    "paper_trading_only": True,
                }
            ),
            200,
        )
    except CorruptedStateError:
        return jsonify({"error": "portfolio_state_corrupted"}), 500


@paper_bp.route("/risk", methods=["GET"])
def risk():
    engine, risk_monitor, _cal, _sched, _md, clock = _get_components()
    try:
        now = to_ist(clock())
        portfolio = engine.get_portfolio()
        ev = risk_monitor.evaluate(portfolio, now=now)
        return (
            jsonify(
                {
                    "trading_day": ev.trading_day,
                    "warning_loss": str(risk_monitor.config.warning_loss),
                    "cutoff_loss": str(risk_monitor.config.cutoff_loss),
                    "daily_realized_pnl": str(ev.daily_realized_pnl),
                    "unrealized_pnl": str(ev.unrealized_pnl),
                    "combined_daily_pnl": str(ev.combined_daily_pnl),
                    "remaining_loss_allowance": str(ev.remaining_loss_allowance),
                    "status": ev.status.value,
                    "allow_new_buys": ev.allow_new_buys,
                    "allow_risk_reducing_sells": ev.allow_risk_reducing_sells,
                    "warning_message": ev.warning_message,
                    "max_position_allocation": str(portfolio.risk_config.max_position_allocation),
                    "max_daily_loss": str(portfolio.risk_config.max_daily_loss),
                }
            ),
            200,
        )
    except CorruptedStateError:
        return jsonify({"error": "portfolio_state_corrupted"}), 500


@paper_bp.route("/positions", methods=["GET"])
def positions():
    engine, _rm, _cal, _sched, _md, _clock = _get_components()
    try:
        portfolio = engine.get_portfolio()
        rows = []
        for sym in sorted(portfolio.holdings.keys()):
            h = portfolio.holdings[sym]
            mark = h.mark_price()
            rows.append(
                {
                    "symbol": h.symbol,
                    "quantity": h.quantity,
                    "average_price": str(h.average_price),
                    "current_price": str(mark),
                    "position_value": str(h.market_value(mark)),
                    "unrealized_pnl": str(h.unrealized_pnl(mark)),
                    "stop_loss": str(h.stop_loss) if h.stop_loss is not None else None,
                    "updated_at": h.updated_at,
                }
            )
        return jsonify({"positions": rows, "count": len(rows)}), 200
    except CorruptedStateError:
        return jsonify({"error": "portfolio_state_corrupted"}), 500


@paper_bp.route("/trades", methods=["GET"])
def trades():
    engine, _rm, _cal, _sched, _md, _clock = _get_components()
    symbol_param = request.args.get("symbol")
    limit_param = request.args.get("limit")

    sym: Optional[str] = None
    if symbol_param is not None and symbol_param.strip():
        try:
            sym = validate_symbol(symbol_param)
        except InvalidOrderError:
            return jsonify({"error": "invalid_symbol"}), 400

    limit: Optional[int] = None
    if limit_param is not None and limit_param.strip():
        try:
            limit = int(limit_param)
            if limit < 1 or limit > 1000:
                return jsonify({"error": "invalid_limit"}), 400
        except ValueError:
            return jsonify({"error": "invalid_limit"}), 400

    try:
        records = engine.get_trade_history(symbol=sym)
        if limit is not None:
            records = records[-limit:]
        return (
            jsonify(
                {
                    "trades": [_serialize_trade_row(t) for t in records],
                    "count": len(records),
                }
            ),
            200,
        )
    except CorruptedStateError:
        return jsonify({"error": "portfolio_state_corrupted"}), 500


@paper_bp.route("/trades.csv", methods=["GET"])
def trades_csv():
    engine, _rm, _cal, _sched, _md, _clock = _get_components()
    symbol_param = request.args.get("symbol")
    sym: Optional[str] = None
    if symbol_param is not None and symbol_param.strip():
        try:
            sym = validate_symbol(symbol_param)
        except InvalidOrderError:
            return jsonify({"error": "invalid_symbol"}), 400

    try:
        records = engine.get_trade_history(symbol=sym)
        csv_text = export_trades_csv(records)
        return Response(
            csv_text,
            status=200,
            mimetype="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="kripa_paper_trades.csv"',
            },
        )
    except CorruptedStateError:
        return jsonify({"error": "portfolio_state_corrupted"}), 500


@paper_bp.route("/performance", methods=["GET"])
def performance():
    engine, _rm, _cal, scheduler, _md, clock = _get_components()
    try:
        now = to_ist(clock())
        today = now.date().isoformat()
        portfolio = engine.get_portfolio()
        sched_state = _load_scheduler_state(scheduler)
        start_cap_str = sched_state.daily_starting_capital.get(today)
        start_cap = Decimal(start_cap_str) if start_cap_str else portfolio.initial_capital

        daily = generate_daily_report(
            portfolio,
            trading_day=today,
            starting_capital=start_cap,
            risk_events=sched_state.daily_risk_events.get(today, ()),
            rejected_trades=sched_state.daily_rejections.get(today, ()),
        )
        exp = generate_experiment_report(portfolio, daily_reports=[daily])
        return (
            jsonify(
                {
                    "daily": {
                        "trading_day": daily.trading_day,
                        "starting_capital": str(daily.starting_capital),
                        "ending_capital": str(daily.ending_capital),
                        "realized_pnl": str(daily.realized_pnl),
                        "unrealized_pnl": str(daily.unrealized_pnl),
                        "total_daily_pnl": str(daily.total_daily_pnl),
                        "trades_count": daily.trades_count,
                        "winning_trades": daily.winning_trades,
                        "losing_trades": daily.losing_trades,
                        "open_positions_count": daily.open_positions_count,
                        "risk_events": list(daily.risk_events),
                        "rejected_trades": list(daily.rejected_trades),
                    },
                    "experiment": {
                        "start_date": exp.start_date,
                        "end_date": exp.end_date,
                        "initial_capital": str(exp.initial_capital),
                        "final_portfolio_value": str(exp.final_portfolio_value),
                        "total_realized_pnl": str(exp.total_realized_pnl),
                        "total_unrealized_pnl": str(exp.total_unrealized_pnl),
                        "net_return_pct": str(exp.net_return_pct),
                        "total_trades": exp.total_trades,
                        "winning_trades": exp.winning_trades,
                        "losing_trades": exp.losing_trades,
                        "win_rate_pct": str(exp.win_rate_pct),
                        "largest_daily_loss": str(exp.largest_daily_loss),
                        "largest_daily_profit": str(exp.largest_daily_profit),
                        "max_drawdown_pct": str(exp.max_drawdown_pct),
                        "best_performing_stocks": [
                            {"symbol": s.symbol, "realized_pnl": str(s.realized_pnl), "trades_count": s.trades_count}
                            for s in exp.best_performing_stocks
                        ],
                        "worst_performing_stocks": [
                            {"symbol": s.symbol, "realized_pnl": str(s.realized_pnl), "trades_count": s.trades_count}
                            for s in exp.worst_performing_stocks
                        ],
                    },
                }
            ),
            200,
        )
    except CorruptedStateError:
        return jsonify({"error": "portfolio_state_corrupted"}), 500


@paper_bp.route("/status", methods=["GET"])
def status():
    _eng, _rm, calendar, scheduler, market_data, clock = _get_components()
    try:
        now = to_ist(clock())
        session = calendar.session_state(now)
        next_open = calendar.next_market_open(now)
        sched_state = _load_scheduler_state(scheduler)

        if market_data is not None:
            md_health = market_data.health()
            md_payload = {
                "provider_name": md_health.provider_name,
                "connected": md_health.connected,
                "last_successful_update": (
                    md_health.last_successful_update.isoformat()
                    if md_health.last_successful_update is not None
                    else None
                ),
                "consecutive_failures": md_health.consecutive_failures,
                "last_error": md_health.last_error,
            }
        else:
            md_payload = {
                "provider_name": "unconfigured",
                "connected": False,
                "last_successful_update": None,
                "consecutive_failures": 0,
                "last_error": None,
            }

        return (
            jsonify(
                {
                    "current_time_ist": now.isoformat(),
                    "session_state": session.value,
                    "is_market_open": calendar.is_market_open(now),
                    "next_market_open_ist": next_open.isoformat(),
                    "scheduler": {
                        "cycle_count": sched_state.cycle_count,
                        "error_count": sched_state.error_count,
                        "last_run_at": sched_state.last_run_at,
                        "last_cycle_slot": sched_state.last_cycle_slot,
                        "last_daily_report_date": sched_state.last_daily_report_date,
                        "last_error": sched_state.last_error,
                    },
                    "market_data": md_payload,
                    "monitored_symbols": list(LIQUID_NIFTY50_SYMBOLS),
                    "paper_trading_only": True,
                    "real_money_trading": False,
                }
            ),
            200,
        )
    except CorruptedStateError:
        return jsonify({"error": "scheduler_state_corrupted"}), 500

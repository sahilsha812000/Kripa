"""Automated IST market-session scheduler with duplicate-run and restart protection."""

import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Dict, Optional, Tuple

from kripa.paper_trading.autotrader import AutoTradeCycleResult
from kripa.paper_trading.contracts import CorruptedStateError
from kripa.paper_trading.daily_risk import (
    DailyRiskEvaluation,
    DailyRiskMonitor,
    DailyRiskStatus,
)
from kripa.paper_trading.reports import (
    DailyReport,
    generate_daily_report,
    save_report_json,
)
from kripa.paper_trading.session import (
    IST,
    MarketSessionState,
    NSEMarketCalendar,
    to_ist,
)


@dataclass(frozen=True)
class SchedulerState:
    """Persisted scheduler checkpoint for restart recovery and duplicate protection."""

    last_cycle_slot: Optional[str] = None
    last_daily_report_date: Optional[str] = None
    last_run_at: Optional[str] = None
    daily_starting_capital: Dict[str, str] = field(default_factory=dict)
    daily_risk_events: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    daily_rejections: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    cycle_count: int = 0
    error_count: int = 0
    last_error: Optional[str] = None


@dataclass(frozen=True)
class SchedulerTickResult:
    """Outcome of a single scheduler tick."""

    timestamp: str
    session_state: MarketSessionState
    executed: bool
    skipped_reason: Optional[str]
    cycle_result: Optional[AutoTradeCycleResult] = None
    risk_evaluation: Optional[DailyRiskEvaluation] = None
    daily_report: Optional[DailyReport] = None
    error: Optional[str] = None


def slot_key(dt: datetime, interval_minutes: int = 5) -> str:
    """Compute a deterministic IST time-bucket key for duplicate-run protection."""
    ist_dt = to_ist(dt)
    bucket_min = (ist_dt.minute // interval_minutes) * interval_minutes
    return ist_dt.strftime("%Y-%m-%dT%H:") + f"{bucket_min:02d}"


class PaperTradingScheduler:
    """Drives AutoTrader during NSE IST hours with daily risk and report automation."""

    def __init__(
        self,
        autotrader,
        calendar: Optional[NSEMarketCalendar] = None,
        daily_risk_monitor: Optional[DailyRiskMonitor] = None,
        interval_minutes: int = 5,
        state_dir: Optional[str] = None,
        clock=None,
    ):
        if interval_minutes < 1 or interval_minutes > 60:
            raise ValueError("interval_minutes must be between 1 and 60.")
        self.autotrader = autotrader
        self.calendar = calendar or NSEMarketCalendar()
        self.daily_risk = daily_risk_monitor or DailyRiskMonitor(clock=clock)
        self.interval_minutes = int(interval_minutes)
        self.clock = clock or (lambda: datetime.now(IST))

        base_dir = state_dir or self.autotrader.engine.store.directory
        self.state_dir = os.path.abspath(base_dir)
        self.state_path = os.path.join(self.state_dir, "scheduler_state.json")
        self.reports_dir = os.path.join(self.state_dir, "reports")

    def load_state(self) -> SchedulerState:
        if not os.path.exists(self.state_path):
            return SchedulerState()
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(self.state_path, flags)
            with os.fdopen(fd, "r", encoding="utf-8") as handle:
                raw = json.load(handle)
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            raise CorruptedStateError(
                f"Scheduler state could not be read safely: {exc.__class__.__name__}"
            ) from None
        if not isinstance(raw, dict):
            raise CorruptedStateError("Scheduler state must be a JSON object.")
        return SchedulerState(
            last_cycle_slot=raw.get("last_cycle_slot"),
            last_daily_report_date=raw.get("last_daily_report_date"),
            last_run_at=raw.get("last_run_at"),
            daily_starting_capital=dict(raw.get("daily_starting_capital") or {}),
            daily_risk_events={
                k: tuple(v) for k, v in (raw.get("daily_risk_events") or {}).items()
            },
            daily_rejections={
                k: tuple(v) for k, v in (raw.get("daily_rejections") or {}).items()
            },
            cycle_count=int(raw.get("cycle_count", 0)),
            error_count=int(raw.get("error_count", 0)),
            last_error=raw.get("last_error"),
        )

    def save_state(self, state: SchedulerState) -> None:
        os.makedirs(self.state_dir, mode=0o700, exist_ok=True)
        os.chmod(self.state_dir, 0o700)
        payload = {
            "last_cycle_slot": state.last_cycle_slot,
            "last_daily_report_date": state.last_daily_report_date,
            "last_run_at": state.last_run_at,
            "daily_starting_capital": dict(state.daily_starting_capital),
            "daily_risk_events": {k: list(v) for k, v in state.daily_risk_events.items()},
            "daily_rejections": {k: list(v) for k, v in state.daily_rejections.items()},
            "cycle_count": state.cycle_count,
            "error_count": state.error_count,
            "last_error": state.last_error,
        }
        serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.state_dir,
                prefix=".sched.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = tmp_file.name
                os.chmod(tmp_path, 0o600)
                tmp_file.write(serialized)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, self.state_path)
            os.chmod(self.state_path, 0o600)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def tick(self, now: Optional[datetime] = None) -> SchedulerTickResult:
        """Evaluate market session, run at most one cycle per slot, and emit post-market report."""
        ist_now = to_ist(now or self.clock())
        now_iso = ist_now.isoformat()
        today = ist_now.date().isoformat()
        session = self.calendar.session_state(ist_now)
        state = self.load_state()

        if session in (
            MarketSessionState.WEEKEND,
            MarketSessionState.HOLIDAY,
            MarketSessionState.PRE_MARKET,
        ):
            return SchedulerTickResult(
                timestamp=now_iso,
                session_state=session,
                executed=False,
                skipped_reason=f"Market closed ({session.value}).",
            )

        if session is MarketSessionState.POST_MARKET:
            if state.last_daily_report_date == today:
                return SchedulerTickResult(
                    timestamp=now_iso,
                    session_state=session,
                    executed=False,
                    skipped_reason="Post-market; daily report already generated.",
                )
            portfolio = self.autotrader.engine.get_portfolio()
            start_cap_str = state.daily_starting_capital.get(today)
            start_cap = Decimal(start_cap_str) if start_cap_str else portfolio.total_value()
            report = generate_daily_report(
                portfolio,
                trading_day=today,
                starting_capital=start_cap,
                risk_events=state.daily_risk_events.get(today, ()),
                rejected_trades=state.daily_rejections.get(today, ()),
            )
            os.makedirs(self.reports_dir, mode=0o700, exist_ok=True)
            report_path = os.path.join(self.reports_dir, f"daily_{today}.json")
            save_report_json(report, report_path)
            new_state = SchedulerState(
                last_cycle_slot=state.last_cycle_slot,
                last_daily_report_date=today,
                last_run_at=now_iso,
                daily_starting_capital=state.daily_starting_capital,
                daily_risk_events=state.daily_risk_events,
                daily_rejections=state.daily_rejections,
                cycle_count=state.cycle_count,
                error_count=state.error_count,
                last_error=state.last_error,
            )
            self.save_state(new_state)
            return SchedulerTickResult(
                timestamp=now_iso,
                session_state=session,
                executed=False,
                skipped_reason="Post-market; daily report generated.",
                daily_report=report,
            )

        # Market is OPEN
        current_slot = slot_key(ist_now, self.interval_minutes)
        if state.last_cycle_slot == current_slot:
            return SchedulerTickResult(
                timestamp=now_iso,
                session_state=session,
                executed=False,
                skipped_reason=f"Duplicate cycle prevented for slot {current_slot}.",
            )

        starting_caps = dict(state.daily_starting_capital)
        risk_events_map = dict(state.daily_risk_events)
        rejections_map = dict(state.daily_rejections)

        try:
            portfolio = self.autotrader.engine.get_portfolio()
            if today not in starting_caps:
                starting_caps[today] = str(portfolio.total_value())

            # Refresh held prices (allow_stale=True only for valuation if needed; trading still enforces strict freshness)
            held_prices = None
            if portfolio.holdings:
                quotes, _ = self.autotrader.market_data.get_batch_quotes(
                    sorted(portfolio.holdings.keys()), allow_stale=True
                )
                if quotes:
                    held_prices = {sym: q.price for sym, q in quotes.items()}

            risk_eval = self.daily_risk.evaluate(portfolio, prices=held_prices, now=ist_now)
            day_events = list(risk_events_map.get(today, ()))
            if risk_eval.status in (DailyRiskStatus.WARNING, DailyRiskStatus.CUTOFF):
                if risk_eval.warning_message and risk_eval.warning_message not in day_events:
                    day_events.append(risk_eval.warning_message)
            risk_events_map[today] = tuple(day_events)

            cycle_res = self.autotrader.run_cycle(allow_new_buys=risk_eval.allow_new_buys)

            day_rejections = list(rejections_map.get(today, ()))
            for rej in cycle_res.rejected_trades:
                day_rejections.append(f"{rej.symbol} {rej.action.value}: {rej.reason}")
            rejections_map[today] = tuple(day_rejections)

            new_state = SchedulerState(
                last_cycle_slot=current_slot,
                last_daily_report_date=state.last_daily_report_date,
                last_run_at=now_iso,
                daily_starting_capital=starting_caps,
                daily_risk_events=risk_events_map,
                daily_rejections=rejections_map,
                cycle_count=state.cycle_count + 1,
                error_count=state.error_count,
                last_error=None,
            )
            self.save_state(new_state)
            return SchedulerTickResult(
                timestamp=now_iso,
                session_state=session,
                executed=True,
                skipped_reason=None,
                cycle_result=cycle_res,
                risk_evaluation=risk_eval,
            )
        except Exception as exc:
            err_msg = f"{exc.__class__.__name__}: {exc}"
            new_state = SchedulerState(
                last_cycle_slot=state.last_cycle_slot,
                last_daily_report_date=state.last_daily_report_date,
                last_run_at=now_iso,
                daily_starting_capital=starting_caps,
                daily_risk_events=risk_events_map,
                daily_rejections=rejections_map,
                cycle_count=state.cycle_count,
                error_count=state.error_count + 1,
                last_error=err_msg,
            )
            self.save_state(new_state)
            return SchedulerTickResult(
                timestamp=now_iso,
                session_state=session,
                executed=False,
                skipped_reason=None,
                error=err_msg,
            )

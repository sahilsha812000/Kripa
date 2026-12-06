"""Atomic, lock-protected local persistence for Paper Trading state."""

import errno
import json
import os
import stat
import tempfile
import time
from decimal import Decimal

from kripa.paper_trading.contracts import (
    DEFAULT_INITIAL_CAPITAL,
    CorruptedStateError,
    Holding,
    OrderSide,
    PaperPortfolio,
    RiskConfig,
    TradeRecord,
)


SCHEMA_VERSION = 1
_LOCK_TIMEOUT_SECONDS = 2.0
_LOCK_RETRY_INTERVAL = 0.02


class _PaperStoreLock:
    """Exclusive advisory file lock protecting PaperTradingStore transactions."""

    def __init__(self, lock_path, timeout=_LOCK_TIMEOUT_SECONDS,
                 retry_interval=_LOCK_RETRY_INTERVAL):
        self._lock_path = lock_path
        self._timeout = timeout
        self._retry_interval = retry_interval
        self._fd = None

    def __enter__(self):
        try:
            import fcntl as _fcntl
        except ImportError:
            raise OSError(
                "Advisory file locking requires fcntl (POSIX/macOS); failing closed."
            )

        if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_NONBLOCK"):
            raise OSError(
                "O_NOFOLLOW and O_NONBLOCK are required for secure file locking."
            )

        directory = os.path.dirname(os.path.abspath(self._lock_path))
        os.makedirs(directory, mode=0o700, exist_ok=True)
        os.chmod(directory, 0o700)

        flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(self._lock_path, flags, 0o600)
        acquired = False
        try:
            os.fchmod(fd, 0o600)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise OSError(f"Lock path '{self._lock_path}' is not a regular file.")

            deadline = time.monotonic() + self._timeout
            while True:
                try:
                    _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                    self._fd = fd
                    acquired = True
                    return self
                except (BlockingIOError, OSError) as exc:
                    is_contention = isinstance(exc, BlockingIOError) or (
                        isinstance(exc, OSError)
                        and exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES)
                    )
                    if not is_contention:
                        raise
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"PaperTradingStore lock could not be acquired within {self._timeout:.1f}s."
                        )
                    time.sleep(self._retry_interval)
        finally:
            if not acquired:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def __exit__(self, exc_type, exc_val, exc_tb):
        fd = self._fd
        self._fd = None
        if fd is not None:
            try:
                import fcntl as _fcntl
                _fcntl.flock(fd, _fcntl.LOCK_UN)
            except OSError:
                pass
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass
        return False


class PaperTradingStore:
    """Persist PaperPortfolio under .kripa/paper_trading/ with atomic replacement."""

    def __init__(self, directory=None, lock_timeout=_LOCK_TIMEOUT_SECONDS,
                 lock_retry_interval=_LOCK_RETRY_INTERVAL):
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        self.directory = os.path.abspath(
            directory or os.path.join(project_root, ".kripa", "paper_trading")
        )
        self.portfolio_path = os.path.join(self.directory, "portfolio.json")
        self.audit_path = os.path.join(self.directory, "trades.jsonl")
        self.lock_path = os.path.join(self.directory, "portfolio.lock")
        self._lock_timeout = lock_timeout
        self._lock_retry_interval = lock_retry_interval

    def exists(self):
        return os.path.exists(self.portfolio_path)

    def load(self):
        """Load persisted PaperPortfolio, or return None if not yet initialized.

        Raises CorruptedStateError on malformed JSON, unsupported schema, or
        invalid financial fields. Never silently overwrites corrupted state.
        """
        if not os.path.exists(self.portfolio_path):
            return None
        flags = os.O_RDONLY | (getattr(os, "O_NOFOLLOW", 0))
        try:
            fd = os.open(self.portfolio_path, flags)
            with os.fdopen(fd, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            raise CorruptedStateError(
                f"Paper trading portfolio file could not be read safely: {exc.__class__.__name__}"
            ) from None
        return _deserialize_portfolio(payload)

    def save(self, portfolio):
        """Atomically write portfolio snapshot to portfolio.json with 0o600 permissions."""
        os.makedirs(self.directory, mode=0o700, exist_ok=True)
        os.chmod(self.directory, 0o700)
        payload = _serialize_portfolio(portfolio)
        serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.directory,
                prefix=".portfolio.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = tmp_file.name
                os.chmod(tmp_path, 0o600)
                tmp_file.write(serialized)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, self.portfolio_path)
            os.chmod(self.portfolio_path, 0o600)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def append_trade_audit(self, trade):
        """Append a single executed TradeRecord to trades.jsonl with 0o600 permissions."""
        os.makedirs(self.directory, mode=0o700, exist_ok=True)
        os.chmod(self.directory, 0o700)
        line = json.dumps(_serialize_trade(trade), sort_keys=True) + "\n"
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self.audit_path, flags, 0o600)
        try:
            os.fchmod(fd, 0o600)
            os.write(fd, line.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)

    def transaction(self, fn, default_initial_capital=DEFAULT_INITIAL_CAPITAL,
                    default_risk_config=None, now_iso=""):
        """Execute read-modify-write under an exclusive advisory file lock."""
        with _PaperStoreLock(
            self.lock_path,
            timeout=self._lock_timeout,
            retry_interval=self._lock_retry_interval,
        ):
            current = self.load()
            if current is None:
                current = PaperPortfolio(
                    initial_capital=default_initial_capital,
                    cash=default_initial_capital,
                    risk_config=default_risk_config or RiskConfig(),
                    created_at=now_iso,
                    updated_at=now_iso,
                )
            updated, new_trades, result = fn(current)
            if updated is not None:
                self.save(updated)
            for trade in new_trades:
                self.append_trade_audit(trade)
            return result


def _serialize_portfolio(portfolio):
    return {
        "schema_version": SCHEMA_VERSION,
        "initial_capital": str(portfolio.initial_capital),
        "cash": str(portfolio.cash),
        "realized_pnl": str(portfolio.realized_pnl),
        "daily_realized_pnl": {
            day: str(amount) for day, amount in sorted(portfolio.daily_realized_pnl.items())
        },
        "risk_config": {
            "max_position_allocation": str(portfolio.risk_config.max_position_allocation),
            "max_daily_loss": str(portfolio.risk_config.max_daily_loss),
        },
        "holdings": {
            sym: {
                "symbol": h.symbol,
                "quantity": h.quantity,
                "average_price": str(h.average_price),
                "stop_loss": str(h.stop_loss) if h.stop_loss is not None else None,
                "last_price": str(h.last_price) if h.last_price is not None else None,
                "updated_at": h.updated_at,
            }
            for sym, h in sorted(portfolio.holdings.items())
        },
        "trades": [_serialize_trade(t) for t in portfolio.trades],
        "created_at": portfolio.created_at,
        "updated_at": portfolio.updated_at,
    }


def _serialize_trade(trade):
    return {
        "trade_id": trade.trade_id,
        "timestamp": trade.timestamp,
        "symbol": trade.symbol,
        "side": trade.side.value,
        "quantity": trade.quantity,
        "price": str(trade.price),
        "total_value": str(trade.total_value),
        "realized_pnl": str(trade.realized_pnl),
        "trigger": trade.trigger,
        "stop_loss": str(trade.stop_loss) if trade.stop_loss is not None else None,
        "charges": str(trade.charges),
        "net_amount": str(trade.net_amount) if trade.net_amount is not None else None,
        "cash_after": str(trade.cash_after) if trade.cash_after is not None else None,
        "portfolio_value_after": (
            str(trade.portfolio_value_after) if trade.portfolio_value_after is not None else None
        ),
        "reason": trade.reason,
        "strategy": trade.strategy,
    }


def _deserialize_portfolio(payload):
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise CorruptedStateError("Paper trading portfolio has an unsupported schema version.")

    required = {
        "initial_capital", "cash", "realized_pnl", "daily_realized_pnl",
        "risk_config", "holdings", "trades",
    }
    if not required.issubset(payload.keys()):
        raise CorruptedStateError("Paper trading portfolio is missing required fields.")

    try:
        rc_raw = payload["risk_config"]
        if not isinstance(rc_raw, dict):
            raise CorruptedStateError("risk_config must be an object.")
        risk_config = RiskConfig(
            max_position_allocation=Decimal(str(rc_raw["max_position_allocation"])),
            max_daily_loss=Decimal(str(rc_raw["max_daily_loss"])),
        )

        holdings_raw = payload["holdings"]
        if not isinstance(holdings_raw, dict):
            raise CorruptedStateError("holdings must be an object.")
        holdings = {}
        for sym, h_raw in holdings_raw.items():
            if not isinstance(h_raw, dict):
                raise CorruptedStateError("Each holding must be an object.")
            holdings[sym] = Holding(
                symbol=h_raw["symbol"],
                quantity=h_raw["quantity"],
                average_price=Decimal(str(h_raw["average_price"])),
                stop_loss=Decimal(str(h_raw["stop_loss"])) if h_raw.get("stop_loss") is not None else None,
                last_price=Decimal(str(h_raw["last_price"])) if h_raw.get("last_price") is not None else None,
                updated_at=str(h_raw.get("updated_at", "")),
            )

        trades_raw = payload["trades"]
        if not isinstance(trades_raw, list):
            raise CorruptedStateError("trades must be a list.")
        trades = []
        for t_raw in trades_raw:
            if not isinstance(t_raw, dict):
                raise CorruptedStateError("Each trade record must be an object.")
            trades.append(
                TradeRecord(
                    trade_id=t_raw["trade_id"],
                    timestamp=t_raw["timestamp"],
                    symbol=t_raw["symbol"],
                    side=OrderSide(t_raw["side"]),
                    quantity=t_raw["quantity"],
                    price=Decimal(str(t_raw["price"])),
                    total_value=Decimal(str(t_raw["total_value"])),
                    realized_pnl=Decimal(str(t_raw["realized_pnl"])),
                    trigger=t_raw.get("trigger", "manual"),
                    stop_loss=Decimal(str(t_raw["stop_loss"])) if t_raw.get("stop_loss") is not None else None,
                    charges=Decimal(str(t_raw.get("charges", "0.00"))),
                    net_amount=Decimal(str(t_raw["net_amount"])) if t_raw.get("net_amount") is not None else None,
                    cash_after=Decimal(str(t_raw["cash_after"])) if t_raw.get("cash_after") is not None else None,
                    portfolio_value_after=(
                        Decimal(str(t_raw["portfolio_value_after"]))
                        if t_raw.get("portfolio_value_after") is not None
                        else None
                    ),
                    reason=str(t_raw.get("reason", "")),
                    strategy=str(t_raw.get("strategy", "manual")),
                )
            )

        daily_raw = payload["daily_realized_pnl"]
        if not isinstance(daily_raw, dict):
            raise CorruptedStateError("daily_realized_pnl must be an object.")
        daily = {day: Decimal(str(val)) for day, val in daily_raw.items()}

        return PaperPortfolio(
            initial_capital=Decimal(str(payload["initial_capital"])),
            cash=Decimal(str(payload["cash"])),
            holdings=holdings,
            realized_pnl=Decimal(str(payload["realized_pnl"])),
            daily_realized_pnl=daily,
            risk_config=risk_config,
            trades=tuple(trades),
            created_at=str(payload.get("created_at", "")),
            updated_at=str(payload.get("updated_at", "")),
        )
    except CorruptedStateError:
        raise
    except Exception as exc:
        raise CorruptedStateError(
            f"Paper trading portfolio data is corrupted: {exc.__class__.__name__}"
        ) from None

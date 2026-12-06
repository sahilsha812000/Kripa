"""Isolated, offline-first Paper Trading Engine for NSE simulation."""

from kripa.paper_trading.contracts import (
    DEFAULT_INITIAL_CAPITAL,
    CorruptedStateError,
    Holding,
    InsufficientFundsError,
    InsufficientHoldingsError,
    InvalidOrderError,
    OrderSide,
    PaperPortfolio,
    PaperTradingError,
    PortfolioValuation,
    RiskConfig,
    RiskLimitError,
    TradeRecord,
)
from kripa.paper_trading.autotrader import (
    AutoTradeCycleResult,
    AutoTrader,
    RejectedSignal,
)
from kripa.paper_trading.costs import (
    ZERO_COST_CONFIG,
    TransactionCostBreakdown,
    TransactionCostConfig,
    apply_slippage,
    calculate_transaction_costs,
)
from kripa.paper_trading.daily_risk import (
    DailyRiskConfig,
    DailyRiskEvaluation,
    DailyRiskMonitor,
    DailyRiskStatus,
)
from kripa.paper_trading.engine import PaperTradingEngine
from kripa.paper_trading.market_data import (
    LIQUID_NIFTY50_SYMBOLS,
    MarketDataEngine,
    MarketDataError,
    MarketDataHealth,
    MarketDataProvider,
    MarketQuote,
    PriceBar,
    RateLimitError,
    SimulatedMarketDataProvider,
    StaleMarketDataError,
    SymbolNotFoundError,
    YahooFinanceNSEProvider,
)
from kripa.paper_trading.reports import (
    DailyReport,
    ExperimentReport,
    StockPerformance,
    export_trades_csv,
    generate_daily_report,
    generate_experiment_report,
    save_report_json,
)
from kripa.paper_trading.risk import RiskManager
from kripa.paper_trading.scheduler import (
    PaperTradingScheduler,
    SchedulerState,
    SchedulerTickResult,
)
from kripa.paper_trading.session import (
    DEFAULT_NSE_HOLIDAYS,
    MarketSessionState,
    NSEMarketCalendar,
)
from kripa.paper_trading.store import PaperTradingStore
from kripa.paper_trading.strategy import (
    SignalAction,
    StrategyConfig,
    StrategyEngine,
    StrategySignal,
)

__all__ = [
    "DEFAULT_INITIAL_CAPITAL",
    "LIQUID_NIFTY50_SYMBOLS",
    "ZERO_COST_CONFIG",
    "AutoTradeCycleResult",
    "AutoTrader",
    "CorruptedStateError",
    "Holding",
    "InsufficientFundsError",
    "InsufficientHoldingsError",
    "InvalidOrderError",
    "MarketDataEngine",
    "MarketDataError",
    "MarketDataHealth",
    "MarketDataProvider",
    "MarketQuote",
    "OrderSide",
    "PaperPortfolio",
    "PaperTradingEngine",
    "PaperTradingError",
    "PaperTradingStore",
    "PortfolioValuation",
    "PriceBar",
    "RateLimitError",
    "RejectedSignal",
    "RiskConfig",
    "RiskLimitError",
    "RiskManager",
    "SignalAction",
    "SimulatedMarketDataProvider",
    "StaleMarketDataError",
    "StrategyConfig",
    "StrategyEngine",
    "StrategySignal",
    "SymbolNotFoundError",
    "TradeRecord",
    "TransactionCostBreakdown",
    "TransactionCostConfig",
    "YahooFinanceNSEProvider",
    "apply_slippage",
    "calculate_transaction_costs",
]

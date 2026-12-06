"""Command-line interface for the Kripa Paper Trading Engine."""

import argparse
import sys
from decimal import Decimal

from kripa.paper_trading.contracts import (
    InvalidOrderError,
    PaperTradingError,
    RiskConfig,
    quantize_money,
    validate_positive_price,
    validate_symbol,
)
from kripa.paper_trading.engine import PaperTradingEngine


class _CliArgumentError(Exception):
    """Raised when CLI arguments fail parsing or validation."""


class _RaisingArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that raises instead of calling sys.exit directly."""

    def error(self, message):
        raise _CliArgumentError(message)


def _format_inr(amount):
    val = quantize_money(amount)
    if val < Decimal("0"):
        return f"-₹{abs(val):,.2f}"
    return f"₹{val:,.2f}"


def _parse_price_assignments(items):
    prices = {}
    for raw in items or ():
        if "=" not in raw:
            raise _CliArgumentError(
                f"Invalid --price '{raw}'. Expected SYMBOL=PRICE (e.g. RELIANCE=1500)."
            )
        sym_raw, price_raw = raw.split("=", 1)
        try:
            sym = validate_symbol(sym_raw)
            prc = validate_positive_price(price_raw, f"price for {sym}")
        except InvalidOrderError as exc:
            raise _CliArgumentError(str(exc)) from None
        prices[sym] = prc
    return prices


def _parser():
    parser = _RaisingArgumentParser(
        prog="python -m kripa paper",
        description="Simulated NSE paper trading (no real broker, virtual INR only).",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    init_cmd = commands.add_parser(
        "init",
        help="Initialize a new virtual paper trading portfolio (does not overwrite existing).",
    )
    init_cmd.add_argument("--capital", default=None, help="Initial virtual capital in INR (default: 100000.00)")
    init_cmd.add_argument("--max-allocation", default=None, help="Max single-position allocation ratio in (0, 1] (default: 0.25)")
    init_cmd.add_argument("--max-daily-loss", default=None, help="Max daily realized loss in INR (default: 5000.00)")

    reset_cmd = commands.add_parser(
        "reset",
        help="Explicitly reset the paper trading portfolio and clear trade history.",
    )
    reset_cmd.add_argument(
        "--confirm",
        action="store_true",
        help="Required confirmation flag to destroy existing paper account data.",
    )
    reset_cmd.add_argument("--capital", default=None, help="Initial virtual capital in INR (default: 100000.00)")
    reset_cmd.add_argument("--max-allocation", default=None, help="Max single-position allocation ratio in (0, 1] (default: 0.25)")
    reset_cmd.add_argument("--max-daily-loss", default=None, help="Max daily realized loss in INR (default: 5000.00)")

    buy_cmd = commands.add_parser("buy", help="Place a simulated BUY order.")
    buy_cmd.add_argument("symbol", help="NSE stock symbol (e.g. RELIANCE)")
    buy_cmd.add_argument("quantity", type=int, help="Number of shares (positive integer)")
    buy_cmd.add_argument("--price", required=True, help="Simulated execution price in INR")
    buy_cmd.add_argument("--stop-loss", default=None, help="Optional stop-loss price in INR")

    sell_cmd = commands.add_parser("sell", help="Place a simulated SELL order.")
    sell_cmd.add_argument("symbol", help="NSE stock symbol (e.g. RELIANCE)")
    sell_cmd.add_argument("quantity", type=int, help="Number of shares to sell (positive integer)")
    sell_cmd.add_argument("--price", required=True, help="Simulated execution price in INR")

    status_cmd = commands.add_parser("status", help="Show portfolio cash, holdings, and P&L.")
    status_cmd.add_argument(
        "--price",
        action="append",
        default=[],
        dest="prices",
        help="Optional mark-to-market price override as SYMBOL=PRICE (repeatable)",
    )

    history_cmd = commands.add_parser("history", help="Show simulated trade history.")
    history_cmd.add_argument("--symbol", default=None, help="Optional symbol filter")

    check_cmd = commands.add_parser("check", help="Evaluate stop-loss triggers against prices.")
    check_cmd.add_argument(
        "--price",
        action="append",
        default=[],
        dest="prices",
        help="Market price as SYMBOL=PRICE (repeatable)",
    )

    quote_cmd = commands.add_parser("quote", help="Record/inspect a manual paper quote for a symbol.")
    quote_cmd.add_argument("symbol", help="NSE stock symbol (e.g. RELIANCE)")
    quote_cmd.add_argument("--price", required=True, help="Manually supplied price in INR")

    return parser


def _build_risk_config(args):
    kwargs = {}
    if getattr(args, "max_allocation", None) is not None:
        kwargs["max_position_allocation"] = args.max_allocation
    if getattr(args, "max_daily_loss", None) is not None:
        kwargs["max_daily_loss"] = args.max_daily_loss
    return RiskConfig(**kwargs) if kwargs else None


def _print_status(engine, prices, output):
    portfolio = engine.get_portfolio()
    valuation = engine.get_valuation(prices if prices else None)
    initialized = engine.store.exists()

    print("[PAPER TRADING] Portfolio Status" + ("" if initialized else " (not yet initialized)"), file=output)
    print(f"Initial Capital : {_format_inr(valuation.initial_capital)}", file=output)
    print(f"Available Cash  : {_format_inr(valuation.cash)}", file=output)
    print(f"Holdings Value  : {_format_inr(valuation.holdings_value)}", file=output)
    print(f"Portfolio Value : {_format_inr(valuation.total_value)}", file=output)
    print(f"Realized P&L    : {_format_inr(valuation.realized_pnl)}", file=output)
    print(f"Unrealized P&L  : {_format_inr(valuation.unrealized_pnl)}", file=output)
    print(f"Total P&L       : {_format_inr(valuation.total_pnl)}", file=output)
    print(
        f"Risk Limits     : max_allocation={portfolio.risk_config.max_position_allocation * 100:.0f}%, "
        f"max_daily_loss={_format_inr(portfolio.risk_config.max_daily_loss)}",
        file=output,
    )

    if not portfolio.holdings:
        print("Holdings        : None", file=output)
        return

    print("Holdings:", file=output)
    for sym in sorted(portfolio.holdings.keys()):
        holding = portfolio.holdings[sym]
        mark = holding.mark_price(prices.get(sym) if prices else None)
        mv = holding.market_value(mark)
        upnl = holding.unrealized_pnl(mark)
        sl_text = _format_inr(holding.stop_loss) if holding.stop_loss is not None else "none"
        print(
            f"  - {sym}: qty={holding.quantity}, avg={_format_inr(holding.average_price)}, "
            f"mark={_format_inr(mark)}, value={_format_inr(mv)}, "
            f"unrealized_pnl={_format_inr(upnl)}, stop_loss={sl_text}",
            file=output,
        )


def run_paper(arguments=None, engine=None, stdout=None, stderr=None):
    """Execute a `python -m kripa paper ...` CLI subcommand."""
    output = stdout or sys.stdout
    errors = stderr or sys.stderr
    parser = _parser()

    try:
        args = parser.parse_args(list(arguments or []))
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 0
    except _CliArgumentError as exc:
        print(f"Argument error: {exc}", file=errors)
        return 2

    eng = engine or PaperTradingEngine()

    try:
        if args.command == "init":
            if eng.store.exists():
                portfolio = eng.get_portfolio()
                print(
                    "[PAPER TRADING] Portfolio already exists and was NOT overwritten.",
                    file=output,
                )
                print(
                    f"Current Cash: {_format_inr(portfolio.cash)}, "
                    f"Open Positions: {len(portfolio.holdings)}, "
                    f"Trades: {len(portfolio.trades)}",
                    file=output,
                )
                print(
                    "To reset your paper account, run: python -m kripa paper reset --confirm",
                    file=output,
                )
                return 0

            risk_config = _build_risk_config(args)
            portfolio = eng.initialize(initial_capital=args.capital, risk_config=risk_config)
            print("[PAPER TRADING] Initialized virtual portfolio.", file=output)
            print(f"Starting Capital: {_format_inr(portfolio.initial_capital)}", file=output)
            print(f"Available Cash  : {_format_inr(portfolio.cash)}", file=output)
            return 0

        if args.command == "reset":
            if not args.confirm:
                print(
                    "Refusing to reset paper trading portfolio without --confirm. "
                    "Pass --confirm to permanently clear existing holdings and trade history.",
                    file=errors,
                )
                return 2
            risk_config = _build_risk_config(args)
            portfolio = eng.reset(initial_capital=args.capital, risk_config=risk_config)
            print("[PAPER TRADING] Portfolio reset.", file=output)
            print(f"Starting Capital: {_format_inr(portfolio.initial_capital)}", file=output)
            print(f"Available Cash  : {_format_inr(portfolio.cash)}", file=output)
            return 0

        if args.command == "buy":
            trade = eng.buy(
                args.symbol,
                args.quantity,
                args.price,
                stop_loss=args.stop_loss,
            )
            portfolio = eng.get_portfolio()
            print(
                f"[PAPER BUY] {trade.quantity} {trade.symbol} @ {_format_inr(trade.price)} "
                f"(Total: {_format_inr(trade.total_value)})",
                file=output,
            )
            if trade.stop_loss is not None:
                print(f"Stop-Loss       : {_format_inr(trade.stop_loss)}", file=output)
            print(f"Available Cash  : {_format_inr(portfolio.cash)}", file=output)
            return 0

        if args.command == "sell":
            trade = eng.sell(args.symbol, args.quantity, args.price)
            portfolio = eng.get_portfolio()
            print(
                f"[PAPER SELL] {trade.quantity} {trade.symbol} @ {_format_inr(trade.price)} "
                f"(Total: {_format_inr(trade.total_value)})",
                file=output,
            )
            print(f"Realized P&L    : {_format_inr(trade.realized_pnl)}", file=output)
            print(f"Available Cash  : {_format_inr(portfolio.cash)}", file=output)
            return 0

        if args.command == "status":
            prices = _parse_price_assignments(args.prices)
            _print_status(eng, prices, output)
            return 0

        if args.command == "history":
            trades = eng.get_trade_history(symbol=args.symbol)
            if not trades:
                print("[PAPER TRADING] No simulated trades recorded.", file=output)
                return 0
            print(f"[PAPER TRADING] Trade History ({len(trades)} trade(s)):", file=output)
            for t in trades:
                sl_part = f", stop_loss={_format_inr(t.stop_loss)}" if t.stop_loss is not None else ""
                pnl_part = f", realized_pnl={_format_inr(t.realized_pnl)}" if t.side.value == "SELL" else ""
                print(
                    f"  - {t.timestamp} | {t.side.value} {t.quantity} {t.symbol} @ {_format_inr(t.price)} "
                    f"(value={_format_inr(t.total_value)}{pnl_part}{sl_part}, trigger={t.trigger})",
                    file=output,
                )
            return 0

        if args.command == "check":
            prices = _parse_price_assignments(args.prices)
            portfolio = eng.get_portfolio()
            if not portfolio.holdings:
                print("[PAPER TRADING] No open holdings to check.", file=output)
                return 0
            if not prices:
                for sym, holding in portfolio.holdings.items():
                    if holding.last_price is not None:
                        prices[sym] = holding.last_price
            if not prices:
                print(
                    "[PAPER TRADING] No prices supplied. Pass --price SYMBOL=PRICE to evaluate stop-losses.",
                    file=output,
                )
                return 0
            triggered = eng.evaluate_stop_losses(prices)
            if not triggered:
                print("[PAPER TRADING] Stop-loss check complete: 0 triggers.", file=output)
                return 0
            print(
                f"[PAPER TRADING] Stop-loss triggered for {len(triggered)} position(s):",
                file=output,
            )
            for t in triggered:
                print(
                    f"  - [STOP-LOSS SELL] {t.quantity} {t.symbol} @ {_format_inr(t.price)} "
                    f"(realized_pnl={_format_inr(t.realized_pnl)})",
                    file=output,
                )
            return 0

        if args.command == "quote":
            sym = validate_symbol(args.symbol)
            prc = validate_positive_price(args.price, "price")
            portfolio = eng.update_prices({sym: prc})
            holding = portfolio.holdings.get(sym)
            print(f"[PAPER QUOTE] {sym}: {_format_inr(prc)} (manual)", file=output)
            if holding is not None:
                upnl = holding.unrealized_pnl(prc)
                print(
                    f"Holding         : qty={holding.quantity}, avg={_format_inr(holding.average_price)}, "
                    f"unrealized_pnl={_format_inr(upnl)}",
                    file=output,
                )
            else:
                print("Holding         : Not currently held", file=output)
            return 0

    except _CliArgumentError as exc:
        print(f"Argument error: {exc}", file=errors)
        return 2
    except (PaperTradingError, OSError, TimeoutError, ValueError) as exc:
        print(f"Paper trading error: {exc}", file=errors)
        return 1

    return 2

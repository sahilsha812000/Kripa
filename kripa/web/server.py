"""Flask + Werkzeug HTTP server for Kripa Stage D (Phase D1: Auth & Core Server)."""

import argparse
import os
import sys
from typing import Optional

from flask import Flask, g, jsonify, make_response, request, send_from_directory
from werkzeug.serving import make_server

from kripa.paper_trading.daily_risk import DailyRiskMonitor
from kripa.paper_trading.engine import PaperTradingEngine
from kripa.paper_trading.session import NSEMarketCalendar
from kripa.web.agent_ops import PendingToolRequestStore, RunIdempotencyStore
from kripa.web.auth import (
    CSRF_HEADER_NAME,
    SESSION_COOKIE_NAME,
    AuthConfigError,
    LoginRateLimiter,
    PasswordAuthenticator,
    SessionLimitError,
    SessionStore,
    WebAuthConfig,
)
from kripa.web.routes_agents import agents_bp
from kripa.web.routes_paper import paper_bp


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def validate_loopback_host(host: str) -> str:
    """Reject all non-loopback host addresses in Phase D1."""
    if not isinstance(host, str) or not host.strip():
        raise ValueError("Host must be a loopback address (127.0.0.1, ::1, or localhost).")
    normalized = host.strip().lower()
    if normalized not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"Non-loopback host '{host.strip()}' is not permitted in Phase D1; "
            "only loopback addresses (127.0.0.1, ::1, localhost) are allowed."
        )
    return host.strip()

_PUBLIC_ROUTES = frozenset({
    ("GET", "/"),
    ("GET", "/api/health"),
    ("POST", "/api/auth/login"),
})
_PUBLIC_STATIC_PREFIX = "/static/"
_STATE_CHANGING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


def create_app(
    auth_config: Optional[WebAuthConfig] = None,
    session_store: Optional[SessionStore] = None,
    rate_limiter: Optional[LoginRateLimiter] = None,
    paper_engine: Optional[PaperTradingEngine] = None,
    daily_risk_monitor: Optional[DailyRiskMonitor] = None,
    market_calendar: Optional[NSEMarketCalendar] = None,
    paper_scheduler=None,
    market_data_engine=None,
    paper_clock=None,
    agent_store=None,
    agent_registry=None,
    skill_manager=None,
    tool_registry=None,
    approval_repository=None,
    agent_runtime=None,
    pending_requests: Optional[PendingToolRequestStore] = None,
    idempotency_store: Optional[RunIdempotencyStore] = None,
) -> Flask:
    """Create the deny-by-default authenticated Flask application."""
    config = auth_config if auth_config is not None else WebAuthConfig.from_env()
    if not isinstance(config, WebAuthConfig):
        raise AuthConfigError("auth_config must be a WebAuthConfig instance.")

    sessions = session_store or SessionStore(ttl_seconds=config.session_ttl_seconds)
    limiter = rate_limiter or LoginRateLimiter()
    authenticator = PasswordAuthenticator(config)

    app = Flask("kripa.web", static_folder=_STATIC_DIR, static_url_path="/static")
    app.config["JSON_SORT_KEYS"] = True
    app.extensions["kripa_auth_config"] = config
    app.extensions["kripa_sessions"] = sessions
    app.extensions["kripa_rate_limiter"] = limiter
    app.extensions["kripa_paper_engine"] = paper_engine or PaperTradingEngine()
    app.extensions["kripa_daily_risk_monitor"] = daily_risk_monitor or DailyRiskMonitor(clock=paper_clock)
    app.extensions["kripa_market_calendar"] = market_calendar or NSEMarketCalendar()
    app.extensions["kripa_paper_scheduler"] = paper_scheduler
    app.extensions["kripa_market_data_engine"] = market_data_engine
    app.extensions["kripa_paper_clock"] = paper_clock
    app.extensions["kripa_agent_store"] = agent_store
    app.extensions["kripa_agent_registry"] = agent_registry
    app.extensions["kripa_skill_manager"] = skill_manager
    app.extensions["kripa_tool_registry"] = tool_registry
    app.extensions["kripa_approval_repository"] = approval_repository
    app.extensions["kripa_agent_runtime"] = agent_runtime
    app.extensions["kripa_pending_requests"] = pending_requests or PendingToolRequestStore()
    app.extensions["kripa_idempotency_store"] = idempotency_store or RunIdempotencyStore()
    app.register_blueprint(paper_bp)
    app.register_blueprint(agents_bp)

    @app.before_request
    def _enforce_auth_and_csrf():
        g.kripa_session = None
        if (request.method, request.path) in _PUBLIC_ROUTES:
            return None
        if request.method == "GET" and request.path.startswith(_PUBLIC_STATIC_PREFIX):
            return None

        session_id = request.cookies.get(SESSION_COOKIE_NAME)
        session = sessions.get_session(session_id)
        if session is None:
            return jsonify({"error": "authentication_required"}), 401

        if request.method in _STATE_CHANGING_METHODS:
            provided_csrf = request.headers.get(CSRF_HEADER_NAME)
            if not sessions.verify_csrf(session, provided_csrf):
                return jsonify({"error": "csrf_invalid"}), 403

        g.kripa_session = session
        return None

    @app.after_request
    def _add_security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self'; script-src 'self'; "
            "img-src 'self' data:; object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
        )
        return response

    @app.route("/", methods=["GET"])
    def dashboard_index():
        return send_from_directory(_STATIC_DIR, "index.html")

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok"}), 200

    @app.route("/api/auth/login", methods=["POST"])
    def login():
        client_ip = limiter.resolve_client_ip(request.remote_addr)
        allowed, retry_after = limiter.check_allowed(client_ip)
        if not allowed:
            resp = make_response(
                jsonify({"error": "rate_limited", "retry_after": retry_after}), 429
            )
            resp.headers["Retry-After"] = str(retry_after)
            return resp

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "invalid_request"}), 400

        username = payload.get("username")
        password = payload.get("password")
        if not isinstance(username, str) or not isinstance(password, str):
            return jsonify({"error": "invalid_request"}), 400

        if not authenticator.verify(username, password):
            still_allowed, retry_after = limiter.record_failure(client_ip)
            if not still_allowed:
                resp = make_response(
                    jsonify({"error": "rate_limited", "retry_after": retry_after}), 429
                )
                resp.headers["Retry-After"] = str(retry_after)
                return resp
            return jsonify({"error": "invalid_credentials"}), 401

        limiter.record_success(client_ip)
        try:
            session = sessions.create_session(config.username)
        except SessionLimitError:
            return jsonify({"error": "session_capacity_exceeded"}), 503
        resp = make_response(
            jsonify(
                {
                    "username": session.username,
                    "csrf_token": session.csrf_token,
                    "expires_in": config.session_ttl_seconds,
                }
            ),
            200,
        )
        resp.set_cookie(
            SESSION_COOKIE_NAME,
            value=session.session_id,
            max_age=config.session_ttl_seconds,
            httponly=True,
            samesite="Strict",
            secure=config.secure_cookies,
            path="/",
        )
        return resp

    @app.route("/api/auth/logout", methods=["POST"])
    def logout():
        session = g.kripa_session
        sessions.revoke_session(session.session_id)
        resp = make_response(jsonify({"status": "logged_out"}), 200)
        resp.delete_cookie(
            SESSION_COOKIE_NAME,
            path="/",
            httponly=True,
            samesite="Strict",
            secure=config.secure_cookies,
        )
        return resp

    @app.route("/api/auth/revoke-all", methods=["POST"])
    def revoke_all():
        session = g.kripa_session
        revoked = sessions.revoke_all_for_user(session.username)
        resp = make_response(jsonify({"revoked": revoked}), 200)
        resp.delete_cookie(
            SESSION_COOKIE_NAME,
            path="/",
            httponly=True,
            samesite="Strict",
            secure=config.secure_cookies,
        )
        return resp

    @app.route("/api/auth/me", methods=["GET"])
    def me():
        session = g.kripa_session
        return (
            jsonify({"username": session.username, "csrf_token": session.csrf_token}),
            200,
        )

    @app.route("/api/protected/ping", methods=["GET", "POST"])
    def protected_ping():
        session = g.kripa_session
        return jsonify({"status": "ok", "username": session.username}), 200

    @app.errorhandler(404)
    def _not_found(_err):
        return jsonify({"error": "not_found"}), 404

    @app.errorhandler(405)
    def _method_not_allowed(_err):
        return jsonify({"error": "method_not_allowed"}), 405

    @app.errorhandler(500)
    def _internal_error(_err):
        return jsonify({"error": "internal_error"}), 500

    return app


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    auth_config: Optional[WebAuthConfig] = None,
    session_store: Optional[SessionStore] = None,
    rate_limiter: Optional[LoginRateLimiter] = None,
    **app_kwargs,
):
    """Build a Werkzeug threaded WSGI server defaulting to 127.0.0.1:8080."""
    validated_host = validate_loopback_host(host)
    app = create_app(
        auth_config=auth_config,
        session_store=session_store,
        rate_limiter=rate_limiter,
        **app_kwargs,
    )
    return make_server(validated_host, int(port), app, threaded=True)


def run_web(arguments=None, stdout=None, stderr=None) -> int:
    """CLI entry point for `python -m kripa web`."""
    output = stdout or sys.stdout
    errors = stderr or sys.stderr
    parser = argparse.ArgumentParser(prog="python -m kripa web")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Loopback bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind port (default: 8080)")
    try:
        args = parser.parse_args(list(arguments or []))
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 0

    try:
        validated_host = validate_loopback_host(args.host)
    except ValueError as exc:
        print(f"Web host configuration error: {exc}", file=errors)
        return 2

    try:
        from dotenv import load_dotenv

        load_dotenv()
        server = create_server(host=validated_host, port=args.port)
    except AuthConfigError as exc:
        print(f"Web authentication configuration error: {exc}", file=errors)
        return 1
    except OSError as exc:
        print(f"Web server error: {exc}", file=errors)
        return 1

    print(
        f"Kripa web server listening on http://{validated_host}:{server.server_port} "
        "(Phase D1 auth-only)",
        file=output,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Kripa web server.", file=output)
        server.shutdown()
    return 0

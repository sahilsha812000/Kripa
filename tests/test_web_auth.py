"""Isolated unit & security tests for Stage D, Phase D1 (Web Auth & Server)."""

import io
import os
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

from argon2 import PasswordHasher

from kripa.app import main
from kripa.web import (
    CSRF_HEADER_NAME,
    DEFAULT_HOST,
    DEFAULT_PORT,
    SESSION_COOKIE_NAME,
    AuthConfigError,
    LoginRateLimiter,
    PasswordAuthenticator,
    SessionLimitError,
    SessionStore,
    WebAuthConfig,
    create_app,
    create_server,
    run_web,
)


class _MutableMonotonic:
    def __init__(self, value=1000.0):
        self.value = value

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class WebAuthTests(unittest.TestCase):
    def setUp(self):
        self.hasher = PasswordHasher()
        self.password = "Kripa-Strong-Test-Pass-2026!"
        self.pw_hash = self.hasher.hash(self.password)
        self.clock = _MutableMonotonic(1000.0)
        self.config = WebAuthConfig(
            username="nitin",
            password_hash=self.pw_hash,
            session_ttl_seconds=300,
            secure_cookies=False,
        )

    def test_password_hashing_and_config_fail_closed(self):
        # Missing username or password fails closed
        with self.assertRaises(AuthConfigError):
            WebAuthConfig.from_env({})
        with self.assertRaises(AuthConfigError):
            WebAuthConfig.from_env({"KRIPA_WEB_USERNAME": "nitin"})
        with self.assertRaises(AuthConfigError):
            WebAuthConfig.from_env({
                "KRIPA_WEB_USERNAME": "nitin",
                "KRIPA_WEB_PASSWORD_HASH": "not-argon2id",
            })

        # KRIPA_WEB_PASSWORD_HASH preferred over plaintext
        cfg_hash = WebAuthConfig.from_env({
            "KRIPA_WEB_USERNAME": "nitin",
            "KRIPA_WEB_PASSWORD_HASH": self.pw_hash,
            "KRIPA_WEB_PASSWORD": "ignored-plaintext",
        })
        auth = PasswordAuthenticator(cfg_hash)
        self.assertTrue(auth.verify("nitin", self.password))
        self.assertFalse(auth.verify("nitin", "ignored-plaintext"))
        self.assertFalse(auth.verify("other", self.password))

        # KRIPA_WEB_PASSWORD < 12 characters rejected
        with self.assertRaises(AuthConfigError):
            WebAuthConfig.from_env({
                "KRIPA_WEB_USERNAME": "nitin",
                "KRIPA_WEB_PASSWORD": "short-11-ch",
            })

        # KRIPA_WEB_PASSWORD >= 12 chars hashed immediately in memory
        cfg_plain = WebAuthConfig.from_env({
            "KRIPA_WEB_USERNAME": "nitin",
            "KRIPA_WEB_PASSWORD": "temp-password-123",
        })
        self.assertTrue(cfg_plain.password_hash.startswith("$argon2id$"))
        self.assertNotIn("temp-password-123", cfg_plain.password_hash)
        self.assertTrue(PasswordAuthenticator(cfg_plain).verify("nitin", "temp-password-123"))

        # TTL bounds fail closed
        for bad_ttl in ("59", "86401", "not-an-int"):
            with self.assertRaises(AuthConfigError):
                WebAuthConfig.from_env({
                    "KRIPA_WEB_USERNAME": "nitin",
                    "KRIPA_WEB_PASSWORD_HASH": self.pw_hash,
                    "KRIPA_WEB_SESSION_TTL_SECONDS": bad_ttl,
                })

    def test_repr_never_leaks_secrets(self):
        self.assertNotIn(self.pw_hash, repr(self.config))
        sessions = SessionStore(ttl_seconds=300, clock=self.clock)
        rec = sessions.create_session("nitin")
        self.assertNotIn(rec.session_id, repr(rec))
        self.assertNotIn(rec.csrf_token, repr(rec))

    def test_non_loopback_hosts_rejected_even_with_https_flag(self):
        https_cfg = WebAuthConfig(
            username="nitin",
            password_hash=self.pw_hash,
            secure_cookies=True,
        )
        for bad_host in ("0.0.0.0", "192.168.1.10", "example.com", ""):
            with self.assertRaises(ValueError):
                create_server(host=bad_host, port=8080, auth_config=https_cfg)

            with patch.dict(
                os.environ,
                {
                    "KRIPA_WEB_USERNAME": "nitin",
                    "KRIPA_WEB_PASSWORD_HASH": self.pw_hash,
                    "KRIPA_WEB_HTTPS": "true",
                },
                clear=True,
            ):
                err = io.StringIO()
                code = run_web(["--host", bad_host], stderr=err)
                self.assertEqual(code, 2)
                self.assertIn("loopback", err.getvalue().lower())

    def test_app_debug_disabled_and_security_headers_present(self):
        app = create_app(auth_config=self.config)
        self.assertFalse(app.debug)
        resp = app.test_client().get("/api/health")
        self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(resp.headers.get("Cache-Control"), "no-store")

    def test_session_creation_expiration_logout_and_revocation(self):
        sessions = SessionStore(ttl_seconds=300, clock=self.clock)
        app = create_app(auth_config=self.config, session_store=sessions)
        client = app.test_client()

        # Public health check minimal
        h = client.get("/api/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.get_json(), {"status": "ok"})

        # Protected routes deny by default
        self.assertEqual(client.get("/api/auth/me").status_code, 401)
        self.assertEqual(client.get("/api/protected/ping").status_code, 401)
        self.assertEqual(client.get("/api/nonexistent").status_code, 401)

        # Login succeeds and sets HttpOnly + SameSite=Strict cookie (no Secure over HTTP)
        login_resp = client.post(
            "/api/auth/login",
            json={"username": "nitin", "password": self.password},
        )
        self.assertEqual(login_resp.status_code, 200)
        body = login_resp.get_json()
        csrf = body["csrf_token"]
        self.assertEqual(body["username"], "nitin")

        set_cookie = login_resp.headers.get("Set-Cookie", "")
        self.assertIn(f"{SESSION_COOKIE_NAME}=", set_cookie)
        self.assertIn("HttpOnly", set_cookie)
        self.assertIn("SameSite=Strict", set_cookie)
        self.assertNotIn("Secure", set_cookie)

        # Authenticated GET succeeds
        me = client.get("/api/auth/me")
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.get_json()["username"], "nitin")

        # Expiration invalidates session
        self.clock.advance(301)
        self.assertEqual(client.get("/api/auth/me").status_code, 401)

        # Re-login and test logout revocation
        login2 = client.post(
            "/api/auth/login",
            json={"username": "nitin", "password": self.password},
        )
        csrf2 = login2.get_json()["csrf_token"]
        logout_resp = client.post("/api/auth/logout", headers={CSRF_HEADER_NAME: csrf2})
        self.assertEqual(logout_resp.status_code, 200)
        self.assertEqual(client.get("/api/auth/me").status_code, 401)

        # Revoke-all invalidates all sessions for user
        s1 = sessions.create_session("nitin")
        s2 = sessions.create_session("nitin")
        self.assertEqual(sessions.active_count(), 2)
        client.set_cookie(SESSION_COOKIE_NAME, s1.session_id)
        rev_resp = client.post("/api/auth/revoke-all", headers={CSRF_HEADER_NAME: s1.csrf_token})
        self.assertEqual(rev_resp.status_code, 200)
        self.assertEqual(rev_resp.get_json()["revoked"], 2)
        self.assertIsNone(sessions.get_session(s2.session_id))

    def test_csrf_validation_on_state_changing_requests(self):
        from flask import jsonify as _jsonify

        app = create_app(auth_config=self.config)

        @app.route("/api/protected/test-methods", methods=["PUT", "PATCH", "DELETE"])
        def _test_methods():
            return _jsonify({"ok": True}), 200

        client = app.test_client()
        login_resp = client.post(
            "/api/auth/login",
            json={"username": "nitin", "password": self.password},
        )
        csrf = login_resp.get_json()["csrf_token"]

        # Missing or wrong CSRF token -> 403
        self.assertEqual(client.post("/api/protected/ping").status_code, 403)
        self.assertEqual(
            client.post("/api/protected/ping", headers={CSRF_HEADER_NAME: "wrong"}).status_code,
            403,
        )
        self.assertEqual(client.post("/api/auth/logout").status_code, 403)

        # Valid CSRF token -> 200
        ok = client.post("/api/protected/ping", headers={CSRF_HEADER_NAME: csrf})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.get_json()["username"], "nitin")

        for method in ("put", "patch", "delete"):
            no_csrf = getattr(client, method)("/api/protected/test-methods")
            self.assertEqual(no_csrf.status_code, 403)
            bad_csrf = getattr(client, method)(
                "/api/protected/test-methods", headers={CSRF_HEADER_NAME: "wrong"}
            )
            self.assertEqual(bad_csrf.status_code, 403)
            good_csrf = getattr(client, method)(
                "/api/protected/test-methods", headers={CSRF_HEADER_NAME: csrf}
            )
            self.assertEqual(good_csrf.status_code, 200)

    def test_session_store_max_sessions_and_expiry_pruning(self):
        sessions = SessionStore(ttl_seconds=100, max_sessions=2, clock=self.clock)
        app = create_app(auth_config=self.config, session_store=sessions)
        client = app.test_client()

        s1 = sessions.create_session("nitin")
        s2 = sessions.create_session("nitin")
        self.assertEqual(sessions.active_count(), 2)

        # Store full of valid sessions rejects new creation without evicting s1/s2
        with self.assertRaises(SessionLimitError):
            sessions.create_session("nitin")
        self.assertIsNotNone(sessions.get_session(s1.session_id))
        self.assertIsNotNone(sessions.get_session(s2.session_id))

        # HTTP login returns 503 safely when session capacity reached
        resp = client.post(
            "/api/auth/login",
            json={"username": "nitin", "password": self.password},
        )
        self.assertEqual(resp.status_code, 503)

        # Advance past TTL -> expired sessions are pruned and new login succeeds
        self.clock.advance(101)
        resp_ok = client.post(
            "/api/auth/login",
            json={"username": "nitin", "password": self.password},
        )
        self.assertEqual(resp_ok.status_code, 200)

    def test_rate_limiter_prunes_stale_records_but_preserves_active_lockouts(self):
        limiter = LoginRateLimiter(
            max_attempts=2,
            window_seconds=60,
            lockout_seconds=120,
            max_tracked_ips=10,
            clock=self.clock,
        )
        # IP1 fails once (within window)
        limiter.record_failure("10.0.0.1")

        # Advance 70s -> IP1's failure is now stale, IP2 gets locked out
        self.clock.advance(70)
        limiter.record_failure("10.0.0.2")
        still_allowed, _ = limiter.record_failure("10.0.0.2")
        self.assertFalse(still_allowed)

        # Trigger prune via check_allowed on IP3 -> IP1 removed, IP2 active lockout preserved
        allowed_3, _ = limiter.check_allowed("10.0.0.3")
        self.assertTrue(allowed_3)
        self.assertNotIn("10.0.0.1", limiter._failures)
        allowed_2, _ = limiter.check_allowed("10.0.0.2")
        self.assertFalse(allowed_2)

        # max_tracked_ips cap fails closed for new unknown IPs
        tight_limiter = LoginRateLimiter(max_attempts=2, max_tracked_ips=1, clock=self.clock)
        tight_limiter.record_failure("10.0.0.10")
        allowed_new, _ = tight_limiter.check_allowed("10.0.0.11")
        self.assertFalse(allowed_new)

    def test_rate_limiting_forwarded_header_spoofing_and_fail_closed(self):
        limiter = LoginRateLimiter(max_attempts=3, window_seconds=300, lockout_seconds=120, clock=self.clock)
        app = create_app(auth_config=self.config, rate_limiter=limiter)
        client = app.test_client()

        # Attempt 3 failed logins while trying to spoof X-Forwarded-For / X-Real-IP
        for i in range(3):
            resp = client.post(
                "/api/auth/login",
                json={"username": "nitin", "password": "wrong"},
                headers={
                    "X-Forwarded-For": f"203.0.113.{i + 10}",
                    "X-Real-IP": f"198.51.100.{i + 10}",
                },
                environ_base={"REMOTE_ADDR": "127.0.0.1"},
            )
            expected = 401 if i < 2 else 429
            self.assertEqual(resp.status_code, expected)

        # Even valid password with spoofed X-Forwarded-For is blocked (429) for 127.0.0.1
        blocked = client.post(
            "/api/auth/login",
            json={"username": "nitin", "password": self.password},
            headers={"X-Forwarded-For": "1.2.3.4"},
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        )
        self.assertEqual(blocked.status_code, 429)
        self.assertIn("Retry-After", blocked.headers)

        # After lockout expires, valid login succeeds
        self.clock.advance(121)
        ok = client.post(
            "/api/auth/login",
            json={"username": "nitin", "password": self.password},
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        )
        self.assertEqual(ok.status_code, 200)

        # Limiter internal failure fails closed (never unrestricted)
        broken_limiter = LoginRateLimiter(clock=lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        allowed, _ = broken_limiter.check_allowed("127.0.0.1")
        self.assertFalse(allowed)

    def test_secure_cookie_flag_enabled_only_for_https(self):
        https_cfg = WebAuthConfig(
            username="nitin",
            password_hash=self.pw_hash,
            secure_cookies=True,
        )
        app = create_app(auth_config=https_cfg)
        client = app.test_client()
        resp = client.post(
            "/api/auth/login",
            json={"username": "nitin", "password": self.password},
        )
        self.assertEqual(resp.status_code, 200)
        set_cookie = resp.headers.get("Set-Cookie", "")
        self.assertIn("Secure", set_cookie)
        self.assertIn("HttpOnly", set_cookie)
        self.assertIn("SameSite=Strict", set_cookie)

    def test_restart_invalidates_sessions(self):
        app1 = create_app(auth_config=self.config)
        c1 = app1.test_client()
        login_resp = c1.post(
            "/api/auth/login",
            json={"username": "nitin", "password": self.password},
        )
        self.assertEqual(login_resp.status_code, 200)
        cookie_val = login_resp.headers["Set-Cookie"].split("=", 1)[1].split(";", 1)[0]

        # Simulate restart: fresh app & SessionStore
        app2 = create_app(auth_config=self.config)
        c2 = app2.test_client()
        c2.set_cookie(SESSION_COOKIE_NAME, cookie_val)
        self.assertEqual(c2.get("/api/auth/me").status_code, 401)

    def test_server_defaults_startup_and_cli_fail_closed(self):
        self.assertEqual(DEFAULT_HOST, "127.0.0.1")
        self.assertEqual(DEFAULT_PORT, 8080)

        # CLI fails closed when auth env vars are missing
        with patch.dict(os.environ, {}, clear=True):
            err = io.StringIO()
            code = run_web([], stderr=err)
            self.assertEqual(code, 1)
            self.assertIn("Web authentication configuration error", err.getvalue())

        # Verify create_server uses 127.0.0.1:8080 by default and threaded=True
        fake_server = unittest.mock.MagicMock()
        fake_server.server_port = 8080
        with patch("kripa.web.server.make_server", return_value=fake_server) as mock_make:
            srv = create_server(auth_config=self.config)
            self.assertIs(srv, fake_server)
            mock_make.assert_called_once()
            call_args = mock_make.call_args
            self.assertEqual(call_args[0][0], "127.0.0.1")
            self.assertEqual(call_args[0][1], 8080)
            self.assertTrue(call_args[1]["threaded"])

        # Verify run_web starts server with defaults when configured via env
        with patch.dict(
            os.environ,
            {"KRIPA_WEB_USERNAME": "nitin", "KRIPA_WEB_PASSWORD_HASH": self.pw_hash},
            clear=True,
        ), patch("kripa.web.server.make_server", return_value=fake_server) as mock_make:
            out = io.StringIO()
            code = run_web([], stdout=out)
            self.assertEqual(code, 0)
            self.assertIn("http://127.0.0.1:8080", out.getvalue())
            fake_server.serve_forever.assert_called_once()

    def test_app_main_usage_includes_web(self):
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = main(["unknown-cmd"])
        self.assertEqual(code, 2)
        self.assertIn("web", buf.getvalue())


if __name__ == "__main__":
    unittest.main()

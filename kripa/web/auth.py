"""Authentication, server-side sessions, CSRF protection, and login rate limiting."""

import hmac
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError


SESSION_COOKIE_NAME = "kripa_session"
CSRF_HEADER_NAME = "X-CSRF-Token"
DEFAULT_SESSION_TTL_SECONDS = 3600
DEFAULT_MAX_SESSIONS = 1000
DEFAULT_MAX_TRACKED_IPS = 10000
MIN_PASSWORD_LENGTH = 12


class AuthConfigError(ValueError):
    """Raised when required web authentication configuration is missing or invalid."""


class SessionLimitError(RuntimeError):
    """Raised when the server-side session store is at capacity with valid sessions."""


@dataclass(frozen=True)
class WebAuthConfig:
    """Validated authentication configuration; never stores plaintext passwords."""

    username: str
    password_hash: str = field(repr=False)
    session_ttl_seconds: int = DEFAULT_SESSION_TTL_SECONDS
    secure_cookies: bool = False

    def __post_init__(self):
        if not isinstance(self.username, str) or not self.username.strip():
            raise AuthConfigError("KRIPA_WEB_USERNAME must be a non-empty string.")
        if not isinstance(self.password_hash, str) or not self.password_hash.startswith("$argon2id$"):
            raise AuthConfigError(
                "KRIPA_WEB_PASSWORD_HASH must be a valid Argon2id hash."
            )
        if not isinstance(self.session_ttl_seconds, int) or self.session_ttl_seconds < 60 or self.session_ttl_seconds > 86400:
            raise AuthConfigError("KRIPA_WEB_SESSION_TTL_SECONDS must be between 60 and 86400.")
        object.__setattr__(self, "username", self.username.strip())

    @classmethod
    def from_env(cls, environ=None, hasher=None):
        """Load auth config from environment variables, failing closed if missing.

        Prefers KRIPA_WEB_PASSWORD_HASH. If KRIPA_WEB_PASSWORD is provided instead,
        it is hashed immediately in memory with Argon2id and never persisted or logged.
        """
        env = os.environ if environ is None else environ
        ph = hasher or PasswordHasher()

        username = (env.get("KRIPA_WEB_USERNAME") or "").strip()
        if not username:
            raise AuthConfigError(
                "Web authentication is not configured: KRIPA_WEB_USERNAME is required."
            )

        raw_hash = (env.get("KRIPA_WEB_PASSWORD_HASH") or "").strip()
        raw_password = env.get("KRIPA_WEB_PASSWORD")

        if raw_hash:
            if not raw_hash.startswith("$argon2id$"):
                raise AuthConfigError(
                    "KRIPA_WEB_PASSWORD_HASH must be a valid Argon2id hash."
                )
            try:
                # Validate hash format at startup without leaking details.
                ph.verify(raw_hash, "")
            except VerifyMismatchError:
                pass
            except InvalidHashError:
                raise AuthConfigError(
                    "KRIPA_WEB_PASSWORD_HASH is malformed."
                ) from None
            password_hash = raw_hash
        elif isinstance(raw_password, str) and raw_password.strip():
            if len(raw_password) < MIN_PASSWORD_LENGTH:
                raise AuthConfigError(
                    f"KRIPA_WEB_PASSWORD must be at least {MIN_PASSWORD_LENGTH} characters long."
                )
            password_hash = ph.hash(raw_password)
        else:
            raise AuthConfigError(
                "Web authentication is not configured: set KRIPA_WEB_PASSWORD_HASH "
                "(preferred) or KRIPA_WEB_PASSWORD."
            )

        ttl_raw = (env.get("KRIPA_WEB_SESSION_TTL_SECONDS") or "").strip()
        if ttl_raw:
            try:
                ttl = int(ttl_raw)
            except ValueError:
                raise AuthConfigError("KRIPA_WEB_SESSION_TTL_SECONDS must be an integer.") from None
        else:
            ttl = DEFAULT_SESSION_TTL_SECONDS

        https_raw = (env.get("KRIPA_WEB_HTTPS") or "").strip().lower()
        secure_cookies = https_raw in {"1", "true", "yes"}

        return cls(
            username=username,
            password_hash=password_hash,
            session_ttl_seconds=ttl,
            secure_cookies=secure_cookies,
        )


class PasswordAuthenticator:
    """Verify credentials against an Argon2id password hash."""

    def __init__(self, config: WebAuthConfig, hasher=None):
        self.config = config
        self._hasher = hasher or PasswordHasher()
        # Precomputed dummy hash for constant-work verification when username mismatches.
        self._dummy_hash = self._hasher.hash("kripa-dummy-timing-guard")

    def verify(self, username: str, password: str) -> bool:
        if not isinstance(username, str) or not isinstance(password, str):
            return False
        user_ok = hmac.compare_digest(username.strip(), self.config.username)
        target_hash = self.config.password_hash if user_ok else self._dummy_hash
        try:
            pass_ok = self._hasher.verify(target_hash, password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            pass_ok = False
        return bool(user_ok and pass_ok)


@dataclass(frozen=True)
class SessionRecord:
    """Server-side session state. Restarting the server invalidates all sessions."""

    session_id: str = field(repr=False)
    username: str
    csrf_token: str = field(repr=False)
    created_at: float
    expires_at: float


class SessionStore:
    """Thread-safe, in-memory server-side session store.

    Note: Because sessions are held strictly in memory, restarting Kripa
    immediately invalidates all active sessions.
    """

    def __init__(self, ttl_seconds: int = DEFAULT_SESSION_TTL_SECONDS,
                 max_sessions: int = DEFAULT_MAX_SESSIONS, clock=None):
        if int(max_sessions) < 1:
            raise ValueError("max_sessions must be at least 1.")
        self._ttl_seconds = int(ttl_seconds)
        self._max_sessions = int(max_sessions)
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._sessions: Dict[str, SessionRecord] = {}

    def create_session(self, username: str) -> SessionRecord:
        now = self._clock()
        session_id = secrets.token_urlsafe(32)
        csrf_token = secrets.token_urlsafe(32)
        record = SessionRecord(
            session_id=session_id,
            username=username,
            csrf_token=csrf_token,
            created_at=now,
            expires_at=now + self._ttl_seconds,
        )
        with self._lock:
            self._prune_locked(now)
            if len(self._sessions) >= self._max_sessions:
                raise SessionLimitError("Maximum active session capacity reached.")
            self._sessions[session_id] = record
        return record

    def get_session(self, session_id: Optional[str]) -> Optional[SessionRecord]:
        if not isinstance(session_id, str) or not session_id:
            return None
        now = self._clock()
        with self._lock:
            record = self._sessions.get(session_id)
            if record is None:
                return None
            if now >= record.expires_at:
                del self._sessions[session_id]
                return None
            return record

    def revoke_session(self, session_id: Optional[str]) -> bool:
        if not isinstance(session_id, str) or not session_id:
            return False
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def revoke_all_for_user(self, username: str) -> int:
        with self._lock:
            to_delete = [
                sid for sid, rec in self._sessions.items() if rec.username == username
            ]
            for sid in to_delete:
                del self._sessions[sid]
            return len(to_delete)

    def revoke_all(self) -> int:
        with self._lock:
            count = len(self._sessions)
            self._sessions.clear()
            return count

    def active_count(self) -> int:
        now = self._clock()
        with self._lock:
            self._prune_locked(now)
            return len(self._sessions)

    @staticmethod
    def verify_csrf(session: Optional[SessionRecord], provided_token: Optional[str]) -> bool:
        if session is None or not isinstance(provided_token, str) or not provided_token:
            return False
        return hmac.compare_digest(session.csrf_token, provided_token)

    def _prune_locked(self, now: float) -> None:
        expired = [sid for sid, rec in self._sessions.items() if now >= rec.expires_at]
        for sid in expired:
            del self._sessions[sid]


class LoginRateLimiter:
    """Per-client-IP sliding-window login rate limiter that fails closed on errors."""

    def __init__(self, max_attempts: int = 5, window_seconds: int = 300,
                 lockout_seconds: int = 300, max_tracked_ips: int = DEFAULT_MAX_TRACKED_IPS,
                 clock=None):
        self.max_attempts = int(max_attempts)
        self.window_seconds = int(window_seconds)
        self.lockout_seconds = int(lockout_seconds)
        self.max_tracked_ips = int(max_tracked_ips)
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._failures: Dict[str, List[float]] = {}
        self._locked_until: Dict[str, float] = {}

    @staticmethod
    def resolve_client_ip(remote_addr: Optional[str]) -> Optional[str]:
        """Use the server-provided remote_addr; never trust forwarded headers."""
        if not isinstance(remote_addr, str) or not remote_addr.strip():
            return None
        return remote_addr.strip()

    def _prune_locked(self, now: float) -> None:
        """Remove expired lockouts and stale failure records; never drop active lockouts."""
        expired_locks = [
            ip for ip, until in self._locked_until.items() if now >= until
        ]
        for ip in expired_locks:
            del self._locked_until[ip]

        cutoff = now - self.window_seconds
        stale_ips = []
        for ip, attempts in self._failures.items():
            recent = [t for t in attempts if t > cutoff]
            if recent:
                self._failures[ip] = recent
            elif ip not in self._locked_until:
                stale_ips.append(ip)
        for ip in stale_ips:
            del self._failures[ip]

    def check_allowed(self, client_ip: Optional[str]) -> Tuple[bool, int]:
        """Return (allowed, retry_after_seconds); fails closed on missing IP or errors."""
        try:
            if not client_ip:
                return False, self.lockout_seconds
            now = self._clock()
            with self._lock:
                self._prune_locked(now)
                locked_until = self._locked_until.get(client_ip)
                if locked_until is not None:
                    return False, max(1, int(locked_until - now))
                if (
                    client_ip not in self._failures
                    and len(self._failures) + len(self._locked_until) >= self.max_tracked_ips
                ):
                    return False, self.lockout_seconds
                return True, 0
        except Exception:
            # Fail closed: never allow unrestricted login if limiter errors.
            return False, self.lockout_seconds

    def record_failure(self, client_ip: Optional[str]) -> Tuple[bool, int]:
        """Record a failed login attempt; returns (still_allowed, retry_after_seconds)."""
        try:
            if not client_ip:
                return False, self.lockout_seconds
            now = self._clock()
            cutoff = now - self.window_seconds
            with self._lock:
                self._prune_locked(now)
                if (
                    client_ip not in self._failures
                    and client_ip not in self._locked_until
                    and len(self._failures) + len(self._locked_until) >= self.max_tracked_ips
                ):
                    return False, self.lockout_seconds
                attempts = [t for t in self._failures.get(client_ip, []) if t > cutoff]
                attempts.append(now)
                self._failures[client_ip] = attempts
                if len(attempts) >= self.max_attempts:
                    self._locked_until[client_ip] = now + self.lockout_seconds
                    return False, self.lockout_seconds
                return True, 0
        except Exception:
            return False, self.lockout_seconds

    def record_success(self, client_ip: Optional[str]) -> None:
        if not client_ip:
            return
        try:
            with self._lock:
                self._failures.pop(client_ip, None)
                self._locked_until.pop(client_ip, None)
        except Exception:
            pass

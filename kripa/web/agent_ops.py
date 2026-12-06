"""In-memory idempotency deduplication and pending ToolRequest stores for D2D-2."""

import hashlib
import re
import threading
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


_IDEMPOTENCY_KEY_RE = re.compile(r"^[A-Za-z0-9._-]{8,128}$")


class IdempotencyKeyError(ValueError):
    """Raised when an Idempotency-Key header is missing or malformed."""


class IdempotencyConflictError(ValueError):
    """Raised when an Idempotency-Key is reused with a different payload."""


class IdempotencyCapacityError(RuntimeError):
    """Raised when RunIdempotencyStore is full of active in-flight entries."""


class PendingRequestCapacityError(RuntimeError):
    """Raised when PendingToolRequestStore is at maximum capacity."""


def validate_idempotency_key(raw_key: Optional[str]) -> str:
    if not isinstance(raw_key, str) or not _IDEMPOTENCY_KEY_RE.match(raw_key.strip()):
        raise IdempotencyKeyError(
            "Idempotency-Key header must be 8-128 characters (A-Z, a-z, 0-9, ., _, -)."
        )
    return raw_key.strip()


def hash_value(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass
class _IdempotencyEntry:
    agent_id: str
    task_digest: str
    done: threading.Event
    payload: Optional[Dict[str, Any]] = None
    error: Optional[Exception] = None


class RunIdempotencyStore:
    """Thread-safe, process-lifetime idempotency store for POST /runs.

    Note: Held strictly in memory for the current process lifetime. Restarting
    Kripa clears this store; restart-safe deduplication is not claimed.
    """

    def __init__(self, max_entries: int = 1000):
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: Dict[Tuple[str, str], _IdempotencyEntry] = {}

    def begin(self, actor: str, raw_key: str, agent_id: str, task_digest: str) -> Tuple[bool, _IdempotencyEntry]:
        """Begin or join an idempotent run submission.

        Returns (is_owner, entry). If is_owner is False, caller should wait on
        entry.done and return entry.payload (or raise entry.error).
        """
        key_hash = hash_value(raw_key)
        lookup = (actor, key_hash)
        with self._lock:
            existing = self._entries.get(lookup)
            if existing is not None:
                if existing.agent_id != agent_id or existing.task_digest != task_digest:
                    raise IdempotencyConflictError(
                        "Idempotency-Key was already used for a different request."
                    )
                return False, existing

            if len(self._entries) >= self._max_entries:
                evict_key = next(
                    (k for k, v in self._entries.items() if v.done.is_set()),
                    None,
                )
                if evict_key is None:
                    raise IdempotencyCapacityError(
                        "Idempotency store is at capacity with active in-flight requests."
                    )
                del self._entries[evict_key]

            entry = _IdempotencyEntry(
                agent_id=agent_id,
                task_digest=task_digest,
                done=threading.Event(),
            )
            self._entries[lookup] = entry
            return True, entry

    def complete(self, actor: str, raw_key: str, payload: Dict[str, Any]) -> None:
        key_hash = hash_value(raw_key)
        with self._lock:
            entry = self._entries.get((actor, key_hash))
            if entry is not None:
                entry.payload = payload
                entry.done.set()

    def abort(self, actor: str, raw_key: str, error: Exception) -> None:
        """Remove failed attempt so transient errors don't permanently poison the key."""
        key_hash = hash_value(raw_key)
        with self._lock:
            entry = self._entries.pop((actor, key_hash), None)
            if entry is not None:
                entry.error = error
                entry.done.set()


class PendingToolRequestStore:
    """In-memory store for pending ToolRequests awaiting human approval.

    Strictly memory-only by Phase 6 design: raw ToolRequest arguments are
    never serialized to disk and never reconstructed after a server restart.
    """

    def __init__(self, max_entries: int = 500):
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._requests: Dict[Tuple[str, str], Any] = {}

    def put(self, run_id: str, approval_id: str, tool_request: Any) -> None:
        key = (run_id, approval_id)
        with self._lock:
            if key not in self._requests and len(self._requests) >= self._max_entries:
                raise PendingRequestCapacityError(
                    "Pending tool request store is at capacity."
                )
            self._requests[key] = tool_request

    def get(self, run_id: str, approval_id: str) -> Optional[Any]:
        with self._lock:
            return self._requests.get((run_id, approval_id))

    def pop(self, run_id: str, approval_id: str) -> Optional[Any]:
        with self._lock:
            return self._requests.pop((run_id, approval_id), None)

    def count(self) -> int:
        with self._lock:
            return len(self._requests)

"""Production controls for Day 63: API key identity, token-bucket rate limiting,
idempotency cache, concurrency backpressure, and a downstream circuit breaker.

Demo caller keys below are local placeholders for the simulated exercise only.
They are not real credentials and grant no access to any real system.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import dataclass, field
from typing import Any

# Local demo placeholders only (not real credentials).
DEMO_CALLER_KEYS: dict[str, str] = {
    "demo-key-ward-a": "ward_a_nurse_station",
    "demo-key-ward-b": "ward_b_nurse_station",
    "demo-key-pharmacy": "pharmacy_review_desk",
    "demo-key-rounds": "rounding_team_tablet",
    "demo-key-burst": "burst_load_client",
    "demo-key-faults": "fault_injection_client",
}


def identify_caller(api_key: str | None) -> str | None:
    if not api_key:
        return None
    return DEMO_CALLER_KEYS.get(api_key)


@dataclass
class TokenBucket:
    capacity: float
    refill_per_s: float
    tokens: float = field(init=False)
    updated: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        self.tokens = float(self.capacity)

    def _refill(self) -> None:
        now = time.monotonic()
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.refill_per_s)
        self.updated = now

    def try_take(self) -> tuple[bool, int, float]:
        """Return (allowed, remaining_tokens, retry_after_seconds)."""
        self._refill()
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True, int(self.tokens), 0.0
        retry = (1.0 - self.tokens) / self.refill_per_s
        return False, 0, retry

    @property
    def remaining(self) -> int:
        self._refill()
        return int(self.tokens)


class RateLimiter:
    """One token bucket per caller identity."""

    def __init__(self, capacity: int = 10, refill_per_s: float = 5.0) -> None:
        self.capacity = capacity
        self.refill_per_s = refill_per_s
        self.buckets: dict[str, TokenBucket] = {}

    def check(self, caller: str) -> tuple[bool, int, float]:
        bucket = self.buckets.setdefault(caller, TokenBucket(self.capacity, self.refill_per_s))
        return bucket.try_take()


def body_hash(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


class IdempotencyCache:
    """In-memory Idempotency-Key cache scoped per caller with TTL.

    Production note: use Redis/Snowflake-backed storage shared across replicas.
    """

    def __init__(self, ttl_s: float = 600.0) -> None:
        self.ttl_s = ttl_s
        self.entries: dict[tuple[str, str], dict[str, Any]] = {}
        self.waiters: dict[tuple[str, str], asyncio.Event] = {}

    def lookup(self, caller: str, key: str) -> dict[str, Any] | None:
        entry = self.entries.get((caller, key))
        if entry and time.monotonic() - entry["stored_at"] > self.ttl_s:
            self.entries.pop((caller, key), None)
            return None
        return entry

    def store(self, caller: str, key: str, req_hash: str, status: int, payload: dict[str, Any]) -> None:
        self.entries[(caller, key)] = {
            "hash": req_hash,
            "status": status,
            "payload": payload,
            "stored_at": time.monotonic(),
        }


class ConcurrencyGate:
    """Bounded in-flight agent executions; excess requests are shed with HTTP 503."""

    def __init__(self, limit: int = 6) -> None:
        self.limit = limit
        self.active = 0
        self.peak = 0
        self._lock = asyncio.Lock()

    async def try_acquire(self) -> bool:
        async with self._lock:
            if self.active >= self.limit:
                return False
            self.active += 1
            self.peak = max(self.peak, self.active)
            return True

    async def release(self) -> None:
        async with self._lock:
            self.active = max(0, self.active - 1)


class CircuitBreaker:
    """Per-tool breaker: opens after consecutive failures, half-opens after cooldown."""

    def __init__(self, failure_threshold: int = 3, cooldown_s: float = 2.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self.failures: dict[str, int] = {}
        self.opened_at: dict[str, float] = {}
        self.trips = 0

    def state(self, tool: str) -> str:
        if tool in self.opened_at:
            if time.monotonic() - self.opened_at[tool] >= self.cooldown_s:
                return "half_open"
            return "open"
        return "closed"

    def allow(self, tool: str) -> bool:
        return self.state(tool) != "open"

    def record_success(self, tool: str) -> None:
        self.failures[tool] = 0
        self.opened_at.pop(tool, None)

    def record_failure(self, tool: str) -> bool:
        self.failures[tool] = self.failures.get(tool, 0) + 1
        if self.failures[tool] >= self.failure_threshold and tool not in self.opened_at:
            self.opened_at[tool] = time.monotonic()
            self.trips += 1
            return True
        if tool in self.opened_at:
            self.opened_at[tool] = time.monotonic()
        return False

    def snapshot(self) -> dict[str, str]:
        tools = set(self.failures) | {"retrieve_discharge_note", "check_medication_safety"}
        return {t: self.state(t) for t in sorted(tools)}

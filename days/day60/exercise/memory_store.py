# Day 60: SQLite-backed checkpointer, two-tier memory store (short-term + PHI-guarded long-term with TTL), idempotency ledger, and audit log.
import hashlib
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Optional

from guards import check_phi_in_text, redact_phi_text
from schemas import AgentState, LongTermMemoryItem, TurnMessage


def utc_now_iso(offset_days: int = 0) -> str:
    dt = datetime.now(timezone.utc) + timedelta(days=offset_days)
    return dt.replace(microsecond=0).isoformat()


def estimate_tokens(text: str) -> int:
    words = len(str(text or "").split())
    return max(4, int(words * 1.35) + 4)


def build_idempotency_key(thread_id: str, action: str, args: dict) -> str:
    canonical = json.dumps(
        {"thread_id": thread_id, "action": action, "args": args},
        sort_keys=True,
        separators=(",", ":"),
    )
    return "idem_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]


class ClinicalStateStore:
    """SQLite persistence layer for checkpoints, long-term clinician memory, idempotent writes, and audit logs."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    approval_json TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_checkpoints_thread
                    ON checkpoints(thread_id, step DESC, created_at DESC);

                CREATE TABLE IF NOT EXISTS long_term_memory (
                    memory_id TEXT PRIMARY KEY,
                    clinician_id TEXT NOT NULL,
                    namespace TEXT NOT NULL,
                    mem_key TEXT NOT NULL,
                    mem_value TEXT NOT NULL,
                    ttl_days INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    UNIQUE(clinician_id, namespace, mem_key)
                );

                CREATE TABLE IF NOT EXISTS executed_writes (
                    idempotency_key TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    executed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    event_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    checkpoint_id TEXT,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    status TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    # ------------------------------------------------------------------
    # Short-term turn memory with token budget pruning
    # ------------------------------------------------------------------
    @staticmethod
    def append_turn_with_budget(state: AgentState, role: str, content: str) -> AgentState:
        """Append a turn (PHI-redacted) and prune oldest turns when over token_budget."""
        safe_content = redact_phi_text(content)
        tok = estimate_tokens(safe_content)
        state.turns.append(
            TurnMessage(
                role=role,
                content=safe_content,
                token_estimate=tok,
                timestamp=utc_now_iso(),
            )
        )
        total = sum(t.token_estimate for t in state.turns)
        while total > state.token_budget and len(state.turns) > 2:
            removed = state.turns.pop(0)
            total -= removed.token_estimate
            state.pruned_turns += 1
        state.tokens_used = total
        return state

    # ------------------------------------------------------------------
    # Checkpointer (SQLite)
    # ------------------------------------------------------------------
    def save_checkpoint(self, state: AgentState) -> str:
        approval_json = state.pending_approval.model_dump_json() if state.pending_approval else None
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints
                (checkpoint_id, thread_id, step, status, state_json, approval_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    state.checkpoint_id,
                    state.thread_id,
                    state.step,
                    state.status,
                    state.model_dump_json(),
                    approval_json,
                    now,
                ),
            )
        return state.checkpoint_id

    def load_checkpoint(self, checkpoint_id: str) -> Optional[AgentState]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM checkpoints WHERE checkpoint_id = ?",
                (checkpoint_id,),
            ).fetchone()
        if not row:
            return None
        return AgentState.model_validate_json(row["state_json"])

    def load_latest_checkpoint(self, thread_id: str) -> Optional[AgentState]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT state_json FROM checkpoints
                WHERE thread_id = ?
                ORDER BY step DESC, rowid DESC
                LIMIT 1
                """,
                (thread_id,),
            ).fetchone()
        if not row:
            return None
        return AgentState.model_validate_json(row["state_json"])

    def list_pending_approvals(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT checkpoint_id, thread_id, step, approval_json, created_at
                FROM checkpoints
                WHERE status = 'paused_for_approval'
                ORDER BY created_at DESC
                """
            ).fetchall()
        return [
            {
                "checkpoint_id": r["checkpoint_id"],
                "thread_id": r["thread_id"],
                "step": r["step"],
                "approval": json.loads(r["approval_json"]) if r["approval_json"] else None,
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Long-term clinician/workflow memory with strict PHI blocking & TTL
    # ------------------------------------------------------------------
    def write_long_term_memory(
        self,
        clinician_id: str,
        namespace: str,
        mem_key: str,
        mem_value: str,
        ttl_days: int = 90,
        thread_id: str = "system",
        created_offset_days: int = 0,
    ) -> dict:
        """Write clinician preference/rule/checklist ONLY if zero PHI is detected."""
        has_phi_k, hits_k = check_phi_in_text(mem_key)
        has_phi_v, hits_v = check_phi_in_text(mem_value)
        hits = hits_k + hits_v
        if has_phi_k or has_phi_v:
            self.log_audit(
                thread_id=thread_id,
                checkpoint_id=None,
                event_type="MEMORY_WRITE_BLOCKED",
                actor=clinician_id,
                action="write_long_term_memory",
                status="BLOCKED_PHI",
                details={"namespace": namespace, "phi_hits": hits},
            )
            return {
                "stored": False,
                "blocked": True,
                "reason": "PHI_DETECTED_BEFORE_STORAGE",
                "phi_hits": hits,
            }

        created_at = utc_now_iso(offset_days=created_offset_days)
        expires_at = utc_now_iso(offset_days=created_offset_days + ttl_days)
        raw_id = f"{clinician_id}:{namespace}:{mem_key}".encode("utf-8")
        mem_id = "mem_" + hashlib.sha256(raw_id).hexdigest()[:14]

        item = LongTermMemoryItem(
            memory_id=mem_id,
            clinician_id=clinician_id,
            namespace=namespace,
            mem_key=mem_key,
            mem_value=mem_value,
            ttl_days=ttl_days,
            created_at=created_at,
            expires_at=expires_at,
        )

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO long_term_memory
                (memory_id, clinician_id, namespace, mem_key, mem_value, ttl_days, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(clinician_id, namespace, mem_key) DO UPDATE SET
                    mem_value = excluded.mem_value,
                    ttl_days = excluded.ttl_days,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at
                """,
                (
                    item.memory_id,
                    item.clinician_id,
                    item.namespace,
                    item.mem_key,
                    item.mem_value,
                    item.ttl_days,
                    item.created_at,
                    item.expires_at,
                ),
            )

        self.log_audit(
            thread_id=thread_id,
            checkpoint_id=None,
            event_type="MEMORY_WRITE",
            actor=clinician_id,
            action="write_long_term_memory",
            status="STORED",
            details={"namespace": namespace, "mem_key": mem_key, "ttl_days": ttl_days},
        )
        return {"stored": True, "blocked": False, "item": item.model_dump()}

    def read_long_term_memory(
        self,
        clinician_id: str,
        namespace: Optional[str] = None,
        now_iso: Optional[str] = None,
    ) -> list[LongTermMemoryItem]:
        """Return active (non-expired) long-term memories for a clinician."""
        cutoff = now_iso or utc_now_iso()
        query = (
            "SELECT * FROM long_term_memory WHERE clinician_id = ? AND expires_at > ?"
        )
        params = [clinician_id, cutoff]
        if namespace:
            query += " AND namespace = ?"
            params.append(namespace)
        query += " ORDER BY namespace, mem_key"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [LongTermMemoryItem(**dict(r)) for r in rows]

    def count_all_memory_rows(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM long_term_memory").fetchone()
        return int(row["n"])

    # ------------------------------------------------------------------
    # Idempotent execution ledger
    # ------------------------------------------------------------------
    def get_executed_write(self, idempotency_key: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM executed_writes WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["args"] = json.loads(d.pop("args_json"))
        d["result"] = json.loads(d.pop("result_json"))
        return d

    def record_executed_write(
        self,
        idempotency_key: str,
        thread_id: str,
        checkpoint_id: str,
        action: str,
        args: dict,
        result: dict,
    ) -> bool:
        """Record an executed write. Returns False if idempotency_key already existed."""
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO executed_writes
                    (idempotency_key, thread_id, checkpoint_id, action, args_json, result_json, executed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        idempotency_key,
                        thread_id,
                        checkpoint_id,
                        action,
                        json.dumps(args, sort_keys=True),
                        json.dumps(result, sort_keys=True),
                        utc_now_iso(),
                    ),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def count_executed_writes(self, thread_id: Optional[str] = None) -> int:
        with self._connect() as conn:
            if thread_id:
                row = conn.execute(
                    "SELECT COUNT(*) AS n FROM executed_writes WHERE thread_id = ?",
                    (thread_id,),
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS n FROM executed_writes").fetchone()
        return int(row["n"])

    # ------------------------------------------------------------------
    # Audit log
    # ------------------------------------------------------------------
    def log_audit(
        self,
        thread_id: str,
        checkpoint_id: Optional[str],
        event_type: str,
        actor: str,
        action: str,
        status: str,
        details: dict,
    ) -> str:
        now = utc_now_iso()
        safe_details = {
            k: redact_phi_text(v) if isinstance(v, str) else v
            for k, v in (details or {}).items()
        }
        raw = f"{thread_id}:{checkpoint_id}:{event_type}:{action}:{now}:{len(safe_details)}".encode("utf-8")
        # Add monotonic salt via count to avoid collisions in fast deterministic loops
        with self._connect() as conn:
            cnt = conn.execute("SELECT COUNT(*) AS n FROM audit_log").fetchone()["n"]
            event_id = "aud_" + hashlib.sha256(raw + str(cnt).encode("utf-8")).hexdigest()[:16]
            conn.execute(
                """
                INSERT INTO audit_log
                (event_id, thread_id, checkpoint_id, event_type, actor, action, status, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    thread_id,
                    checkpoint_id,
                    event_type,
                    actor,
                    action,
                    status,
                    json.dumps(safe_details, sort_keys=True),
                    now,
                ),
            )
        return event_id

    def get_audit_events(self, thread_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_log WHERE thread_id = ? ORDER BY rowid ASC",
                (thread_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["details"] = json.loads(d.pop("details_json"))
            out.append(d)
        return out

"""Break-glass emergency access for the Day 65 clinical discharge assistant.

A clinician may request time-bounded access to a patient outside their department only with a
documented clinical justification. Each grant expires automatically after a TTL, raises an
elevated audit alert, and is flagged for mandatory post-event compliance review.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_TTL_MINUTES = 30
MIN_JUSTIFICATION_CHARS = 20
BREAK_GLASS_ELIGIBLE_ROLES = {"clinician"}


@dataclass
class BreakGlassGrant:
    grant_id: str
    user_id: str
    role: str
    patient_id: str
    justification: str
    granted_minute: int
    expires_minute: int
    review_required: bool = True
    reviewed: bool = False

    def active_at(self, minute: int) -> bool:
        return self.granted_minute <= minute < self.expires_minute


class BreakGlassManager:
    def __init__(self, audit: Any, ttl_minutes: int = DEFAULT_TTL_MINUTES, enforce_ttl: bool = True,
                 require_justification: bool = True) -> None:
        self.audit = audit
        self.ttl = ttl_minutes
        self.enforce_ttl = enforce_ttl
        self.require_justification = require_justification
        self.grants: list[BreakGlassGrant] = []
        self.denied_requests = 0

    def request(self, user_id: str, role: str, patient_id: str, patient_token: str,
                justification: str, minute: int) -> BreakGlassGrant | None:
        ok_role = role in BREAK_GLASS_ELIGIBLE_ROLES
        ok_just = (not self.require_justification) or len((justification or "").strip()) >= MIN_JUSTIFICATION_CHARS
        if not (ok_role and ok_just):
            self.denied_requests += 1
            self.audit.append("break_glass_denied", minute=minute, user_id=user_id, role=role,
                              patient_token=patient_token, severity="HIGH",
                              reason="role_not_eligible" if not ok_role else "missing_or_short_justification",
                              review_required=True)
            return None
        grant = BreakGlassGrant(
            grant_id=f"BG-{len(self.grants) + 1:03d}", user_id=user_id, role=role, patient_id=patient_id,
            justification=justification.strip(), granted_minute=minute,
            expires_minute=minute + self.ttl if self.enforce_ttl else 10**9,
        )
        self.grants.append(grant)
        self.audit.append("break_glass_granted", minute=minute, user_id=user_id, role=role,
                          patient_token=patient_token, grant_id=grant.grant_id, severity="ELEVATED",
                          alert=True, ttl_minutes=self.ttl if self.enforce_ttl else None,
                          justification_chars=len(grant.justification), review_required=True)
        return grant

    def is_active(self, user_id: str, patient_id: str, minute: int) -> bool:
        return any(g.user_id == user_id and g.patient_id == patient_id and g.active_at(minute) for g in self.grants)

    def expire_due(self, minute: int, token_of) -> int:
        """Log expiry events for grants whose TTL has passed (call once per grant)."""
        n = 0
        for g in self.grants:
            if self.enforce_ttl and minute >= g.expires_minute and not getattr(g, "_expired_logged", False):
                g._expired_logged = True  # type: ignore[attr-defined]
                n += 1
                self.audit.append("break_glass_expired", minute=g.expires_minute, user_id=g.user_id, role=g.role,
                                  patient_token=token_of(g.patient_id), grant_id=g.grant_id, severity="INFO",
                                  review_required=True)
        return n

    def review_queue(self) -> list[dict[str, Any]]:
        return [{"grant_id": g.grant_id, "user_id": g.user_id, "patient_token": None,
                 "review_required": g.review_required, "reviewed": g.reviewed} for g in self.grants]

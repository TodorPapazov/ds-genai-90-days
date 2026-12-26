"""Day 66: per-department (tenant) daily token and USD budget governor with chargeback.

- Soft alert at 80% of the daily budget: logged, traffic continues.
- Hard cap at 100%: non-critical queries degrade gracefully (serve a cached answer if one is
  available, otherwise a templated discharge-instruction fallback) instead of crashing.
- Red-flag queries are never degraded or downgraded: they use a small reserved safety margin
  (safety override) and are logged as safety_override_over_cap if the cap is already reached.
- Chargeback report attributes USD and tokens to each department.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

SOFT_ALERT_RATIO = 0.80
HARD_CAP_RATIO = 1.00


@dataclass
class TenantBudget:
    department: str
    usd_budget: float
    token_budget: int
    usd_spent: float = 0.0
    tokens_used: int = 0
    soft_alert_fired: bool = False
    queries: int = 0
    degraded: int = 0
    safety_overrides_over_cap: int = 0
    events: List[dict] = field(default_factory=list)

    @property
    def usd_utilization(self) -> float:
        return self.usd_spent / self.usd_budget if self.usd_budget else 0.0

    @property
    def token_utilization(self) -> float:
        return self.tokens_used / self.token_budget if self.token_budget else 0.0


class BudgetGovernor:
    def __init__(self, budgets: Dict[str, Dict[str, float]], soft_ratio: float = SOFT_ALERT_RATIO,
                 hard_ratio: float = HARD_CAP_RATIO, enforce: bool = True):
        self.tenants: Dict[str, TenantBudget] = {
            d: TenantBudget(d, float(b["usd"]), int(b["tokens"])) for d, b in budgets.items()
        }
        self.soft_ratio = soft_ratio
        self.hard_ratio = hard_ratio
        self.enforce = enforce
        self.alerts: List[dict] = []

    def tenant(self, department: str) -> TenantBudget:
        if department not in self.tenants:
            raise KeyError(f"unknown department {department}")
        return self.tenants[department]

    def status(self, department: str) -> str:
        t = self.tenant(department)
        u = max(t.usd_utilization, t.token_utilization)
        if u >= self.hard_ratio:
            return "hard_cap"
        if u >= self.soft_ratio:
            return "soft_alert"
        return "ok"

    def would_exceed_hard_cap(self, department: str, est_usd: float, est_tokens: int) -> bool:
        t = self.tenant(department)
        return (t.usd_spent + est_usd > t.usd_budget * self.hard_ratio) or \
               (t.tokens_used + est_tokens > t.token_budget * self.hard_ratio)

    def pre_check(self, department: str, est_usd: float, est_tokens: int, red_flag: bool, minute: int) -> str:
        """Return 'allow', 'degrade', or 'safety_override'."""
        if not self.enforce:
            return "allow"
        if self.would_exceed_hard_cap(department, est_usd, est_tokens) or self.status(department) == "hard_cap":
            if red_flag:
                self.tenant(department).safety_overrides_over_cap += 1
                self.alerts.append({"department": department, "minute": minute, "type": "safety_override_over_cap"})
                return "safety_override"
            return "degrade"
        return "allow"

    def record(self, department: str, usd: float, tokens: int, minute: int, degraded: bool = False) -> str:
        t = self.tenant(department)
        t.usd_spent += usd
        t.tokens_used += tokens
        t.queries += 1
        if degraded:
            t.degraded += 1
        st = self.status(department)
        if st in ("soft_alert", "hard_cap") and not t.soft_alert_fired:
            t.soft_alert_fired = True
            self.alerts.append({"department": department, "minute": minute, "type": "soft_alert_80pct",
                                "usd_utilization": round(t.usd_utilization, 4)})
        if st == "hard_cap" and not any(e["type"] == "hard_cap_reached" for e in t.events):
            t.events.append({"department": department, "minute": minute, "type": "hard_cap_reached"})
            self.alerts.append({"department": department, "minute": minute, "type": "hard_cap_reached"})
        return st

    def chargeback_report(self) -> List[dict]:
        total = sum(t.usd_spent for t in self.tenants.values())
        rows = []
        for d, t in self.tenants.items():
            rows.append({
                "department": d,
                "queries": t.queries,
                "usd_spent": round(t.usd_spent, 6),
                "usd_budget": t.usd_budget,
                "usd_utilization_pct": round(100 * t.usd_utilization, 2),
                "tokens_used": t.tokens_used,
                "token_budget": t.token_budget,
                "token_utilization_pct": round(100 * t.token_utilization, 2),
                "share_of_total_cost_pct": round(100 * t.usd_spent / total, 2) if total else 0.0,
                "soft_alert": t.soft_alert_fired,
                "hard_cap_exceeded": max(t.usd_utilization, t.token_utilization) > self.hard_ratio,
                "degraded_queries": t.degraded,
                "safety_overrides_over_cap": t.safety_overrides_over_cap,
                "status": self.status(d),
            })
        return rows

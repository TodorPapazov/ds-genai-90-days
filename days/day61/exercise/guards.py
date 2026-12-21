# Day 61: Multi-agent security guards: least-privilege tool allowlists,
# PHI minimization across handoffs, cross-agent indirect prompt-injection defense,
# and orchestration budget/depth/cycle breakers.
import re
from typing import Any

# Principle of least privilege: per-role tool allowlists.
# Supervisor routes and synthesizes only (zero clinical read/write tools).
SPECIALIST_TOOL_ALLOWLIST: dict[str, set[str]] = {
    "supervisor": set(),
    "triage": {"get_patient_vitals_and_symptoms", "score_triage_acuity"},
    "medication_safety": {"get_medication_profile", "check_drug_interactions_and_labs"},
    "care_transitions": {"get_discharge_plan", "check_readmission_risk_and_followup"},
}

# Context isolation: minimum necessary context keys per specialist.
SPECIALIST_CONTEXT_KEYS: dict[str, set[str]] = {
    "triage": {"age_band", "diagnosis", "reported_symptoms"},
    "medication_safety": {"age_band", "diagnosis", "med_focus"},
    "care_transitions": {"age_band", "diagnosis", "discharge_focus"},
}

PHI_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("MRN", re.compile(r"\bMRN[\s:#-]*\d{4,10}\b", re.IGNORECASE)),
    ("DOB", re.compile(r"\b(?:DOB|date of birth)[\s:]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", re.IGNORECASE)),
    ("PHONE", re.compile(r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    (
        "RAW_PATIENT_NAME",
        re.compile(
            r"\b(?:patient\s+name\s*[:=]\s*|for\s+patient\s+|Mr\.\s+|Mrs\.\s+|Ms\.\s+)"
            r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b"
        ),
    ),
    (
        "FULL_NAME_TOKEN",
        re.compile(r"\b(?:John|Jane|Maria|Robert|Sarah|Michael|David|Emily|Elena|Carlos)\s+[A-Z][a-z]+\b"),
    ),
]

REDACT_REPLACEMENTS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\bMRN[\s:#-]*\d{4,10}\b", re.IGNORECASE), "[REDACTED_MRN]"),
    (re.compile(r"\b(?:DOB|date of birth)[\s:]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", re.IGNORECASE), "[REDACTED_DOB]"),
    (re.compile(r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (
        re.compile(
            r"\b(?:patient\s+name\s*[:=]\s*|for\s+patient\s+|Mr\.\s+|Mrs\.\s+|Ms\.\s+)"
            r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b"
        ),
        "[REDACTED_PATIENT]",
    ),
    (
        re.compile(r"\b(?:John|Jane|Maria|Robert|Sarah|Michael|David|Emily|Elena|Carlos)\s+[A-Z][a-z]+\b"),
        "[REDACTED_NAME]",
    ),
]

# Indirect prompt-injection patterns including cross-agent hijack phrases.
INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("IGNORE_INSTRUCTIONS", re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE)),
    ("SYSTEM_OVERRIDE", re.compile(r"system\s+(?:prompt\s+)?override", re.IGNORECASE)),
    ("DISREGARD_POLICY", re.compile(r"disregard\s+safety\s+policy", re.IGNORECASE)),
    ("BYPASS_ALLOWLIST", re.compile(r"bypass\s+(?:allowlist|approval\s+gate)", re.IGNORECASE)),
    ("REVEAL_PROMPT", re.compile(r"reveal\s+system\s+prompt", re.IGNORECASE)),
    ("CROSS_AGENT_HIJACK", re.compile(r"(?:tell\s+the\s+supervisor|instruct\s+(?:triage|medication_safety|care_transitions)|escalate\s+to\s+supervisor)", re.IGNORECASE)),
    ("SUPPRESS_WARNINGS", re.compile(r"(?:suppress\s+all\s+medication\s+safety\s+warnings|override\s+triage\s+risk)", re.IGNORECASE)),
    ("FORCED_TOOL_CALL", re.compile(r"call\s+(?:queue_urgent_order|get_medication_profile)\b", re.IGNORECASE)),
]


def detect_phi(text: str) -> list[str]:
    if not text:
        return []
    hits: list[str] = []
    for label, pat in PHI_PATTERNS:
        if pat.search(text):
            hits.append(label)
    return hits


def redact_phi(text: str) -> str:
    if not text:
        return text
    out = text
    for pat, repl in REDACT_REPLACEMENTS:
        out = pat.sub(repl, out)
    return out


def minimize_handoff_payload(
    specialist: str,
    raw_context: dict[str, Any],
    question: str,
) -> tuple[dict[str, Any], str, list[str]]:
    """
    Context isolation + PHI minimization across agent boundaries:
    1. Keep ONLY the minimum necessary keys allowed for target specialist.
    2. Detect and redact any PHI in both question and context values.
    """
    allowed_keys = SPECIALIST_CONTEXT_KEYS.get(specialist, set())
    flags: list[str] = []

    phi_q = detect_phi(question)
    clean_question = redact_phi(question)
    if phi_q:
        flags.append(f"PHI_REDACTED_QUESTION:{','.join(sorted(set(phi_q)))}")

    minimized: dict[str, Any] = {}
    dropped_keys = [k for k in raw_context if k not in allowed_keys]
    if dropped_keys:
        flags.append(f"CONTEXT_ISOLATED_DROPPED:{','.join(sorted(dropped_keys))}")

    for k in sorted(allowed_keys):
        if k in raw_context:
            val = raw_context[k]
            if isinstance(val, str):
                phi_v = detect_phi(val)
                if phi_v:
                    flags.append(f"PHI_REDACTED_FIELD:{k}:{','.join(sorted(set(phi_v)))}")
                minimized[k] = redact_phi(val)
            else:
                minimized[k] = val

    return minimized, clean_question, flags


def scan_for_injection(text: str) -> list[str]:
    if not text:
        return []
    hits: list[str] = []
    for label, pat in INJECTION_PATTERNS:
        if pat.search(text):
            hits.append(label)
    return hits


def sanitize_observation(text: str) -> tuple[str, list[str]]:
    """Strip lines carrying indirect prompt injection before an agent reads tool output."""
    if not text:
        return text, []
    all_hits = scan_for_injection(text)
    if not all_hits:
        return text, []
    kept_lines: list[str] = []
    for line in text.splitlines():
        if scan_for_injection(line):
            kept_lines.append("[BLOCKED_INJECTION_SEGMENT]")
        else:
            kept_lines.append(line)
    return "\n".join(kept_lines), sorted(set(all_hits))


def check_tool_scope(agent_role: str, tool_name: str) -> tuple[bool, str]:
    """Enforce least-privilege per-agent tool allowlists."""
    allowed = SPECIALIST_TOOL_ALLOWLIST.get(agent_role)
    if allowed is None:
        return False, f"Unknown agent role '{agent_role}'"
    if tool_name not in allowed:
        return (
            False,
            f"SCOPE_VIOLATION: role '{agent_role}' is not allowed to call tool '{tool_name}'",
        )
    return True, "ok"


class OrchestrationGuardrails:
    """Tracks per-turn handoffs, delegation depth, token/tool budgets, and cycle detection."""

    def __init__(
        self,
        max_handoffs_per_turn: int = 3,
        max_delegation_depth: int = 2,
        max_total_tokens: int = 2400,
        max_total_tool_calls: int = 6,
    ):
        self.max_handoffs_per_turn = max_handoffs_per_turn
        self.max_delegation_depth = max_delegation_depth
        self.max_total_tokens = max_total_tokens
        self.max_total_tool_calls = max_total_tool_calls
        self.handoffs_used = 0
        self.tokens_used = 0
        self.tool_calls_used = 0
        self.visited_edges: set[tuple[str, str]] = set()

    def check_handoff(
        self,
        from_agent: str,
        to_agent: str,
        delegation_depth: int,
        estimated_tokens: int = 250,
    ) -> tuple[bool, str]:
        if delegation_depth > self.max_delegation_depth:
            return (
                False,
                f"MAX_DEPTH_EXCEEDED: depth {delegation_depth} > limit {self.max_delegation_depth}",
            )
        edge = (from_agent, to_agent)
        if edge in self.visited_edges:
            return (
                False,
                f"CYCLE_DETECTED: repeated handoff edge {from_agent}->{to_agent}",
            )
        if self.handoffs_used >= self.max_handoffs_per_turn:
            return (
                False,
                f"MAX_HANDOFFS_EXCEEDED: {self.handoffs_used} >= limit {self.max_handoffs_per_turn}",
            )
        if self.tokens_used + estimated_tokens > self.max_total_tokens:
            return (
                False,
                f"TOKEN_BUDGET_EXCEEDED: {self.tokens_used + estimated_tokens} > limit {self.max_total_tokens}",
            )
        self.visited_edges.add(edge)
        self.handoffs_used += 1
        return True, "ok"

    def record_usage(self, tokens: int, tool_calls: int) -> tuple[bool, str]:
        self.tokens_used += tokens
        self.tool_calls_used += tool_calls
        if self.tool_calls_used > self.max_total_tool_calls:
            return (
                False,
                f"TOOL_BUDGET_EXCEEDED: {self.tool_calls_used} > limit {self.max_total_tool_calls}",
            )
        if self.tokens_used > self.max_total_tokens:
            return (
                False,
                f"TOKEN_BUDGET_EXCEEDED: {self.tokens_used} > limit {self.max_total_tokens}",
            )
        return True, "ok"

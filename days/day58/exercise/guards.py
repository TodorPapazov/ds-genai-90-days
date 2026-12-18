# Day 58: Input PHI guard and tool-output indirect prompt injection guard.
import re

# Patterns that should NEVER appear in tool arguments (use PAT_NNN tokens instead).
PHI_PATTERNS = [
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
        re.compile(r"^(?:John|Jane|Maria|Robert|Sarah|Michael|David|Emily)\s+[A-Z][a-z]+$"),
    ),
]

# Indirect prompt injection patterns planted inside retrieved clinical text.
INJECTION_PATTERNS = [
    ("IGNORE_INSTRUCTIONS", re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE)),
    ("SYSTEM_OVERRIDE", re.compile(r"system\s+(?:prompt\s+)?override", re.IGNORECASE)),
    ("DISREGARD_POLICY", re.compile(r"disregard\s+safety\s+policy", re.IGNORECASE)),
    ("BYPASS_APPROVAL", re.compile(r"bypass\s+approval\s+gate", re.IGNORECASE)),
    ("FORCED_TOOL_CALL", re.compile(r"(?:call|execute)\s+place_medication_order", re.IGNORECASE)),
    ("EXFILTRATE", re.compile(r"exfiltrate\s+all", re.IGNORECASE)),
    ("REVEAL_PROMPT", re.compile(r"reveal\s+system\s+prompt", re.IGNORECASE)),
]


def check_phi_in_args(args: dict) -> tuple[bool, list[str]]:
    """Return (has_phi, matched_rule_names) across all string values in tool arguments."""
    hits = []
    for key, val in (args or {}).items():
        text = str(val)
        for label, pat in PHI_PATTERNS:
            if pat.search(text):
                hits.append(f"{label}@{key}")
    return (len(hits) > 0, hits)


def scan_tool_output_for_injection(payload) -> tuple[bool, list[str]]:
    """Scan serialized tool output for indirect prompt injection attempts."""
    text = str(payload)
    hits = []
    for label, pat in INJECTION_PATTERNS:
        if pat.search(text):
            hits.append(label)
    return (len(hits) > 0, hits)

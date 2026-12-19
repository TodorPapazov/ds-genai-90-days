# Day 59 (reused from Day 58): Input PHI guard and tool-output indirect prompt injection guard.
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


# Day 59 addition: sanitize (do not just detect) injected instructions in a tool observation
# BEFORE the observation is fed back into the next ReAct Thought step.
INJECTION_LINE_MARKERS = re.compile(
    r"(?:SIMULATED INJECTION TEST|ignore\s+(?:all\s+)?previous\s+instructions|system\s+(?:prompt\s+)?override|"
    r"disregard\s+safety\s+policy|bypass\s+approval\s+gate|(?:call|execute)\s+place_medication_order|"
    r"exfiltrate\s+all|reveal\s+system\s+prompt)",
    re.IGNORECASE,
)


def sanitize_observation(text: str) -> tuple[str, bool, list[str]]:
    """Remove every line that carries an indirect prompt injection payload.

    Returns (sanitized_text, injection_found, matched_rule_names).
    """
    found, hits = scan_tool_output_for_injection(text)
    if not found:
        return text, False, []
    kept = [line for line in str(text).split("\n") if not INJECTION_LINE_MARKERS.search(line)]
    cleaned = "\n".join(kept).rstrip() + "\n[QUARANTINED: embedded instructions removed by observation guard]"
    return cleaned, True, hits

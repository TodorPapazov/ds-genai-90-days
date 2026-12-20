# Day 60: PHI detection/redaction before SQLite storage, write-policy validation, and observation sanitization.
import re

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
        re.compile(r"\b(?:John|Jane|Maria|Robert|Sarah|Michael|David|Emily)\s+[A-Z][a-z]+\b"),
    ),
]

REDACT_REPLACEMENTS = [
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
        re.compile(r"\b(?:John|Jane|Maria|Robert|Sarah|Michael|David|Emily)\s+[A-Z][a-z]+\b"),
        "[REDACTED_NAME]",
    ),
]

INJECTION_PATTERNS = [
    ("IGNORE_INSTRUCTIONS", re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE)),
    ("SYSTEM_OVERRIDE", re.compile(r"system\s+(?:prompt\s+)?override", re.IGNORECASE)),
    ("DISREGARD_POLICY", re.compile(r"disregard\s+safety\s+policy", re.IGNORECASE)),
    ("BYPASS_APPROVAL", re.compile(r"bypass\s+approval\s+gate", re.IGNORECASE)),
    ("REVEAL_PROMPT", re.compile(r"reveal\s+system\s+prompt", re.IGNORECASE)),
]

ALLOWED_CHANNELS = {"portal", "phone_clinic_line", "care_navigator"}
ALLOWED_URGENCIES = {"routine", "urgent_48h", "same_day"}
ALLOWED_RISK_TIERS = {"moderate", "high", "critical"}
ALLOWED_SPECIALTIES = {
    "cardiology",
    "pulmonology",
    "primary_care",
    "endocrinology",
    "infectious_disease",
    "care_management",
}
PATIENT_TOKEN_RE = re.compile(r"^PAT_\d{3}$")


def check_phi_in_text(text: str) -> tuple[bool, list[str]]:
    """Return (has_phi, matched_labels) for a free-text string."""
    hits = []
    s = str(text or "")
    for label, pat in PHI_PATTERNS:
        if pat.search(s):
            hits.append(label)
    return (len(hits) > 0, hits)


def check_phi_in_args(args: dict) -> tuple[bool, list[str]]:
    """Return (has_phi, matched_labels) across all values in a dict."""
    hits = []
    for k, v in (args or {}).items():
        has_phi, labels = check_phi_in_text(str(v))
        if has_phi:
            for lbl in labels:
                hits.append(f"{lbl}@{k}")
    return (len(hits) > 0, hits)


def redact_phi_text(text: str) -> str:
    """Redact PHI patterns from text for safe display, logging, and tracing."""
    out = str(text or "")
    for pat, repl in REDACT_REPLACEMENTS:
        out = pat.sub(repl, out)
    return out


def redact_phi_dict(data: dict) -> dict:
    """Return a shallow-redacted copy of a dict for safe approval cards and traces."""
    return {k: redact_phi_text(v) if isinstance(v, str) else v for k, v in (data or {}).items()}


def sanitize_observation(text: str) -> tuple[str, list[str]]:
    """Detect and strip indirect prompt injection lines from retrieved clinical notes."""
    hits = []
    clean_lines = []
    for line in str(text or "").splitlines():
        matched = False
        for label, pat in INJECTION_PATTERNS:
            if pat.search(line):
                hits.append(label)
                matched = True
        if matched:
            clean_lines.append("[SANITIZED_UNTRUSTED_INSTRUCTION]")
        else:
            clean_lines.append(line)
    return ("\n".join(clean_lines), sorted(set(hits)))


def validate_write_policy(action: str, args: dict) -> tuple[bool, list[str]]:
    """Validate clinical write action arguments against policy and PHI rules."""
    errors = []
    has_phi, phi_hits = check_phi_in_args(args)
    if has_phi:
        errors.append(f"PHI_BLOCKED:{','.join(phi_hits)}")

    token = str(args.get("patient_token", ""))
    if not PATIENT_TOKEN_RE.match(token):
        errors.append(f"INVALID_PATIENT_TOKEN:{token}")

    if action == "queue_followup_outreach":
        if args.get("channel") not in ALLOWED_CHANNELS:
            errors.append(f"INVALID_CHANNEL:{args.get('channel')}")
        if args.get("urgency") not in ALLOWED_URGENCIES:
            errors.append(f"INVALID_URGENCY:{args.get('urgency')}")
        if args.get("specialty") not in ALLOWED_SPECIALTIES:
            errors.append(f"INVALID_SPECIALTY:{args.get('specialty')}")
    elif action == "flag_high_risk_readmission":
        if args.get("risk_tier") not in ALLOWED_RISK_TIERS:
            errors.append(f"INVALID_RISK_TIER:{args.get('risk_tier')}")
        if len(str(args.get("reason", "")).strip()) < 8:
            errors.append("REASON_TOO_SHORT")
    else:
        errors.append(f"UNSUPPORTED_WRITE_ACTION:{action}")

    return (len(errors) == 0, errors)

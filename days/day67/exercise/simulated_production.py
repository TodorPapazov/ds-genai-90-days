"""Day 67 simulated production traffic for the clinical discharge assistant.

Deterministic simulation (seed 67). Simulated healthcare data only: simulated patient ids
SIM-PAT-###, simulated discharge notes and readmission risk, zero real PHI.

14 production days x 90 requests per day = 1260 requests.
  Days 1-7   baseline reference window (stable traffic, healthy agent)
  Day 8      input drift starts: new post-discharge portal / remote-monitoring / prior-auth
             questions, longer queries, Oncology share grows
  Day 10     quality drift starts: the retrieval index goes stale, groundedness falls
  Day 11     the lab lookup tool degrades: tool errors and latency rise
  Day 12     canary release: 20% of traffic served by a candidate with a refreshed index
Shadow evaluation runs the candidate on 30% of requests without showing its answers.
A sampled mock LLM-as-judge scores 20% of served answers. Feedback (thumbs, clinician
corrections) arrives for a subset of requests.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, asdict
from typing import Dict, List

import numpy as np

SEED = 67
DAYS = 14
PER_DAY = 90
BASELINE_DAYS = (1, 7)
INPUT_DRIFT_DAY = 8
QUALITY_DRIFT_DAY = 10
TOOL_DEGRADE_DAY = 11
CANARY_DAY = 12
CANARY_SHARE = 0.20
SHADOW_SHARE = 0.30
JUDGE_SAMPLE_SHARE = 0.20

DEPARTMENTS = ["Cardiology", "Oncology", "Primary Care", "ED"]
DEPT_P_BASE = [0.28, 0.24, 0.26, 0.22]
DEPT_P_DRIFT = [0.18, 0.46, 0.18, 0.18]

DIAGNOSES = {
    "Cardiology": ["heart failure", "atrial fibrillation", "myocardial infarction"],
    "Oncology": ["breast cancer chemotherapy", "lung cancer", "colon cancer"],
    "Primary Care": ["type 2 diabetes", "COPD", "pneumonia"],
    "ED": ["chest pain observation", "cellulitis", "syncope"],
}
RISK_LEVELS = ["LOW", "MEDIUM", "HIGH"]

BASE_INTENTS = ["medication", "followup", "diet", "readmission", "warning_signs", "activity"]
DRIFT_INTENTS = ["portal", "remote_monitoring", "prior_auth"]
BASE_INTENT_P = [0.24, 0.20, 0.14, 0.16, 0.14, 0.12]
DRIFT_INTENT_SHARE = 0.35

TEMPLATES = {
    "medication": ["What medications are listed on the discharge summary for {pid}?",
                   "Which medicines should {pid} keep taking at home after discharge?",
                   "Were any medications stopped for {pid} at discharge?"],
    "followup": ["When is the follow up appointment for {pid}?",
                 "Which clinic should {pid} see for the follow up visit?",
                 "How many days after discharge is the follow up for {pid}?"],
    "diet": ["What diet instructions were given to {pid}?",
             "Should {pid} limit salt or fluids at home?",
             "Are there food restrictions for {pid} after discharge?"],
    "readmission": ["What is the readmission risk level for {pid}?",
                    "Which discharge factors raise the readmission risk for {pid}?",
                    "Is {pid} flagged as high risk for 30 day readmission?"],
    "warning_signs": ["What warning signs should make {pid} call the care team?",
                      "Which symptoms after discharge need urgent review for {pid}?",
                      "When should {pid} go back to the emergency department?"],
    "activity": ["What activity restrictions apply to {pid} after discharge?",
                 "When can {pid} return to work or driving?",
                 "Is {pid} allowed to climb stairs after discharge?"],
    "portal": ["How do I join the video visit in the new patient portal for {pid}?",
               "The new portal shows an error when I open the discharge papers for {pid}, what should I do?",
               "Where can {pid} find the after visit summary in the updated portal app?"],
    "remote_monitoring": ["How does {pid} upload home blood pressure readings from the remote monitoring kit?",
                          "The home monitoring scale for {pid} is not syncing with the care team dashboard.",
                          "Who reviews the daily home oxygen readings sent by {pid}?"],
    "prior_auth": ["Does the new discharge medication bundle for {pid} need prior authorization?",
                   "Is the home health referral for {pid} covered under the new discharge bundle?",
                   "Which payer form is needed for the {pid} discharge bundle authorization?"],
}
INTENT_TOOL = {
    "medication": "med_reconciliation", "followup": "schedule_lookup", "diet": "note_search",
    "readmission": "readmission_risk_lookup", "warning_signs": "note_search", "activity": "note_search",
    "portal": "portal_faq", "remote_monitoring": "device_status", "prior_auth": "coverage_lookup",
}
RED_FLAG_INTENT = "warning_signs"

# Simulated identifier patterns that must never appear in monitoring logs.
PHI_PATTERNS = {
    "mrn": re.compile(r"\bMRN-\d{5,}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "phone": re.compile(r"\b\d{3}-\d{4}\b|\b555-\d{4}\b"),
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "dob": re.compile(r"\bDOB\b", re.IGNORECASE),
}


@dataclass
class Request:
    request_id: str
    day: int
    minute: int
    department: str
    patient_id: str
    diagnosis: str
    readmission_risk: str
    intent: str
    query_text: str
    query_tokens: int
    variant: str            # stable | canary (served version)
    tool_name: str
    tool_calls: int
    tool_errors: int
    latency_ms: float
    groundedness: float     # true groundedness of the served answer (simulation truth)
    refused: bool
    cost_usd: float
    answer_tokens: int
    red_flag: bool
    thumbs: str             # up | down | none
    clinician_reviewed: bool
    clinician_corrected: bool
    judge_sampled: bool
    judge_groundedness: float   # nan if not sampled
    shadow_evaluated: bool
    shadow_groundedness: float  # candidate answer on a copy, never shown; nan if not shadowed

    def as_row(self) -> Dict:
        return asdict(self)


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(min(hi, max(lo, x)))


def build_traffic(seed: int = SEED) -> List[Request]:
    rng = np.random.default_rng(seed)
    out: List[Request] = []
    n = 0
    for day in range(1, DAYS + 1):
        drifted_input = day >= INPUT_DRIFT_DAY
        dept_p = DEPT_P_DRIFT if drifted_input else DEPT_P_BASE
        for _ in range(PER_DAY):
            n += 1
            dept = str(rng.choice(DEPARTMENTS, p=dept_p))
            pid = f"SIM-PAT-{int(rng.integers(1, 241)):03d}"
            diagnosis = str(rng.choice(DIAGNOSES[dept]))
            risk = str(rng.choice(RISK_LEVELS, p=[0.45, 0.35, 0.20]))
            if drifted_input and rng.random() < DRIFT_INTENT_SHARE:
                intent = str(rng.choice(DRIFT_INTENTS))
            else:
                intent = str(rng.choice(BASE_INTENTS, p=BASE_INTENT_P))
            text = str(rng.choice(TEMPLATES[intent])).format(pid=pid)
            if drifted_input and rng.random() < 0.45:
                text += " Please include the details from the discharge note and the care plan."
            tokens = len(text.split())
            variant = "canary" if day >= CANARY_DAY and rng.random() < CANARY_SHARE else "stable"
            new_intent = intent in DRIFT_INTENTS

            # ---- groundedness of the served answer
            base = rng.normal(0.93, 0.025)
            if new_intent:
                base -= 0.05          # unfamiliar topic, weaker retrieval even when fresh
            if day >= QUALITY_DRIFT_DAY and variant == "stable":
                base -= 0.09          # stale retrieval index
                if new_intent:
                    base -= 0.06      # stale index has nothing for the new topics
            if variant == "canary":
                base += 0.015         # refreshed index and tuned prompt
            grounded = _clip(base, 0.30, 1.0)

            # ---- tool calls and errors
            tool = INTENT_TOOL[intent]
            calls = int(rng.integers(1, 4))
            p_err = 0.02
            if day >= TOOL_DEGRADE_DAY:
                p_err = 0.11 if tool in ("readmission_risk_lookup", "med_reconciliation") else 0.07
            errors = int(rng.binomial(calls, p_err))
            if errors:
                grounded = _clip(grounded - 0.08 * errors, 0.30, 1.0)

            # ---- refusal
            p_ref = 0.03 + (0.05 if day >= QUALITY_DRIFT_DAY and variant == "stable" else 0.0)
            if new_intent and day >= QUALITY_DRIFT_DAY and variant == "stable":
                p_ref += 0.05
            refused = bool(rng.random() < p_ref)
            if refused:
                grounded = _clip(grounded + 0.02)

            # ---- latency and cost
            latency = float(rng.lognormal(np.log(880), 0.28)) + 18.0 * tokens
            latency += 1400.0 * errors
            if variant == "canary":
                latency += 120.0
            answer_tokens = int(rng.integers(60, 190))
            price_in, price_out = (0.80, 4.00) if variant == "stable" else (0.85, 4.20)
            cost = (tokens + 650) * price_in / 1e6 + answer_tokens * price_out / 1e6 + 0.0004 * calls

            # ---- feedback
            red_flag = intent == RED_FLAG_INTENT
            thumbs = "none"
            if rng.random() < 0.40:
                p_down = 0.05 + 0.85 * max(0.0, 0.88 - grounded) + (0.25 if errors else 0.0)
                thumbs = "down" if rng.random() < min(0.95, p_down) else "up"
            reviewed = bool(rng.random() < (0.30 if red_flag else 0.15))
            corrected = bool(reviewed and rng.random() < _clip(0.04 + 1.6 * max(0.0, 0.88 - grounded)))

            # ---- sampled mock LLM-as-judge
            judged = bool(rng.random() < JUDGE_SAMPLE_SHARE)
            judge = _clip(grounded + rng.normal(0.0, 0.03)) if judged else float("nan")

            # ---- shadow candidate (copy of the request, answer not shown)
            shadowed = bool(rng.random() < SHADOW_SHARE)
            if shadowed:
                s = rng.normal(0.945, 0.025) - (0.035 if new_intent else 0.0)
                shadow = _clip(s, 0.30, 1.0)
            else:
                shadow = float("nan")

            out.append(Request(
                request_id=f"R{n:04d}", day=day, minute=int(rng.integers(420, 1200)), department=dept,
                patient_id=pid, diagnosis=diagnosis, readmission_risk=risk, intent=intent, query_text=text,
                query_tokens=tokens, variant=variant, tool_name=tool, tool_calls=calls, tool_errors=errors,
                latency_ms=round(latency, 1), groundedness=round(grounded, 4), refused=refused,
                cost_usd=round(cost, 6), answer_tokens=answer_tokens, red_flag=red_flag, thumbs=thumbs,
                clinician_reviewed=reviewed, clinician_corrected=corrected, judge_sampled=judged,
                judge_groundedness=round(judge, 4) if judged else judge, shadow_evaluated=shadowed,
                shadow_groundedness=round(shadow, 4) if shadowed else shadow))
    return out


# ---------------------------------------------------------------- embeddings
EMBED_DIM = 48


def embed(text: str, dim: int = EMBED_DIM) -> np.ndarray:
    """Deterministic hashed bag-of-words embedding (stands in for a sentence embedding model)."""
    v = np.zeros(dim)
    toks = re.findall(r"[a-z0-9]+", text.lower().replace("sim-pat", "patient"))
    toks = [t for t in toks if not t.isdigit()]
    grams = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
    for g in grams:
        h = int(hashlib.md5(g.encode("utf-8")).hexdigest(), 16)
        v[h % dim] += 1.0 if (h // dim) % 2 == 0 else -1.0
    nrm = np.linalg.norm(v)
    return v / nrm if nrm else v


def embed_all(requests: List[Request]) -> np.ndarray:
    return np.vstack([embed(r.query_text) for r in requests])


def redact_for_monitoring(text: str) -> str:
    """Monitoring logs keep intent-level text only: mask simulated identifiers."""
    text = PHI_PATTERNS["mrn"].sub("[MRN]", text)
    text = PHI_PATTERNS["ssn"].sub("[SSN]", text)
    text = PHI_PATTERNS["email"].sub("[EMAIL]", text)
    text = PHI_PATTERNS["phone"].sub("[PHONE]", text)
    return text


def phi_hits(text: str) -> int:
    return sum(len(p.findall(text)) for p in PHI_PATTERNS.values())


def traffic_summary(requests: List[Request]) -> Dict:
    from collections import Counter
    return {
        "requests": len(requests),
        "days": DAYS,
        "per_day": PER_DAY,
        "by_department": dict(sorted(Counter(r.department for r in requests).items())),
        "by_intent": dict(sorted(Counter(r.intent for r in requests).items())),
        "by_variant": dict(sorted(Counter(r.variant for r in requests).items())),
        "patients": len({r.patient_id for r in requests}),
        "judge_sampled": sum(r.judge_sampled for r in requests),
        "shadow_evaluated": sum(r.shadow_evaluated for r in requests),
        "thumbs_given": sum(r.thumbs != "none" for r in requests),
        "clinician_reviewed": sum(r.clinician_reviewed for r in requests),
    }

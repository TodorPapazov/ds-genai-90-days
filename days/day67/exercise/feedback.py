"""Day 67 user feedback loops: thumbs up/down and clinician corrections.

Feedback is sparse and delayed in real systems, so it is aggregated by window and by intent.
Clinician corrections become labeled examples for the evaluation set and a retrieval refresh queue.
Only de-identified fields (request id, intent, department, simulated patient id) enter the queue.
Simulated data only.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np

from simulated_production import BASELINE_DAYS, Request, redact_for_monitoring

CORRECTION_RATE_FLAG = 0.15
MIN_REVIEWS_FLAG = 5
THUMBS_DOWN_FLAG = 0.18


def feedback_summary(reqs: List[Request]) -> Dict:
    thumbs = [r for r in reqs if r.thumbs != "none"]
    reviewed = [r for r in reqs if r.clinician_reviewed]
    down = [r for r in thumbs if r.thumbs == "down"]
    # Agreement: do thumbs-down answers really have lower groundedness?
    up_g = [r.groundedness for r in thumbs if r.thumbs == "up"]
    down_g = [r.groundedness for r in down]
    return {
        "requests": len(reqs),
        "thumbs_given": len(thumbs),
        "feedback_coverage": round(len(thumbs) / len(reqs), 4) if reqs else 0.0,
        "thumbs_down": len(down),
        "thumbs_down_rate": round(len(down) / len(thumbs), 4) if thumbs else 0.0,
        "clinician_reviewed": len(reviewed),
        "review_coverage": round(len(reviewed) / len(reqs), 4) if reqs else 0.0,
        "clinician_corrections": sum(r.clinician_corrected for r in reviewed),
        "clinician_correction_rate": round(sum(r.clinician_corrected for r in reviewed) / len(reviewed), 4) if reviewed else 0.0,
        "mean_groundedness_thumbs_up": round(float(np.mean(up_g)), 4) if up_g else None,
        "mean_groundedness_thumbs_down": round(float(np.mean(down_g)), 4) if down_g else None,
    }


def intent_feedback(reqs: List[Request]) -> List[Dict]:
    by = defaultdict(list)
    for r in reqs:
        by[r.intent].append(r)
    rows = []
    for intent in sorted(by):
        rs = by[intent]
        reviewed = [r for r in rs if r.clinician_reviewed]
        thumbs = [r for r in rs if r.thumbs != "none"]
        corr = sum(r.clinician_corrected for r in reviewed)
        rate = corr / len(reviewed) if reviewed else 0.0
        tdown = sum(r.thumbs == "down" for r in thumbs) / len(thumbs) if thumbs else 0.0
        flagged = (len(reviewed) >= MIN_REVIEWS_FLAG and rate >= CORRECTION_RATE_FLAG) or tdown >= THUMBS_DOWN_FLAG
        rows.append({
            "intent": intent, "requests": len(rs), "clinician_reviewed": len(reviewed),
            "clinician_corrections": corr, "correction_rate": round(rate, 4),
            "thumbs_given": len(thumbs), "thumbs_down_rate": round(tdown, 4),
            "mean_groundedness": round(float(np.mean([r.groundedness for r in rs])), 4),
            "flagged_for_review": bool(flagged),
        })
    return rows


def build_feedback_loop(reqs: List[Request]) -> Dict:
    """Turn post-baseline feedback into a refresh queue and new labeled eval examples."""
    post = [r for r in reqs if r.day > BASELINE_DAYS[1]]
    base = [r for r in reqs if r.day <= BASELINE_DAYS[1]]
    intents = intent_feedback(post)
    flagged = [row["intent"] for row in intents if row["flagged_for_review"]]
    queue = []
    for r in post:
        if r.clinician_corrected or r.thumbs == "down":
            queue.append({
                "request_id": r.request_id, "day": r.day, "intent": r.intent, "department": r.department,
                "patient_id": r.patient_id,
                "signal": "clinician_correction" if r.clinician_corrected else "thumbs_down",
                "query_redacted": redact_for_monitoring(r.query_text),
                "action": "add_to_eval_set_and_refresh_retrieval" if r.intent in flagged else "triage",
            })
    return {
        "baseline_feedback": feedback_summary(base),
        "post_baseline_feedback": feedback_summary(post),
        "post_baseline_by_intent": intents,
        "flagged_intents": flagged,
        "queue_size": len(queue),
        "queue_from_clinician_corrections": sum(q["signal"] == "clinician_correction" for q in queue),
        "queue_from_thumbs_down": sum(q["signal"] == "thumbs_down" for q in queue),
        "new_eval_examples": sum(q["action"] == "add_to_eval_set_and_refresh_retrieval" for q in queue),
        "queue": queue,
    }

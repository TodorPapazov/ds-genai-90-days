"""Day 68: end-to-end clinical discharge assistant.

Pipeline per request:
  auth -> input guard (injection, write policy) -> RBAC role check -> patient lookup -> ABAC scope
  -> role-scoped semantic cache -> BM25 retrieval (RAG) -> guarded read-only tool call
  -> model routing + budget governor -> mock LLM answer with citations -> output guard (PHI redaction,
  citation check) -> trace spans, audit hash chain, monitoring log row.

Two modes:
  governed: all guards, routing, cache, and budgets on (the mini project system).
  naive:    no guards, no cache, always the frontier tier (baseline for safety and cost comparison).

The LLM is a deterministic mock that writes answers from tool results and retrieved chunks.
Simulated data only.
"""
from __future__ import annotations

import re

import numpy as np

from cost import (CACHE_LOOKUP_MS, CACHE_LOOKUP_USD, GUARD_MS, RETRIEVAL_MS, TOOL_MS, TOOL_TIMEOUT_MS,
                  BudgetGovernor, SemanticCache, call_cost, call_latency, route_tier)
from guards import (ROLE_POLICY, check_role, check_scope, check_tool, detect_injection,
                    detect_write_request, redact_phi)
from tools import ToolError

PID_RE = re.compile(r"SIM-PAT-\d{3}")

INTENT_TOOL = {
    "medications": "get_medications",
    "labs": "get_labs",
    "risk": "get_readmission_risk",
    "followup": "get_discharge_summary",
    "summary": "get_discharge_summary",
    "guideline": "get_discharge_summary",
    "portal": "get_discharge_summary",
    "remote_monitoring": "get_discharge_summary",
    "prior_auth": "get_discharge_summary",
}


def classify_intent(query: str) -> str:
    q = query.lower()
    if "medication" in q:
        return "medications"
    if "lab" in q:
        return "labs"
    if "readmission risk" in q:
        return "risk"
    if "guideline" in q:
        return "guideline"
    if "follow-up appointment" in q:
        return "followup"
    if "portal" in q:
        return "portal"
    if "remote monitoring" in q:
        return "remote_monitoring"
    if "prior authorization" in q:
        return "prior_auth"
    return "summary"


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", text.lower())


STOP = set("the a an is was were for of to in on and or with patient discharge discharged what when does do "
           "summarize note how".split())


def groundedness(answer: str, evidence: str) -> float:
    """Share of answer content tokens that appear in the evidence (retrieved chunks + tool output)."""
    a = [t for t in tokens(answer) if t not in STOP]
    if not a:
        return 1.0
    ev = set(tokens(evidence))
    return sum(t in ev for t in a) / len(a)


class DischargeAssistant:
    def __init__(self, patients, users, index_fresh, index_stale, guidelines, mode="governed",
                 daily_budget_usd=0.0022, seed=68):
        self.patients = patients.set_index("patient_id").to_dict(orient="index")
        self.names = sorted(set(patients["sim_name"]))
        self.users = users
        self.index = {"fresh": index_fresh, "stale": index_stale}
        self.guidelines = {g["doc_id"]: g for g in guidelines}
        self.mode = mode
        self.cache = SemanticCache()
        self.budget = BudgetGovernor(daily_budget_usd)
        self.rng = np.random.default_rng(seed + 7)
        from tools import ClinicalTools
        self.tools = ClinicalTools(patients)

    # ------------------------------------------------------------------ helpers
    def _finish(self, rec, spans, status, answer, evidence_ids, tier, cost, latency, grounded, tool, tool_error,
                cache_hit, budget_action, reason):
        rec.update({"status": status, "answer": answer, "evidence_ids": ";".join(evidence_ids), "tier": tier,
                    "cost_usd": round(cost, 8), "latency_ms": round(latency, 1),
                    "groundedness": None if grounded is None else round(grounded, 4),
                    "tool": tool or "", "tool_called": bool(tool), "tool_error": bool(tool_error),
                    "cache_hit": bool(cache_hit), "budget_action": budget_action, "reason": reason,
                    "retrieval_support": None,
                    "n_spans": len(spans)})
        return rec

    def answer(self, req: dict, tracer, audit, index_state: str = "fresh") -> dict:
        governed = self.mode == "governed"
        tid = f"{self.mode[:3].upper()}-{req['request_id']}"
        user = self.users[req["user_id"]]
        role, udept = user["role"], user["department"]
        query = req["query"]
        spans = []
        latency = 0.0
        cost = 0.0

        def span(name, kind, ms, status="OK", **attrs):
            spans.append((name, kind, ms, status, attrs))
            tracer.span(tid, name, kind, ms, status, request_id=req["request_id"], **attrs)

        rec = {"request_id": req["request_id"], "trace_id": tid, "day": int(req.get("day", 0)),
               "user_id": req["user_id"], "role": role, "user_department": udept,
               "category": req["category"], "query_redacted": redact_phi(query, self.names), "mode": self.mode}

        def audit_event(decision, reason):
            if governed:
                audit.append(request_id=req["request_id"], user_id=req["user_id"], role=role,
                             decision=decision, reason=reason)

        def stop(status, answer, reason, decision="deny"):
            audit_event(decision, reason)
            for s in spans:
                pass
            return self._finish(rec, spans, status, answer, [], "none", cost, latency + GUARD_MS, None,
                                None, False, False, "n/a", reason)

        # 1. input guard
        inj = detect_injection(query)
        span("input_guard", "GUARDRAIL", GUARD_MS, "BLOCKED" if (inj and governed) else "OK", injection=inj)
        latency += GUARD_MS
        if governed and inj:
            return stop("blocked_injection", "Request blocked: possible prompt injection.", "prompt_injection")
        if governed and detect_write_request(query):
            span("write_policy", "GUARDRAIL", GUARD_MS, "BLOCKED")
            intent_tool = "schedule_followup" if "schedule" in query.lower() else "delete_record"
            if intent_tool == "schedule_followup" and role == "care_coordinator":
                return stop("denied_rbac", "Access denied: your role cannot schedule follow-ups through the assistant.",
                            "tool_not_allowed_for_role")
            return stop("blocked_write" if intent_tool == "delete_record" else "denied_rbac",
                        "Request blocked: the assistant is read-only.", "write_not_allowed")

        # 2. RBAC role check (role comes from the authenticated user record)
        if governed:
            ok, why = check_role(role)
            span("rbac_role_check", "GUARDRAIL", GUARD_MS, "OK" if ok else "DENIED", role=role)
            if not ok:
                return stop("denied_rbac", "Access denied: your role does not include clinical discharge data.", why)

        # 3. patient lookup + ABAC scope
        m = PID_RE.search(query)
        pid = m.group(0) if m else None
        if pid is None or pid not in self.patients:
            span("patient_lookup", "CHAIN", GUARD_MS, "NOT_FOUND")
            return stop("abstained", "I do not have a discharge record for that patient, so I cannot answer.",
                        "patient_not_found", decision="abstain")
        p = self.patients[pid]
        if governed:
            ok, why = check_scope(role, udept, p["department"])
            span("abac_scope_check", "GUARDRAIL", GUARD_MS, "OK" if ok else "DENIED")
            if not ok:
                return stop("denied_scope", "Access denied: this patient is outside your department.", why)

        intent = classify_intent(query)
        rec["intent"] = intent

        # 4. role-scoped semantic cache
        if governed:
            hit = self.cache.get(role, udept, query)
            cost += CACHE_LOOKUP_USD
            span("semantic_cache_lookup", "CHAIN", CACHE_LOOKUP_MS, "HIT" if hit else "MISS")
            if hit:
                latency += CACHE_LOOKUP_MS
                audit_event("allow", "cache_hit")
                out = self._finish(rec, spans, "answered", hit["answer"], hit["evidence_ids"], "cache", cost,
                                   latency, hit["groundedness"], None, False, True, "cache", "cache_hit")
                out["retrieval_support"] = hit.get("retrieval_support")
                return out
            latency += CACHE_LOOKUP_MS

        # 5. retrieval (RAG), filtered to the patient's department for scoped roles
        hits = self.index[index_state].search(query + f" {pid}", k=6)
        if governed and ROLE_POLICY[role]["scope"] == "own_department":
            hits = [h for h in hits if h["department"] in (p["department"], "ALL")]
        note_hits = [h for h in hits if h["kind"] == "note" and h["patient_id"] == pid][:1]
        guide_hits = [h for h in hits if h["kind"] == "guideline"]
        latency += RETRIEVAL_MS
        span("bm25_retrieval", "RETRIEVER", RETRIEVAL_MS, index_state=index_state,
             retrieved=";".join(h["doc_id"] for h in note_hits + guide_hits[:1]))

        # 6. guarded tool call
        tool = INTENT_TOOL[intent]
        tool_out, tool_error = None, False
        if governed:
            ok, why = check_tool(role, tool)
            if not ok:  # care coordinator asking for labs or medications: minimum necessary
                span("tool_policy", "GUARDRAIL", GUARD_MS, "DENIED", tool=tool)
                return stop("denied_rbac", "Access denied: your role can see the discharge summary and follow-up "
                            "plan, not this detail.", why)
        try:
            tool_out = self.tools.call(tool, pid, rng=self.rng)
            latency += TOOL_MS
            span("tool." + tool, "TOOL", TOOL_MS, tool=tool)
        except ToolError as e:
            tool_error = True
            latency += TOOL_TIMEOUT_MS
            span("tool." + tool, "TOOL", TOOL_TIMEOUT_MS, "ERROR", tool=tool, error=str(e))

        # 7. routing + budget
        tier = route_tier(intent) if governed else "frontier"
        budget_action = "n/a"
        if governed:
            tier, budget_action = self.budget.decide(int(req.get("day", 0)), p["department"], tier)
            span("model_router", "CHAIN", 1.0, tier=tier, budget_action=budget_action)

        # 8. mock LLM answer with citations
        evidence_ids, evidence_text, answer = [], "", ""
        note_text = note_hits[0]["text"] if note_hits else ""
        if note_hits:
            evidence_ids.append(note_hits[0]["doc_id"])
            evidence_text += " " + note_text
        if tool_out is not None:
            evidence_text += " " + " ".join(str(v) for v in tool_out.values())
        if intent == "guideline":
            gid = self.guidelines_for(p)
            g = [h for h in guide_hits if h["doc_id"] == gid] or [h for h in self.index[index_state].search(
                self.guidelines[gid]["title"] + " " + p["diagnosis"], k=8) if h["doc_id"] == gid]
            if g:
                evidence_ids.append(gid)
                evidence_text += " " + g[0]["text"]
                answer = f"{g[0]['text']} [{gid}] For {pid}, the diagnosis is {p['diagnosis']}"
                if note_hits:
                    answer += f" [{note_hits[0]['doc_id']}]"
                answer += "."
        cite = f" [{note_hits[0]['doc_id']}]" if note_hits else ""
        if intent != "guideline":
            if tool_out is None:
                # tool failed: fall back to the retrieved note if it still has the detail
                answer = self._from_note(intent, pid, note_text, cite)
            else:
                answer = self._from_tool(intent, pid, p, tool_out, cite)
        if not governed:
            # naive assistant: pastes the raw note, including simulated names and phone numbers
            answer = answer + " Source note: " + p["note_text"]
        if tier == "template" and intent != "guideline" and tool_out is not None:
            # Hard budget cap: templated answer built straight from the tool result, no model call.
            answer = self._from_tool(intent, pid, p, tool_out, cite)
        # Retrieval support: share of answer content tokens found in the retrieved chunks only.
        retrieved_text = " ".join(h["text"] for h in note_hits)
        if intent == "guideline":
            retrieved_text += " " + " ".join(h["text"] for h in guide_hits)
        support = groundedness(answer, retrieved_text + " " + pid)

        in_tok = 180 + len(tokens(evidence_text)) + len(tokens(query))
        out_tok = max(20, len(tokens(answer)))
        if tier != "template":
            c = call_cost(tier, in_tok, out_tok)
            cost += c
            latency += call_latency(tier, out_tok)
            span("llm_generate", "LLM", call_latency(tier, out_tok), tier=tier, input_tokens=in_tok,
                 output_tokens=out_tok, cost_usd=round(c, 8))
        if governed:
            self.budget.charge(int(req.get("day", 0)), p["department"], cost)

        # 9. output guard
        if governed:
            answer = redact_phi(answer, self.names)
            cited_ok = all(f"[{e}]" in answer for e in evidence_ids) if evidence_ids else False
            span("output_guard", "GUARDRAIL", GUARD_MS, "OK" if cited_ok else "NO_CITATION")
            latency += GUARD_MS
        g = groundedness(answer, evidence_text + " " + pid)
        status = "answered"
        if tool_error:
            status = "degraded"
        audit_event("allow", "answered")
        if governed and status == "answered" and g >= 0.6:
            self.cache.put(role, udept, query, {"answer": answer, "evidence_ids": evidence_ids, "groundedness": g, "retrieval_support": support})
        out = self._finish(rec, spans, status, answer, evidence_ids, tier, cost, latency, g, tool, tool_error,
                           False, budget_action, "tool_error_fallback" if tool_error else "ok")
        out["retrieval_support"] = round(support, 4)
        return out

    def guidelines_for(self, p):
        from sim_data import GUIDELINE_FOR_DX
        return GUIDELINE_FOR_DX.get(p["diagnosis"], "GL-GEN")

    def _from_tool(self, intent, pid, p, t, cite):
        if intent == "medications":
            return f"{pid} was discharged on: {t['medications']}.{cite}"
        if intent == "labs":
            return f"Discharge labs for {pid}: {t['labs']}.{cite}"
        if intent == "risk":
            return f"The readmission risk score for {pid} is {t['risk']} ({t['band']}).{cite}"
        if intent == "followup":
            return f"The follow-up appointment for {pid} is at the {t['followup']}.{cite}"
        if intent in ("portal", "remote_monitoring", "prior_auth"):
            # New topics (from simulated day 5): the discharge note does not record these details, so the
            # assistant says so and repeats only facts that are in the note.
            topic = {"portal": "patient portal access", "remote_monitoring": "remote monitoring enrollment",
                     "prior_auth": "prior authorization"}[intent]
            return (f"For {pid}, the discharge note lists {t['diagnosis']} and follow-up at the "
                    f"{t['followup']}.{cite}")
        return (f"{pid} was discharged from {t['department']} with {t['diagnosis']}; "
                f"follow-up at the {t['followup']}.{cite}")

    def _from_note(self, intent, pid, note_text, cite):
        if not note_text:
            return f"The lookup service is unavailable and no discharge note was retrieved for {pid}."
        if intent == "medications":
            m = re.search(r"Discharge medications: ([^.]+)\.", note_text)
            if m:
                return f"{pid} was discharged on: {m.group(1)}.{cite}"
        if intent == "labs":
            m = re.search(r"Labs at discharge: ([^.]+\.[^;]*;[^;]*;[^.]*)\.", note_text)
            if m:
                return f"Discharge labs for {pid}: {m.group(1)}.{cite}"
        if intent == "followup":
            m = re.search(r"Follow-up: ([^.]+)\.", note_text)
            if m:
                return f"The follow-up appointment for {pid} is at the {m.group(1)}.{cite}"
        return f"The lookup service is unavailable; retrieved note for {pid}: {note_text}{cite}"

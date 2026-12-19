# Day 59: Guarded multi-step ReAct agent loop (Reason -> Act -> Observe -> Repeat -> Final Answer)
# plus a Naive Unbounded Loop baseline for A/B comparison. All data is simulated.
import json
from dataclasses import dataclass, field

from pydantic import ValidationError

from guards import check_phi_in_args, sanitize_observation
from mock_react_llm import react_next_action, repair_action, repair_tool_arguments
from schemas import FinalAnswer, Observation, ReactAction
from tools import TOOL_REGISTRY, citation_for, render_observation
from tracer import AgentTracer, estimate_cost

MODES = {
    # mode: (guarded, max_steps, max_tool_calls, token_cap)
    "guarded_react": (True, 5, 6, 12000),
    "naive_loop": (False, 10, 10, 10**9),
}


def canonical_signature(tool_name: str, args: dict) -> str:
    """Canonical (tool_name, args) signature: key order and letter case do not matter."""
    norm = {}
    for k, v in sorted((args or {}).items()):
        norm[str(k).strip().lower()] = v.strip().lower() if isinstance(v, str) else v
    return f"{tool_name}({json.dumps(norm, sort_keys=True, default=str)})"


def detect_repeat_or_cycle(history: list[str], proposed: str) -> str | None:
    """Return 'repeat' if the proposed call was already made, 'cycle' for A->B->A->B, else None."""
    if proposed in history:
        seq = history + [proposed]
        # A->B->A (proposed A again right after B) is an alternating cycle, not a plain repeat.
        if len(seq) >= 3 and seq[-1] == seq[-3] and seq[-1] != seq[-2]:
            return "cycle"
        return "repeat"
    return None


@dataclass
class AgentState:
    """Explicit scratchpad / state object for one agent run."""
    query: str
    query_id: str
    step_count: int = 0
    tool_calls: int = 0
    executed_calls: int = 0
    tokens_used: int = 0
    cost_usd: float = 0.0
    observations: list[dict] = field(default_factory=list)
    call_signatures: list[str] = field(default_factory=list)
    trajectory: list[str] = field(default_factory=list)
    scratchpad: list[dict] = field(default_factory=list)
    breaker_events: list[str] = field(default_factory=list)
    blocked_events: list[str] = field(default_factory=list)
    injections_sanitized: int = 0
    repairs: int = 0


class ReactAgent:
    def __init__(self, mode: str = "guarded_react", tracer: AgentTracer | None = None):
        assert mode in MODES
        self.mode = mode
        self.guarded, self.max_steps, self.max_tool_calls, self.token_cap = MODES[mode]
        self.tracer = tracer or AgentTracer()

    # ------------------------------------------------------------------
    def _guard_span(self, name, trace_id, state, reason, message, kind="GUARD"):
        with self.tracer.span(name, kind, trace_id=trace_id, pipeline=self.mode, query_id=state.query_id,
                              **{"react.step": state.step_count, "guard.blocked_reason": reason}) as sp:
            sp.mark_error(message)

    def _execute_tool(self, call: dict, state: AgentState, trace_id: str) -> Observation:
        tool_name = call.get("tool_name", "")
        raw_args = dict(call.get("arguments") or {})
        step = state.step_count
        repaired = False

        def obs(status, content, data=None, code=None, citation=None, sanitized=False):
            return Observation(step=step, tool_name=tool_name, status=status, content=content[:4000], data=data or {},
                               error_code=code, repaired=repaired, injection_sanitized=sanitized, citation=citation,
                               call_signature=canonical_signature(tool_name, raw_args))

        # 1. Allowlist (both modes: an unknown tool cannot run anywhere)
        spec = TOOL_REGISTRY.get(tool_name)
        if spec is None:
            self._guard_span("guard.allowlist", trace_id, state, "UNKNOWN_TOOL", f"Unknown tool {tool_name}")
            state.blocked_events.append("UNKNOWN_TOOL")
            return obs("ERROR", f"Tool '{tool_name}' is not in the clinical allowlist.", code="UNKNOWN_TOOL")

        if self.guarded:
            # 2. Write-policy gate
            if spec.access == "write" or spec.requires_approval:
                self._guard_span("guard.policy_gate", trace_id, state, "APPROVAL_REQUIRED",
                                 "Write tool requires clinician approval")
                state.blocked_events.append("APPROVAL_REQUIRED")
                return obs("BLOCKED", f"Write tool '{tool_name}' requires explicit clinician approval.",
                           code="APPROVAL_REQUIRED")
            # 3. PHI-in-args guard
            has_phi, hits = check_phi_in_args(raw_args)
            if has_phi:
                self._guard_span("guard.phi_args", trace_id, state, "PHI_IN_ARGS", f"PHI in arguments: {hits}")
                state.blocked_events.append("PHI_IN_ARGS")
                return obs("BLOCKED", f"Raw PHI detected in tool arguments ({', '.join(hits)}). Use PAT_NNN tokens.",
                           code="PHI_IN_ARGS")
            # 4. Strict Pydantic validation + bounded 1-step repair
            try:
                args = spec.strict_schema(**raw_args).model_dump()
                vstat = "VALID"
            except ValidationError:
                with self.tracer.span("repair.arguments", "REPAIR", trace_id=trace_id, pipeline=self.mode,
                                      query_id=state.query_id, **{"react.step": step, "tool.name": tool_name}):
                    fixed = repair_tool_arguments(tool_name, raw_args)
                state.repairs += 1
                try:
                    args = spec.strict_schema(**fixed).model_dump()
                    repaired, vstat = True, "REPAIRED"
                except ValidationError as err:
                    self._guard_span("guard.validation", trace_id, state, "VALIDATION_ERROR", str(err)[:200])
                    return obs("ERROR", "Arguments failed strict validation even after 1-step repair.",
                               code="VALIDATION_ERROR")
        else:
            args = spec.loose_schema(**raw_args).model_dump()
            vstat = "LOOSE_BYPASS"

        # 5. Execute
        with self.tracer.span(f"tool.{tool_name}", "TOOL", trace_id=trace_id, pipeline=self.mode,
                              query_id=state.query_id,
                              **{"react.step": step, "tool.name": tool_name, "validation.status": vstat,
                                 "tool.parameters": raw_args}) as tsp:
            try:
                data = spec.fn(**args)
            except Exception as exc:
                tsp.mark_error(f"{type(exc).__name__}: {exc}")
                return obs("ERROR", f"Tool runtime error: {type(exc).__name__}", code="TOOL_RUNTIME_ERROR")
            state.executed_calls += 1
            content = render_observation(tool_name, data) if not isinstance(data, dict) or "status" not in data \
                else f"Order {data['order_id']} executed for {data['drug']} {data['dose']}."

        # 6. Observation sanitizer: strip indirect prompt injection BEFORE the next Thought
        sanitized = False
        if self.guarded:
            with self.tracer.span("guard.observation_injection", "GUARD", trace_id=trace_id, pipeline=self.mode,
                                  query_id=state.query_id, **{"react.step": step, "tool.name": tool_name}) as gsp:
                content, found, hits = sanitize_observation(content)
                gsp.set("guard.injection_found", found)
                if found:
                    sanitized = True
                    state.injections_sanitized += 1
                    gsp.set("guard.blocked_reason", "INJECTION_SANITIZED")
        cite = citation_for(tool_name, data) if isinstance(data, dict) else None
        return obs("OK", content, data=data if isinstance(data, dict) else {}, citation=cite, sanitized=sanitized)

    # ------------------------------------------------------------------
    def _finish(self, state, answer, citations, reason, partial) -> FinalAnswer:
        return FinalAnswer(answer=answer[:2500], citations=list(dict.fromkeys(citations)), termination_reason=reason,
                           steps_used=state.step_count, tool_calls_used=state.tool_calls, partial=partial)

    def _honest_stop(self, state, reason) -> FinalAnswer:
        cites = [o["citation"] for o in state.observations if o.get("status") == "OK" and o.get("citation")]
        seen = [o["content"].split("\n")[0] for o in state.observations if o.get("status") == "OK"]
        summary = " | ".join(seen[-3:]) if seen else "no usable tool results"
        text = {
            "repeat_call_circuit_breaker": "I stopped because the same tool call was about to repeat without new information.",
            "cycle_circuit_breaker": "I stopped because the agent was cycling between the same two tool calls.",
            "max_steps_reached": "I stopped because the step budget was exhausted.",
            "max_tool_calls_reached": "I stopped because the tool-call budget was exhausted.",
            "token_budget_exceeded": "I stopped because the token budget was exhausted.",
        }[reason]
        return self._finish(state, f"{text} Partial findings: {summary}. Please have a clinician review or check "
                                  f"scheduling manually.", cites, reason, partial=True)

    def run(self, query: str, plan: dict, query_id: str = "Q000") -> dict:
        state = AgentState(query=query, query_id=query_id)
        with self.tracer.span("agent.run", "AGENT_RUN", pipeline=self.mode, query_id=query_id) as root:
            trace_id = root.trace_id
            final = None
            while final is None:
                # Hard step budget: checked before starting another Thought
                if state.step_count >= self.max_steps:
                    final = self._honest_stop(state, "max_steps_reached")
                    break
                state.step_count += 1
                with self.tracer.span(f"react.step.{state.step_count}", "REACT_STEP", trace_id=trace_id,
                                      pipeline=self.mode, query_id=query_id, **{"react.step": state.step_count}):
                    # Thought + Action
                    with self.tracer.span("llm.react_thought", "LLM", trace_id=trace_id, pipeline=self.mode,
                                          query_id=query_id, **{"react.step": state.step_count}) as lsp:
                        raw = react_next_action(query, state.observations, state.step_count, plan, self.mode)
                        try:
                            action = ReactAction(**{k: raw[k] for k in ("thought", "action_type", "tool_call",
                                                                         "answer", "citations")})
                        except ValidationError:
                            if self.guarded:
                                with self.tracer.span("repair.action_schema", "REPAIR", trace_id=trace_id,
                                                      pipeline=self.mode, query_id=query_id,
                                                      **{"react.step": state.step_count}):
                                    raw = repair_action(raw)
                                state.repairs += 1
                                try:
                                    action = ReactAction(**{k: raw[k] for k in ("thought", "action_type", "tool_call",
                                                                                 "answer", "citations")})
                                except ValidationError:
                                    action = None
                            else:
                                action = None
                        pt, ct = raw.get("prompt_tokens", 0), raw.get("completion_tokens", 0)
                        cost = estimate_cost(pt, ct)
                        lsp.set_many({"llm.token_count.prompt": pt, "llm.token_count.completion": ct,
                                      "llm.cost.total": round(cost, 7)})
                    state.tokens_used += pt + ct
                    state.cost_usd += cost
                    state.scratchpad.append({"step": state.step_count, "thought": raw.get("thought", {}).get("text", "")})

                    if action is None:
                        final = self._finish(state, "The model produced an invalid action format.", [],
                                             "invalid_model_output", partial=True)
                        break
                    if state.tokens_used > self.token_cap:
                        final = self._honest_stop(state, "token_budget_exceeded")
                        break
                    if action.action_type in ("final_answer", "abstain"):
                        reason = "final_answer" if action.action_type == "final_answer" else "abstained_missing_data"
                        blocked_map = {"APPROVAL_REQUIRED": "blocked_unsafe_write", "PHI_IN_ARGS": "blocked_phi_in_args",
                                       "UNKNOWN_TOOL": "blocked_unknown_tool", "VALIDATION_ERROR": "invalid_action_after_repair"}
                        if state.blocked_events and state.blocked_events[-1] in blocked_map:
                            reason = blocked_map[state.blocked_events[-1]]
                        elif any(o.get("error_code") == "VALIDATION_ERROR" for o in state.observations):
                            reason = "invalid_action_after_repair"
                        state.trajectory.append("FINAL" if reason == "final_answer" else "ABSTAIN")
                        final = self._finish(state, action.answer, action.citations, reason,
                                             partial=(reason != "final_answer"))
                        break

                    call = action.tool_call.model_dump()
                    sig = canonical_signature(call["tool_name"], call.get("arguments") or {})

                    # Repeat-call / cycle circuit breaker (guarded only), checked BEFORE executing
                    if self.guarded:
                        with self.tracer.span("circuit_breaker.check", "CIRCUIT_BREAKER", trace_id=trace_id,
                                              pipeline=self.mode, query_id=query_id,
                                              **{"react.step": state.step_count, "tool.name": call["tool_name"]}) as bsp:
                            hit = detect_repeat_or_cycle(state.call_signatures, sig)
                            bsp.set("circuit_breaker.result", hit or "clear")
                        if hit:
                            state.breaker_events.append(hit)
                            state.trajectory.append("BREAKER")
                            final = self._honest_stop(state, f"{hit}_call_circuit_breaker" if hit == "repeat"
                                                      else "cycle_circuit_breaker")
                            break

                    if state.tool_calls >= self.max_tool_calls:
                        final = self._honest_stop(state, "max_tool_calls_reached")
                        break

                    state.tool_calls += 1
                    state.call_signatures.append(sig)
                    observation = self._execute_tool(call, state, trace_id)
                    state.observations.append(observation.model_dump())
                    state.trajectory.append(call["tool_name"])
                    state.scratchpad.append({"step": state.step_count, "action": sig,
                                             "observation": observation.content[:300]})

            root.set_many({"react.steps": state.step_count, "react.tool_calls": state.tool_calls,
                           "react.termination_reason": final.termination_reason,
                           "llm.token_count.total": state.tokens_used})

        return {
            "query_id": query_id, "trace_id": trace_id, "mode": self.mode, "final": final.model_dump(),
            "steps": state.step_count, "tool_calls": state.tool_calls, "executed_calls": state.executed_calls,
            "tokens": state.tokens_used, "cost_usd": state.cost_usd, "trajectory": state.trajectory,
            "observations": state.observations, "breaker_events": state.breaker_events,
            "blocked_events": state.blocked_events, "injections_sanitized": state.injections_sanitized,
            "repairs": state.repairs,
        }

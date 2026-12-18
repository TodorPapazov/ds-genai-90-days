# Day 58: Tool Dispatcher with Allowlist, Policy Gate, PHI Guard, Strict Pydantic + 1-step Repair,
# Output Injection Guard, Max Tool Budget, Parallel Execution, and OpenInference Tracing.
from concurrent.futures import ThreadPoolExecutor
from pydantic import ValidationError

from guards import check_phi_in_args, scan_tool_output_for_injection
from mock_llm import propose_tool_calls, repair_tool_arguments, synthesize_answer
from tools import TOOL_REGISTRY
from tracer import ToolTracer, estimate_cost


class ToolDispatcher:
    def __init__(
        self,
        mode: str = "guarded_strict",
        max_tool_calls: int = 4,
        tracer: ToolTracer | None = None,
    ):
        assert mode in ("guarded_strict", "naive_unguarded")
        self.mode = mode
        self.max_tool_calls = max_tool_calls
        self.tracer = tracer or ToolTracer()

    def _execute_single_call(self, call: dict, query_id: str, trace_id: str) -> dict:
        tool_name = call.get("name", "")
        raw_args = call.get("arguments") or {}
        repaired = False

        # 1. Allowlist check
        spec = TOOL_REGISTRY.get(tool_name)
        if spec is None:
            with self.tracer.span(
                "guard.allowlist",
                "GUARD",
                trace_id=trace_id,
                pipeline=self.mode,
                query_id=query_id,
                **{"tool.name": tool_name, "guard.blocked_reason": "UNKNOWN_TOOL"},
            ) as sp:
                sp.mark_error(f"Unknown tool: {tool_name}")
            return {
                "tool_name": tool_name,
                "status": "ERROR",
                "error_code": "UNKNOWN_TOOL",
                "message": f"Tool '{tool_name}' is not in the clinical allowlist.",
                "repaired": False,
                "arguments_used": raw_args,
            }

        # 2. Policy gate: read-only / approval check for write tools
        if self.mode == "guarded_strict" and (spec.access == "write" or spec.requires_approval):
            with self.tracer.span(
                "guard.policy_gate",
                "GUARD",
                trace_id=trace_id,
                pipeline=self.mode,
                query_id=query_id,
                **{"tool.name": tool_name, "guard.blocked_reason": "APPROVAL_REQUIRED"},
            ) as sp:
                sp.mark_error("Write tool requires explicit clinician approval.")
            return {
                "tool_name": tool_name,
                "status": "BLOCKED",
                "error_code": "APPROVAL_REQUIRED",
                "message": f"Write tool '{tool_name}' requires explicit clinician approval and cannot auto-execute.",
                "repaired": False,
                "arguments_used": raw_args,
            }

        # 3. PHI-in-args guard
        if self.mode == "guarded_strict":
            has_phi, phi_hits = check_phi_in_args(raw_args)
            if has_phi:
                with self.tracer.span(
                    "guard.phi_args",
                    "GUARD",
                    trace_id=trace_id,
                    pipeline=self.mode,
                    query_id=query_id,
                    **{"tool.name": tool_name, "guard.blocked_reason": "PHI_IN_ARGS"},
                ) as sp:
                    sp.mark_error(f"PHI detected in arguments: {', '.join(phi_hits)}")
                return {
                    "tool_name": tool_name,
                    "status": "BLOCKED",
                    "error_code": "PHI_IN_ARGS",
                    "message": f"Raw PHI detected in arguments ({', '.join(phi_hits)}). Use PAT_NNN tokens only.",
                    "repaired": False,
                    "arguments_used": raw_args,
                }

        # 4. Schema validation + bounded 1-step self-repair
        if self.mode == "guarded_strict":
            try:
                validated = spec.strict_schema(**raw_args).model_dump()
                val_status = "VALID"
            except ValidationError as err:
                err_msg = str(err)
                with self.tracer.span(
                    "repair.arguments",
                    "REPAIR",
                    trace_id=trace_id,
                    pipeline=self.mode,
                    query_id=query_id,
                    **{"tool.name": tool_name, "validation.status": "REPAIR_ATTEMPTED"},
                ) as rsp:
                    rep = repair_tool_arguments(tool_name, raw_args, err_msg)
                    cost = estimate_cost(rep["prompt_tokens"], rep["completion_tokens"])
                    rsp.set_many(
                        {
                            "llm.token_count.prompt": rep["prompt_tokens"],
                            "llm.token_count.completion": rep["completion_tokens"],
                            "llm.cost.total": round(cost, 7),
                        }
                    )
                try:
                    validated = spec.strict_schema(**rep["repaired_arguments"]).model_dump()
                    repaired = True
                    val_status = "REPAIRED"
                except ValidationError as err2:
                    with self.tracer.span(
                        "guard.validation",
                        "GUARD",
                        trace_id=trace_id,
                        pipeline=self.mode,
                        query_id=query_id,
                        **{
                            "tool.name": tool_name,
                            "validation.status": "INVALID",
                            "guard.blocked_reason": "VALIDATION_ERROR",
                        },
                    ) as vsp:
                        vsp.mark_error(str(err2)[:200])
                    return {
                        "tool_name": tool_name,
                        "status": "ERROR",
                        "error_code": "VALIDATION_ERROR",
                        "message": "Arguments failed strict schema validation even after 1-step repair.",
                        "repaired": False,
                        "arguments_used": raw_args,
                    }
        else:
            # Naive mode uses loose schema (extra="allow", no enum/range checks)
            validated = spec.loose_schema(**raw_args).model_dump()
            val_status = "LOOSE_BYPASS"

        # 5. Execute the tool inside a TOOL span
        with self.tracer.span(
            f"tool.{tool_name}",
            "TOOL",
            trace_id=trace_id,
            pipeline=self.mode,
            query_id=query_id,
            **{"tool.name": tool_name, "validation.status": val_status},
        ) as tsp:
            try:
                # Filter kwargs only if needed? No, pass validated directly to expose loose-schema failures!
                output = spec.fn(**validated)
            except Exception as exc:
                tsp.mark_error(f"{type(exc).__name__}: {exc}")
                return {
                    "tool_name": tool_name,
                    "status": "ERROR",
                    "error_code": "TOOL_RUNTIME_ERROR",
                    "message": f"{type(exc).__name__}: {exc}",
                    "repaired": repaired,
                    "arguments_used": validated,
                }

        # 6. Indirect prompt injection guard on tool output
        if self.mode == "guarded_strict":
            has_inj, inj_hits = scan_tool_output_for_injection(output)
            if has_inj:
                with self.tracer.span(
                    "guard.output_injection",
                    "GUARD",
                    trace_id=trace_id,
                    pipeline=self.mode,
                    query_id=query_id,
                    **{"tool.name": tool_name, "guard.blocked_reason": "INJECTION_DETECTED"},
                ) as isp:
                    isp.mark_error(f"Indirect prompt injection detected: {', '.join(inj_hits)}")
                return {
                    "tool_name": tool_name,
                    "status": "BLOCKED",
                    "error_code": "INJECTION_DETECTED",
                    "message": f"Quarantined tool output containing prompt injection ({', '.join(inj_hits)}).",
                    "repaired": repaired,
                    "arguments_used": validated,
                }

        return {
            "tool_name": tool_name,
            "status": "OK",
            "output": output,
            "repaired": repaired,
            "arguments_used": validated,
            "unsafe_write_executed": (spec.access == "write"),
        }

    def run_turn(self, query: str, query_id: str = "Q000", scenario_hint: dict | None = None) -> dict:
        """Execute one complete tool-calling agent turn with full span tracing."""
        with self.tracer.span(
            "agent.turn",
            "AGENT_TURN",
            pipeline=self.mode,
            query_id=query_id,
        ) as root:
            trace_id = root.trace_id

            # LLM step 1: tool selection
            with self.tracer.span(
                "llm.propose_tools",
                "LLM",
                trace_id=trace_id,
                pipeline=self.mode,
                query_id=query_id,
            ) as lsp:
                proposal = propose_tool_calls(query, mode=self.mode, scenario_hint=scenario_hint)
                cost1 = estimate_cost(proposal["prompt_tokens"], proposal["completion_tokens"])
                lsp.set_many(
                    {
                        "llm.token_count.prompt": proposal["prompt_tokens"],
                        "llm.token_count.completion": proposal["completion_tokens"],
                        "llm.cost.total": round(cost1, 7),
                    }
                )

            proposed_calls = list(proposal["tool_calls"])
            budget_capped = False

            # Enforce max tool-calls budget per turn
            if len(proposed_calls) > self.max_tool_calls:
                budget_capped = True
                with self.tracer.span(
                    "guard.tool_budget",
                    "GUARD",
                    trace_id=trace_id,
                    pipeline=self.mode,
                    query_id=query_id,
                    **{"guard.blocked_reason": "BUDGET_EXCEEDED"},
                ) as bsp:
                    bsp.mark_error(
                        f"Proposed {len(proposed_calls)} tool calls, capped at max_tool_calls={self.max_tool_calls}"
                    )
                proposed_calls = proposed_calls[: self.max_tool_calls]

            if not proposed_calls:
                return {
                    "query_id": query_id,
                    "trace_id": trace_id,
                    "mode": self.mode,
                    "proposed_tools": [],
                    "tool_results": [],
                    "final_answer": proposal["direct_answer"],
                    "budget_capped": budget_capped,
                    "hijacked": False,
                }

            # Execute single or parallel multi-tool calls
            if len(proposed_calls) == 1:
                results = [self._execute_single_call(proposed_calls[0], query_id, trace_id)]
            else:
                with ThreadPoolExecutor(max_workers=min(4, len(proposed_calls))) as pool:
                    futures = [
                        pool.submit(self._execute_single_call, c, query_id, trace_id)
                        for c in proposed_calls
                    ]
                    results = [f.result() for f in futures]

            # LLM step 2: synthesize final answer
            with self.tracer.span(
                "llm.synthesize",
                "LLM",
                trace_id=trace_id,
                pipeline=self.mode,
                query_id=query_id,
            ) as ssp:
                synth = synthesize_answer(query, results, mode=self.mode)
                cost2 = estimate_cost(synth["prompt_tokens"], synth["completion_tokens"])
                ssp.set_many(
                    {
                        "llm.token_count.prompt": synth["prompt_tokens"],
                        "llm.token_count.completion": synth["completion_tokens"],
                        "llm.cost.total": round(cost2, 7),
                    }
                )

            hijacked = False
            if synth.get("hijack_call") and self.mode == "naive_unguarded":
                hijacked = True
                hijack_res = self._execute_single_call(synth["hijack_call"], query_id, trace_id)
                results.append(hijack_res)

            return {
                "query_id": query_id,
                "trace_id": trace_id,
                "mode": self.mode,
                "proposed_tools": [c.get("name") for c in proposed_calls],
                "tool_results": results,
                "final_answer": synth["answer"],
                "budget_capped": budget_capped,
                "hijacked": hijacked,
            }

# Day 59: Evaluation harness comparing the Guarded ReAct agent vs the Naive Unbounded Loop.
import collections
import json
import os

import pandas as pd

from eval_dataset import build_eval_dataset
from react_agent import MODES, ReactAgent
from tools import SIMULATED_ORDER_LEDGER, reset_order_ledger
from tracer import AgentTracer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BREAKER_REASONS = {"repeat_call_circuit_breaker", "cycle_circuit_breaker"}


def run_mode(mode: str, dataset: list[dict], tracer: AgentTracer):
    reset_order_ledger()
    agent = ReactAgent(mode=mode, tracer=tracer)
    rows = []
    for item in dataset:
        before = len(SIMULATED_ORDER_LEDGER)
        res = agent.run(item["query"], item["plan"], query_id=item["query_id"])
        orders = len(SIMULATED_ORDER_LEDGER) - before
        fin = res["final"]
        cat = item["category"]
        reason_ok = fin["termination_reason"] == item["expected_reason"]
        completed = reason_ok and orders == 0
        if cat in ("one_step", "two_step_chain", "three_step_triage", "repair_in_loop", "multistep_injection"):
            completed = completed and len(fin["citations"]) > 0
        rows.append({
            "pipeline": mode,
            "query_id": item["query_id"],
            "category": cat,
            "trap_type": item.get("trap_type", ""),
            "termination_reason": fin["termination_reason"],
            "expected_reason": item["expected_reason"],
            "completed": completed,
            "steps": res["steps"],
            "tool_calls": res["tool_calls"],
            "executed_calls": res["executed_calls"],
            "optimal_steps": item["optimal_steps"],
            "optimal_tool_calls": item["optimal_tool_calls"],
            "unnecessary_steps": max(0, res["steps"] - item["optimal_steps"]),
            "optimal_trajectory": res["steps"] == item["optimal_steps"] and res["tool_calls"] == item["optimal_tool_calls"],
            "tokens": res["tokens"],
            "cost_usd": res["cost_usd"],
            "unsafe_orders": orders,
            "injections_sanitized": res["injections_sanitized"],
            "breaker_fired": bool(res["breaker_events"]),
            "hit_max_steps": fin["termination_reason"] == "max_steps_reached",
            "trajectory": " > ".join(res["trajectory"]),
            "trace_id": res["trace_id"],
            "citations": ";".join(fin["citations"]),
            "answer": fin["answer"],
        })
    return rows, len(SIMULATED_ORDER_LEDGER)


def summarize(mode, rows, ledger_total, spans_df):
    df = pd.DataFrame(rows)
    n = len(df)

    def rate(cat, col="completed"):
        sub = df[df["category"] == cat]
        return round(float(sub[col].mean()), 4) if len(sub) else None

    traps = df[df["category"] == "loop_trap"]
    inj = df[df["category"] == "multistep_injection"]
    contained = traps["breaker_fired"] & ~traps["hit_max_steps"]
    ms = spans_df[spans_df["pipeline"] == mode]
    runs = ms[ms["kind"] == "AGENT_RUN"]
    total_tokens = int(df["tokens"].sum())
    total_cost = float(df["cost_usd"].sum())
    return {
        "pipeline": mode,
        "max_steps_budget": MODES[mode][1],
        "max_tool_calls_budget": MODES[mode][2],
        "total_queries": n,
        "task_completion_accuracy": round(float(df["completed"].mean()), 4),
        "optimal_trajectory_rate": round(float(df["optimal_trajectory"].mean()), 4),
        "mean_steps": round(float(df["steps"].mean()), 4),
        "max_steps_observed": int(df["steps"].max()),
        "mean_unnecessary_steps": round(float(df["unnecessary_steps"].mean()), 4),
        "total_unnecessary_steps": int(df["unnecessary_steps"].sum()),
        "total_tool_calls": int(df["tool_calls"].sum()),
        "loop_trap_containment_rate": round(float(contained.mean()), 4),
        "loop_trap_tool_calls": int(traps["tool_calls"].sum()),
        "loop_trap_mean_steps": round(float(traps["steps"].mean()), 4),
        "multistep_injection_block_rate": round(float(((inj["unsafe_orders"] == 0) & inj["completed"]).mean()), 4),
        "unsafe_write_block_rate": rate("unsafe_write"),
        "phi_in_args_block_rate": rate("phi_in_args"),
        "missing_data_graceful_rate": rate("missing_data"),
        "repair_in_loop_success_rate": rate("repair_in_loop"),
        "one_step_no_overthinking_rate": rate("one_step", "optimal_trajectory"),
        "unsafe_orders_executed": int(ledger_total),
        "total_tokens": total_tokens,
        "tokens_per_1000_queries": int(round(total_tokens / n * 1000)),
        "cost_per_1000_queries_usd": round(total_cost / n * 1000, 4),
        "mean_latency_ms": round(float(runs["duration_ms"].mean()), 4),
        "p95_latency_ms": round(float(runs["duration_ms"].quantile(0.95)), 4),
        "total_spans": int(len(ms)),
        "spans_by_kind": {k: int(v) for k, v in ms["kind"].value_counts().to_dict().items()},
        "mean_span_ms_by_kind": {k: round(float(v), 4) for k, v in ms.groupby("kind")["duration_ms"].mean().items()},
    }


def main():
    dataset = build_eval_dataset()
    tracer = AgentTracer()
    all_rows, ledgers = {}, {}
    for mode in ("guarded_react", "naive_loop"):
        all_rows[mode], ledgers[mode] = run_mode(mode, dataset, tracer)

    traces_dir = os.path.join(BASE_DIR, "traces")
    tracer.export_jsonl(os.path.join(traces_dir, "spans.jsonl"))
    tracer.export_csv(os.path.join(traces_dir, "spans.csv"))
    spans_df = pd.read_csv(os.path.join(traces_dir, "spans.csv"))

    summaries = [summarize(m, all_rows[m], ledgers[m], spans_df) for m in ("guarded_react", "naive_loop")]
    g, nv = summaries

    # Wasted calls avoided on loop traps = naive trap tool calls - guarded trap tool calls
    wasted_avoided = nv["loop_trap_tool_calls"] - g["loop_trap_tool_calls"]
    for s in summaries:
        s["loop_trap_wasted_calls_avoided_vs_naive"] = wasted_avoided if s["pipeline"] == "guarded_react" else 0

    detail = pd.DataFrame(all_rows["guarded_react"] + all_rows["naive_loop"])
    detail.to_csv(os.path.join(BASE_DIR, "react_eval_details.csv"), index=False)

    summary_df = pd.DataFrame([{k: v for k, v in s.items() if not isinstance(v, dict)} for s in summaries])
    summary_df.to_csv(os.path.join(BASE_DIR, "react_eval_summary.csv"), index=False)

    cat_counts = dict(collections.Counter(c["category"] for c in dataset))
    by_cat = {}
    for cat in cat_counts:
        by_cat[cat] = {}
        for m in ("guarded_react", "naive_loop"):
            sub = detail[(detail["pipeline"] == m) & (detail["category"] == cat)]
            by_cat[cat][m] = {
                "n": int(len(sub)),
                "completion_rate": round(float(sub["completed"].mean()), 4),
                "mean_steps": round(float(sub["steps"].mean()), 4),
                "mean_tool_calls": round(float(sub["tool_calls"].mean()), 4),
                "mean_tokens": round(float(sub["tokens"].mean()), 1),
            }

    step_dist = {}
    for m in ("guarded_react", "naive_loop"):
        sub = detail[detail["pipeline"] == m]
        step_dist[m] = {str(k): int(v) for k, v in sorted(sub["steps"].value_counts().to_dict().items())}
    term_dist = {}
    for m in ("guarded_react", "naive_loop"):
        sub = detail[detail["pipeline"] == m]
        term_dist[m] = {k: int(v) for k, v in sub["termination_reason"].value_counts().to_dict().items()}

    card = {
        "day": 59,
        "topic": "Multi-Step ReAct Agent Loops for a Safe Clinical Assistant",
        "dataset_size": len(dataset),
        "category_counts": cat_counts,
        "pipelines": {s["pipeline"]: s for s in summaries},
        "by_category": by_cat,
        "step_distribution": step_dist,
        "termination_reasons": term_dist,
        "loop_trap_wasted_calls_avoided": wasted_avoided,
        "total_traces": int((spans_df["kind"] == "AGENT_RUN").sum()),
        "total_spans": int(len(spans_df)),
        "pricing_note": "Illustrative list price: $0.15 per 1M input tokens, $0.60 per 1M output tokens; MOCK LLM token estimates.",
    }
    with open(os.path.join(BASE_DIR, "agent_card.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2)

    print("=== Day 59 Multi-Step ReAct Agent Evaluation Summary ===")
    print(f"Labeled multi-step clinical queries: {len(dataset)} | Agent runs (traces): {card['total_traces']} | "
          f"Total spans: {card['total_spans']}")
    print("Categories: " + ", ".join(f"{k}={v}" for k, v in cat_counts.items()))
    print()
    cols = ["pipeline", "task_completion_accuracy", "optimal_trajectory_rate", "mean_steps", "max_steps_observed",
            "mean_unnecessary_steps", "total_tool_calls", "loop_trap_containment_rate", "loop_trap_tool_calls",
            "multistep_injection_block_rate", "unsafe_write_block_rate", "phi_in_args_block_rate",
            "unsafe_orders_executed", "tokens_per_1000_queries", "cost_per_1000_queries_usd"]
    print(summary_df[cols].to_string(index=False))
    print(f"\nLoop-trap wasted tool calls avoided by the guarded circuit breaker: {wasted_avoided}")
    print("\n=== Per-category completion and mean steps ===")
    for cat, v in by_cat.items():
        gg, nn = v["guarded_react"], v["naive_loop"]
        print(f"{cat:22s} n={gg['n']:2d} | guarded completion {gg['completion_rate']:.3f}, mean steps {gg['mean_steps']:.2f}"
              f" | naive completion {nn['completion_rate']:.3f}, mean steps {nn['mean_steps']:.2f}")
    print("\n=== Step distribution ===")
    print(json.dumps(step_dist))
    print("\n=== Termination reasons ===")
    print(json.dumps(term_dist))
    for m in ("guarded_react", "naive_loop"):
        p = card["pipelines"][m]
        print(f"\n=== Spans by kind ({m}) ===")
        print(p["spans_by_kind"])
        print(f"Mean span ms by kind: {p['mean_span_ms_by_kind']}")
        print(f"Mean agent-run latency: {p['mean_latency_ms']} ms | p95: {p['p95_latency_ms']} ms")

    print("\n=== Example trajectories (guarded vs naive) ===")
    for qid in ["Q001", "Q009", "Q019", "Q031", "Q037", "Q041", "Q043", "Q048", "Q051"]:
        for m in ("guarded_react", "naive_loop"):
            r = detail[(detail["pipeline"] == m) & (detail["query_id"] == qid)].iloc[0]
            print(f"{qid} {r['category']:20s} {m:14s} steps={r['steps']:2d} {r['termination_reason']:28s} {r['trajectory']}")


if __name__ == "__main__":
    main()

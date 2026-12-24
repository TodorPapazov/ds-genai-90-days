"""Day 64 pipeline: container audit + 12-factor/secret hygiene + three rollout scenarios.

Runs locally on the lesson box with the Python standard library (plus the Day 63
FastAPI app for probe checks). No Docker daemon, Kubernetes cluster, or Snowflake
account is used. Writes:
  container_audit.json, canary_rollout_log.csv, canary_summary.csv,
  release_gate.json, structured_logs.jsonl, run_output.txt
"""
from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

from canary_rollout import GATES, STAGES, REQUESTS_PER_STAGE, run_all
from config import load_settings, validate_secret_hygiene
from container_audit import run_audit
from logging_utils import JsonLogger, contains_phi, contains_secret, new_request_id

HERE = Path(__file__).resolve().parent


def probe_checks() -> dict:
    """Start the Day 63 FastAPI app with uvicorn on a local port and call /healthz and /readyz over HTTP."""
    import socket
    import subprocess
    import time
    import urllib.error
    import urllib.request

    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:hardened_app", "--host", "127.0.0.1",
                             "--port", str(port), "--log-level", "warning"], cwd=HERE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def get(path: str, rid: str):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"X-Request-ID": rid})
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode()), resp.headers.get("x-request-id")

    try:
        deadline = time.time() + 30
        while True:
            try:
                live = get("/healthz", "probe-live-001")
                break
            except (urllib.error.URLError, ConnectionError):
                if time.time() > deadline or proc.poll() is not None:
                    return {"available": False, "reason": "uvicorn did not start"}
                time.sleep(0.3)
        ready = get("/readyz", "probe-ready-001")
        return {
            "available": True,
            "method": "uvicorn subprocess on 127.0.0.1, HTTP GET",
            "healthz_status": live[0],
            "healthz_body": live[1],
            "readyz_status": ready[0],
            "readyz_body": ready[1],
            "healthz_request_id_echoed": live[2],
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def config_checks() -> dict:
    dockerfile = (HERE / "Dockerfile").read_text(encoding="utf-8")
    naive = (HERE / "naive_Dockerfile").read_text(encoding="utf-8")
    compose = (HERE / "docker-compose.yml").read_text(encoding="utf-8")
    good_env = {"APP_ENV": "production", "APP_VERSION": "2.1.0", "DEPLOY_STAGE": "canary-5",
                "CLINICAL_API_KEY": "runtime-injected-demo-value-0123"}
    hardened = validate_secret_hygiene(good_env, dockerfile, compose)
    naive_res = validate_secret_hygiene(good_env, naive, "")
    missing = validate_secret_hygiene({"APP_ENV": "production"}, dockerfile, compose)
    placeholder = validate_secret_hygiene({"CLINICAL_API_KEY": "changeme"}, dockerfile, compose)
    s = load_settings(good_env)
    return {
        "settings_public": s.public_dict(),
        "hardened_runtime_secret": hardened,
        "naive_dockerfile_secret": naive_res,
        "missing_secret_detected": missing,
        "placeholder_secret_detected": placeholder,
    }


def main() -> int:
    out = io.StringIO()

    def say(line: str = ""):
        print(line)
        out.write(line + "\n")

    say("Day 64: Containerizing and deploying the clinical agent API")
    say("Local run on the lesson box: static container audit + deterministic rollout simulation (no Docker daemon).")
    say("")

    # 1. Container audit
    audit = run_audit(HERE)
    cfg = config_checks()
    probes = probe_checks()
    audit["config_and_secret_hygiene"] = cfg
    audit["probe_checks_in_process"] = probes
    (HERE / "container_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    h, n = audit["hardened"], audit["naive"]
    say(f"Container security audit ({h['max_score']} controls):")
    say(f"  Hardened multi-stage image: {h['score']}/{h['max_score']} ({h['score_pct']}%), gate {audit['hardened_gate']}, final USER {h['final_user']}")
    say(f"  Naive single-stage image:   {n['score']}/{n['max_score']} ({n['score_pct']}%), gate {audit['naive_gate']}, final USER {n['final_user']}")
    say(f"  Naive failed controls: {', '.join(n['failed_controls'])}")
    say(f"  Secret hygiene: hardened Dockerfile+compose baked secrets = {cfg['hardened_runtime_secret']['baked_secret_count']}; "
        f"naive Dockerfile baked secrets = {cfg['naive_dockerfile_secret']['baked_secret_count']}")
    say(f"  Missing secret detected: {not cfg['missing_secret_detected']['ok']}; placeholder secret detected: {not cfg['placeholder_secret_detected']['ok']}")
    if probes.get("available"):
        say(f"  Live HTTP probes on Day 63 FastAPI app (uvicorn): /healthz {probes['healthz_status']}, /readyz {probes['readyz_status']}, "
            f"X-Request-ID echoed: {probes['healthz_request_id_echoed']}")
    else:
        say(f"  Live HTTP probes skipped: {probes.get('reason')}")
    say("")

    # 2. Rollout scenarios + structured logs
    results = run_all()
    log_buf = io.StringIO()
    logs: list[dict] = []
    log_rows = []
    for res in results:
        sc = res["summary"]["scenario"]
        logger = JsonLogger(version="v2.0-stable", stage="start", stream=log_buf, fixed_time="2026-12-24T12:00:00.000+00:00")
        logger.info(f"rollout started for scenario {sc}", request_id=new_request_id(f"{sc[:1]}-start"))
        stage_by_idx = {s["stage_index"]: s for s in res["stages"]}
        logged_stage_events = set()
        for r in res["requests"]:
            st = stage_by_idx[r.stage_index]
            stage_label = f"canary-{st['canary_weight_pct']}" if st["canary_weight_pct"] else "stable-after-rollback"
            rid = f"{sc[:1]}-{r.seq:04d}"
            patient = f"PAT_{((r.seq * 7) % 80) + 1:03d}"
            lg = JsonLogger(version=r.version, stage=stage_label, stream=log_buf, fixed_time="2026-12-24T12:00:00.000+00:00")
            if r.error:
                lg.error(f"clinical query failed for {patient}", request_id=rid, status=500, latency_ms=r.latency_ms)
            elif r.seq % 50 == 0:
                lg.info(f"clinical query served for {patient}", request_id=rid, status=200, latency_ms=r.latency_ms)
            if r.phi_leak:
                # The buggy candidate writes raw identifiers; the PHI-safe logger redacts them before writing.
                lg.warning(f"debug dump patient={patient} MRN: 4488123 contact 317-555-0142", request_id=rid)
            logs.extend(lg.records)
            if r.stage_index not in logged_stage_events and r is [x for x in res["requests"] if x.stage_index == r.stage_index][-1]:
                logged_stage_events.add(r.stage_index)
                ev = JsonLogger(version="v2.0-stable" if st["decision"] == "stable_after_rollback" else res["summary"]["candidate"], stage=stage_label, stream=log_buf,
                                fixed_time="2026-12-24T12:00:00.000+00:00")
                (ev.warning if st["decision"] == "rollback" else ev.info)(
                    f"stage decision: {st['decision']}", request_id=f"{sc[:1]}-stage-{r.stage_index}",
                    failed_gates=st["failed_gates"])
                logs.extend(ev.records)
            log_rows.append({
                "scenario": sc, "stage_index": r.stage_index, "canary_weight_pct": st["canary_weight_pct"],
                "request_seq": r.seq, "request_id": rid, "version": r.version,
                "served_by": "candidate" if r.is_canary else "stable",
                "latency_ms": r.latency_ms, "error": int(r.error),
                "phi_leak_attempt_redacted": int(r.phi_leak), "stage_decision": st["decision"],
            })

    with open(HERE / "canary_rollout_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        w.writeheader()
        w.writerows(log_rows)

    log_text = log_buf.getvalue()
    (HERE / "structured_logs.jsonl").write_text(log_text, encoding="utf-8")
    log_lines = [json.loads(l) for l in log_text.splitlines() if l.strip()]
    phi_in_logs = sum(1 for l in log_lines if contains_phi(json.dumps(l)))
    secrets_in_logs = sum(1 for l in log_lines if contains_secret(json.dumps(l)))
    redacted_lines = sum(1 for l in log_lines if "[REDACTED" in json.dumps(l))
    missing_fields = sum(1 for l in log_lines if not all(k in l for k in ("timestamp", "level", "message", "request_id", "version", "stage")))

    summaries = [res["summary"] for res in results]
    fields = [k for k in summaries[0].keys()]
    with open(HERE / "canary_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summaries)

    say(f"Rollout scenarios (stages {' -> '.join(str(s) + '%' for s in STAGES)}, {REQUESTS_PER_STAGE} simulated requests per stage):")
    say("  Gates: canary error rate <= 1.0%, canary p95 <= 150 ms, readiness probe pass >= 99%, PHI leaks == 0")
    stage_table = []
    for res in results:
        s = res["summary"]
        say("")
        say(f"  Scenario {s['scenario']} (candidate {s['candidate']}, strategy {s['strategy']}):")
        for st in res["stages"]:
            if st["decision"] == "stable_after_rollback":
                say(f"    stage {st['stage_index']}: stable v2.0 serves 100% after rollback")
                continue
            rr = "n/a" if st["readiness_pass_rate"] is None else f"{st['readiness_pass_rate']:.0%}"
            say(f"    stage {st['stage_index']} weight {st['canary_weight_pct']:>3}%: candidate reqs {st['canary_requests']:>4}, "
                f"errors {st['canary_errors']:>3} ({st['canary_error_rate']:.2%}), p95 {st['canary_p95_ms']} ms, "
                f"readiness {rr}, PHI leak attempts {st['canary_phi_leaks']} -> {st['decision']}"
                + (f" (failed: {', '.join(st['failed_gates'])})" if st["failed_gates"] else ""))
            stage_table.append({"scenario": s["scenario"], **{k: v for k, v in st.items() if k != "scenario"}})
        say(f"    => blast radius {s['blast_radius_requests']}/{s['total_requests']} requests ({s['blast_radius_pct']}%), "
            f"failed requests on buggy version {s['blast_failed_requests']}, overall error rate {s['overall_error_rate']:.2%}, "
            f"overall p95 {s['overall_p95_ms']} ms, PHI leak attempts {s['phi_leaks']}")
        say(f"    => final state {s['final_state']}; release gate {s['release_gate']} ({s['release_gate_reason']})")

    say("")
    say(f"Structured JSON logs: {len(log_lines)} lines, {missing_fields} missing required fields, "
        f"{redacted_lines} lines with redaction tokens, {phi_in_logs} lines containing PHI after redaction, "
        f"{secrets_in_logs} lines containing secrets")

    b = summaries[1]
    c = summaries[2]
    reduction = round(100.0 * (1 - b["blast_radius_requests"] / c["blast_radius_requests"]), 2)
    pipeline_ok = (audit["hardened_gate"] == "PASS" and audit["naive_gate"] == "FAIL"
                   and summaries[0]["release_gate"] == "PASS" and b["release_gate"] == "PASS"
                   and c["release_gate"] == "FAIL" and phi_in_logs == 0 and secrets_in_logs == 0 and missing_fields == 0)
    gate = {
        "day": 64,
        "gates": GATES,
        "stages_pct": STAGES,
        "requests_per_stage": REQUESTS_PER_STAGE,
        "container_audit": {"hardened_score": h["score"], "naive_score": n["score"], "max_score": h["max_score"],
                            "hardened_gate": audit["hardened_gate"], "naive_gate": audit["naive_gate"],
                            "naive_failed_controls": n["failed_controls"]},
        "scenarios": {s["scenario"]: s for s in summaries},
        "stage_details": stage_table,
        "blast_radius_reduction_canary_vs_naive_pct": reduction,
        "logging": {"lines": len(log_lines), "missing_required_fields": missing_fields,
                    "lines_with_redaction": redacted_lines, "phi_lines_after_redaction": phi_in_logs,
                    "secret_lines": secrets_in_logs},
        "pipeline_release_decision": "PASS" if pipeline_ok else "FAIL",
        "execution": "local lesson box; static Dockerfile/compose audit and deterministic simulation; Docker, Kubernetes, and SPCS not executed",
    }
    (HERE / "release_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    say("")
    say(f"Blast radius reduction, hardened canary vs naive direct deploy (buggy v2.2): {reduction}%")
    say(f"Pipeline release decision: {gate['pipeline_release_decision']}")
    (HERE / "run_output.txt").write_text(out.getvalue(), encoding="utf-8")
    return 0 if pipeline_ok else 1


if __name__ == "__main__":
    sys.exit(main())

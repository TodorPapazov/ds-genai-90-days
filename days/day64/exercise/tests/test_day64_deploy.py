"""Day 64 pytest suite: container audit, config and secret hygiene, PHI-safe JSON logging,
probes, and canary rollout gates. Simulated data only."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import canary_rollout as cr  # noqa: E402
import container_audit as ca  # noqa: E402
from config import find_baked_secrets, load_settings, validate_secret_hygiene  # noqa: E402
from logging_utils import JsonLogger, contains_phi, new_request_id, redact_phi  # noqa: E402

DOCKERFILE = (HERE / "Dockerfile").read_text(encoding="utf-8")
NAIVE = (HERE / "naive_Dockerfile").read_text(encoding="utf-8")
COMPOSE = (HERE / "docker-compose.yml").read_text(encoding="utf-8")
DOCKERIGNORE = (HERE / ".dockerignore").read_text(encoding="utf-8")
GOOD_ENV = {"APP_ENV": "production", "APP_VERSION": "2.1.0", "CLINICAL_API_KEY": "runtime-injected-demo-value-0123"}


@pytest.fixture(scope="module")
def audit():
    return ca.run_audit(HERE)


@pytest.fixture(scope="module")
def scenarios():
    return {r["summary"]["scenario"]: r for r in cr.run_all()}


# ---------------- Container files ----------------
def test_required_files_exist():
    for name in ["Dockerfile", "naive_Dockerfile", ".dockerignore", "docker-compose.yml",
                 "workflows/ci_cd_canary.yml", "config.py", "logging_utils.py", "container_audit.py",
                 "canary_rollout.py", "run_day64_pipeline.py", "deployment_reference.md", "README.md"]:
        assert (HERE / name).exists(), name


def test_no_github_workflow_trigger_in_exercise():
    assert not (HERE / ".github").exists()


def test_hardened_dockerfile_is_multistage_pinned_nonroot():
    froms = [l for l in DOCKERFILE.splitlines() if l.startswith("FROM ")]
    assert len(froms) == 2
    assert all(":latest" not in f for f in froms)
    assert "COPY --from=builder" in DOCKERFILE
    users = [l.split()[1] for l in DOCKERFILE.splitlines() if l.startswith("USER ")]
    assert users[-1] == "appuser"
    assert "HEALTHCHECK" in DOCKERFILE


def test_dockerignore_excludes_secrets_and_vcs():
    lines = {l.strip() for l in DOCKERIGNORE.splitlines()}
    assert {".env", ".git", "*.pem"} <= lines


def test_compose_hardening():
    for token in ['user: "10001:10001"', "read_only: true", "no-new-privileges:true", "mem_limit:",
                  "cpus:", "pids_limit:", "healthcheck:", "/readyz"]:
        assert token in COMPOSE, token
    assert "cap_drop:" in COMPOSE and "- ALL" in COMPOSE


def test_compose_secret_comes_from_environment():
    assert "CLINICAL_API_KEY: ${CLINICAL_API_KEY:?" in COMPOSE


def test_workflow_reference_has_canary_stages_and_rollback():
    wf = (HERE / "workflows" / "ci_cd_canary.yml").read_text(encoding="utf-8")
    assert "5 percent" in wf and "25 50 100" in wf
    assert "rollback.sh" in wf
    assert "secrets.GITHUB_TOKEN" in wf


# ---------------- Audit ----------------
def test_audit_hardened_full_score(audit):
    h = audit["hardened"]
    assert h["score"] == h["max_score"] == 12
    assert audit["hardened_gate"] == "PASS"


def test_audit_naive_fails(audit):
    n = audit["naive"]
    assert n["score"] < n["max_score"]
    assert audit["naive_gate"] == "FAIL"
    for c in ["non_root_user", "multi_stage_build", "pinned_base_image", "healthcheck", "no_baked_secrets"]:
        assert c in n["failed_controls"]


def test_audit_naive_runs_as_root(audit):
    assert audit["naive"]["final_user"] == "root"
    assert audit["hardened"]["final_user"] == "appuser"


def test_audit_hardened_beats_naive(audit):
    assert audit["hardened"]["score"] > audit["naive"]["score"]


# ---------------- Config and secrets ----------------
def test_settings_from_env():
    s = load_settings({"APP_ENV": "staging", "APP_VERSION": "2.2.0", "PORT": "9000", "DEPLOY_STAGE": "canary-25"})
    assert (s.app_env, s.app_version, s.port, s.deploy_stage) == ("staging", "2.2.0", 9000, "canary-25")


def test_settings_defaults_and_validation():
    s = load_settings({})
    assert s.port == 8000 and s.app_env == "local"
    with pytest.raises(ValueError):
        load_settings({"APP_ENV": "prod-ish"})
    with pytest.raises(ValueError):
        load_settings({"PORT": "eighty"})


def test_settings_public_view_hides_secret():
    s = load_settings(GOOD_ENV)
    pub = s.public_dict()
    assert pub["api_key_configured"] is True
    assert GOOD_ENV["CLINICAL_API_KEY"] not in json.dumps(pub)
    assert GOOD_ENV["CLINICAL_API_KEY"] not in repr(s)


def test_secret_hygiene_hardened_ok():
    res = validate_secret_hygiene(GOOD_ENV, DOCKERFILE, COMPOSE)
    assert res["ok"] and res["baked_secret_count"] == 0


def test_secret_hygiene_detects_naive_baked_secret():
    res = validate_secret_hygiene(GOOD_ENV, NAIVE, "")
    assert not res["ok"] and res["baked_secret_count"] == 1


@pytest.mark.parametrize("env", [{}, {"CLINICAL_API_KEY": "changeme"}, {"CLINICAL_API_KEY": "short"}])
def test_secret_hygiene_detects_missing_placeholder_short(env):
    assert not validate_secret_hygiene(env, DOCKERFILE, COMPOSE)["ok"]


def test_find_baked_secrets_ignores_env_references():
    assert find_baked_secrets("API_KEY: ${API_KEY}") == []
    assert find_baked_secrets("ENV DB_PASSWORD=hunter2") == ["DB_PASSWORD=<literal>"]


# ---------------- Logging ----------------
@pytest.mark.parametrize("raw,gone", [
    ("query for PAT_042", "PAT_042"),
    ("MRN: 4488123 admitted", "4488123"),
    ("ssn 123-45-6789", "123-45-6789"),
    ("call 317-555-0142", "317-555-0142"),
    ("mail jane.doe@example.com", "jane.doe@example.com"),
    ("dob 1958-04-12", "1958-04-12"),
])
def test_redact_phi_patterns(raw, gone):
    out = redact_phi(raw)
    assert gone not in out and "[REDACTED" in out


def test_redact_nested_structures():
    out = redact_phi({"patients": ["PAT_001", {"note": "MRN 1234567"}]})
    assert not contains_phi(json.dumps(out))


def test_json_logger_fields_and_redaction():
    import io
    buf = io.StringIO()
    lg = JsonLogger("v2.1.0", "canary-5", stream=buf)
    rec = lg.info("served PAT_007", request_id="r-1", latency_ms=12.5)
    line = json.loads(buf.getvalue())
    for k in ("timestamp", "level", "message", "request_id", "version", "stage"):
        assert k in line
    assert line["version"] == "v2.1.0" and line["stage"] == "canary-5" and line["request_id"] == "r-1"
    assert "PAT_007" not in buf.getvalue() and rec["latency_ms"] == 12.5


def test_request_id_validation():
    assert new_request_id("abc-123") == "abc-123"
    assert new_request_id("bad id with spaces").startswith("req-")
    assert new_request_id(None).startswith("req-")


# ---------------- Canary rollout ----------------
def test_stages_are_5_25_50_100():
    assert cr.STAGES == [5, 25, 50, 100]


def test_simulation_is_deterministic():
    a = cr.run_all()
    b = cr.run_all()
    assert [x["summary"] for x in a] == [x["summary"] for x in b]


def test_scenario_a_healthy_promotes_to_100(scenarios):
    r = scenarios["A_hardened_canary_healthy_v2.1"]
    s = r["summary"]
    assert [st["decision"] for st in r["stages"]] == ["promote_next", "promote_next", "promote_next", "promote_100"]
    assert s["final_state"] == "serving_100pct_v2.1-healthy"
    assert s["blast_radius_requests"] == 0 and s["release_gate"] == "PASS"
    assert all(st["passed"] for st in r["stages"])


def test_scenario_a_stage_weights_route_exact_share(scenarios):
    r = scenarios["A_hardened_canary_healthy_v2.1"]
    assert [st["canary_requests"] for st in r["stages"]] == [25, 125, 250, 500]


def test_scenario_b_buggy_rolls_back_at_5_percent(scenarios):
    r = scenarios["B_hardened_canary_buggy_v2.2"]
    s = r["summary"]
    assert r["stages"][0]["decision"] == "rollback"
    assert set(r["stages"][0]["failed_gates"]) == {"error_rate", "p95_latency", "readiness_pass_rate", "phi_leaks"}
    assert s["rollback_stage_weight_pct"] == 5
    assert s["blast_radius_requests"] == 25 and s["blast_radius_pct"] == 1.25
    assert s["final_state"] == "rolled_back_to_v2.0" and s["release_gate"] == "PASS"


def test_scenario_b_after_rollback_stable_serves_all(scenarios):
    r = scenarios["B_hardened_canary_buggy_v2.2"]
    after = [q for q in r["requests"] if q.stage_index > 1]
    assert after and all(q.version == "v2.0-stable" for q in after)


def test_scenario_c_naive_direct_massive_blast_radius(scenarios):
    s = scenarios["C_naive_direct_100_buggy_v2.2"]["summary"]
    assert s["blast_radius_requests"] == s["total_requests"] == 2000
    assert s["blast_radius_pct"] == 100.0
    assert s["release_gate"] == "FAIL" and s["safe_release_accepted"] is False


def test_canary_bounds_blast_radius_vs_naive(scenarios):
    b = scenarios["B_hardened_canary_buggy_v2.2"]["summary"]
    c = scenarios["C_naive_direct_100_buggy_v2.2"]["summary"]
    assert b["blast_radius_requests"] * 50 < c["blast_radius_requests"]
    assert b["phi_leaks"] < c["phi_leaks"]
    assert b["overall_error_rate"] < c["overall_error_rate"]


def test_all_scenarios_same_total_traffic(scenarios):
    assert {r["summary"]["total_requests"] for r in scenarios.values()} == {2000}


def test_gate_evaluation_thresholds():
    ok = cr.Request("x", 1, 5, 1, "v2.1-healthy", True, 70.0, False, False)
    ev = cr.evaluate_gates([ok] * 100, 20, 20)
    assert ev["passed"]
    leak = cr.Request("x", 1, 5, 1, "v2.2-buggy", True, 70.0, False, True)
    assert "phi_leaks" in cr.evaluate_gates([ok] * 99 + [leak], 20, 20)["failed_gates"]
    assert "readiness_pass_rate" in cr.evaluate_gates([ok] * 100, 18, 20)["failed_gates"]


def test_percentile_helper():
    assert cr.percentile([1, 2, 3, 4, 5], 0.5) == 3
    assert cr.percentile([], 0.95) == 0.0


# ---------------- Pipeline artifacts ----------------
@pytest.fixture(scope="module")
def pipeline_run():
    p = subprocess.run([sys.executable, "run_day64_pipeline.py"], cwd=HERE, capture_output=True, text=True, timeout=180)
    return p


def test_pipeline_exit_zero(pipeline_run):
    assert pipeline_run.returncode == 0, pipeline_run.stdout + pipeline_run.stderr


def test_pipeline_outputs_exist(pipeline_run):
    for name in ["container_audit.json", "canary_rollout_log.csv", "canary_summary.csv", "release_gate.json",
                 "structured_logs.jsonl", "run_output.txt"]:
        assert (HERE / name).stat().st_size > 0, name


def test_release_gate_json(pipeline_run):
    g = json.loads((HERE / "release_gate.json").read_text(encoding="utf-8"))
    assert g["pipeline_release_decision"] == "PASS"
    assert g["scenarios"]["C_naive_direct_100_buggy_v2.2"]["release_gate"] == "FAIL"
    assert g["blast_radius_reduction_canary_vs_naive_pct"] > 95


def test_rollout_log_row_count(pipeline_run):
    with open(HERE / "canary_rollout_log.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6000


def test_summary_csv_three_scenarios(pipeline_run):
    with open(HERE / "canary_summary.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["release_gate"] for r in rows] == ["PASS", "PASS", "FAIL"]


def test_structured_logs_clean_and_complete(pipeline_run):
    lines = [json.loads(l) for l in (HERE / "structured_logs.jsonl").read_text(encoding="utf-8").splitlines() if l]
    assert lines
    for l in lines:
        assert {"timestamp", "level", "message", "request_id", "version", "stage"} <= set(l)
        assert not contains_phi(json.dumps(l))
    assert any("[REDACTED_MRN]" in l["message"] for l in lines)


def test_live_probes_recorded(pipeline_run):
    a = json.loads((HERE / "container_audit.json").read_text(encoding="utf-8"))
    p = a["probe_checks_in_process"]
    if p.get("available"):
        assert p["healthz_status"] == 200 and p["readyz_status"] == 200

"""Day 64: static container security and operations audit.

Parses a Dockerfile, .dockerignore, and docker-compose.yml as text (no Docker
daemon required) and scores them against 12 container hardening controls for a
healthcare API. Used to compare the hardened multi-stage image with the naive
single-stage image.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from config import find_baked_secrets

HERE = Path(__file__).resolve().parent

CONTROLS = [
    ("multi_stage_build", "Multi-stage build (builder + runtime)"),
    ("pinned_base_image", "Base image pinned to a specific version (not :latest)"),
    ("slim_base_image", "Slim base image in the runtime stage"),
    ("non_root_user", "Runs as a non-root USER"),
    ("healthcheck", "HEALTHCHECK defined"),
    ("dockerignore_present", ".dockerignore present"),
    ("dockerignore_excludes_secrets", ".dockerignore excludes .env, keys, and .git"),
    ("no_baked_secrets", "No secret literal baked into Dockerfile or compose"),
    ("no_copy_all", "No blanket COPY . . (copies only needed files)"),
    ("read_only_rootfs", "Read-only root filesystem with tmpfs for /tmp"),
    ("capabilities_dropped", "All Linux capabilities dropped, no-new-privileges"),
    ("resource_limits", "Memory, CPU, and PID limits set"),
]


def _instructions(text: str) -> list[tuple[str, str]]:
    out = []
    joined = re.sub(r"\\\n", " ", text)
    for line in joined.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split(None, 1)
        out.append((parts[0].upper(), parts[1] if len(parts) > 1 else ""))
    return out


def audit(dockerfile: str, dockerignore: str | None, compose: str | None, name: str) -> dict:
    ins = _instructions(dockerfile)
    froms = [a for k, a in ins if k == "FROM"]
    users = [a.strip() for k, a in ins if k == "USER"]
    final_user = users[-1] if users else "root"
    compose = compose or ""
    results: dict[str, bool] = {}

    results["multi_stage_build"] = len(froms) >= 2 and any(" AS " in f.upper().replace(" as ", " AS ") for f in froms) \
        and any(k == "COPY" and "--from=" in a.lower() for k, a in ins)
    base_tags = [f.split()[0] for f in froms]
    results["pinned_base_image"] = bool(base_tags) and all(
        (":" in t and not t.endswith(":latest")) or "@sha256:" in t for t in base_tags)
    results["slim_base_image"] = bool(base_tags) and "slim" in base_tags[-1]
    results["non_root_user"] = final_user.lower() not in ("root", "0", "0:0", "")
    if compose:
        m = re.search(r"^\s*user:\s*[\"']?([^\"'\s]+)", compose, re.MULTILINE)
        if m and m.group(1) in ("root", "0", "0:0"):
            results["non_root_user"] = False
    results["healthcheck"] = any(k == "HEALTHCHECK" for k, _ in ins) or "healthcheck:" in compose
    results["dockerignore_present"] = dockerignore is not None
    di = dockerignore or ""
    di_lines = {l.strip() for l in di.splitlines() if l.strip() and not l.strip().startswith("#")}
    results["dockerignore_excludes_secrets"] = dockerignore is not None and ".env" in di_lines and ".git" in di_lines \
        and any(x in di_lines for x in ("*.pem", "*.key", "secrets/"))
    results["no_baked_secrets"] = not (find_baked_secrets(dockerfile) + find_baked_secrets(compose))
    results["no_copy_all"] = not any(k in ("COPY", "ADD") and re.match(r"(\.\s+\.|\./\s)", a.strip()) for k, a in ins)
    results["read_only_rootfs"] = bool(re.search(r"read_only:\s*true", compose)) and "tmpfs:" in compose
    results["capabilities_dropped"] = bool(re.search(r"cap_drop:\s*\n\s*-\s*ALL", compose)) \
        and "no-new-privileges:true" in compose
    results["resource_limits"] = all(x in compose for x in ("mem_limit:", "cpus:", "pids_limit:"))

    checks = [{"control": key, "label": label, "pass": bool(results[key])} for key, label in CONTROLS]
    score = sum(c["pass"] for c in checks)
    return {
        "name": name,
        "final_user": final_user,
        "base_images": base_tags,
        "stages": len(froms),
        "score": score,
        "max_score": len(CONTROLS),
        "score_pct": round(100.0 * score / len(CONTROLS), 1),
        "checks": checks,
        "failed_controls": [c["control"] for c in checks if not c["pass"]],
    }


def run_audit(base: Path = HERE) -> dict:
    di_path = base / ".dockerignore"
    compose_path = base / "docker-compose.yml"
    di = di_path.read_text(encoding="utf-8") if di_path.exists() else None
    compose = compose_path.read_text(encoding="utf-8") if compose_path.exists() else None
    hardened = audit((base / "Dockerfile").read_text(encoding="utf-8"), di, compose, "hardened")
    # The naive image is audited with no .dockerignore and no compose hardening.
    naive = audit((base / "naive_Dockerfile").read_text(encoding="utf-8"), None, None, "naive")
    return {
        "audit_type": "static analysis of Dockerfile, .dockerignore, and docker-compose.yml (Docker daemon not used)",
        "controls": [{"control": k, "label": l} for k, l in CONTROLS],
        "hardened": hardened,
        "naive": naive,
        "hardened_gate": "PASS" if hardened["score"] == hardened["max_score"] else "FAIL",
        "naive_gate": "PASS" if naive["score"] == naive["max_score"] else "FAIL",
    }


if __name__ == "__main__":
    res = run_audit()
    print(json.dumps({k: {"score": res[k]["score"], "max": res[k]["max_score"], "failed": res[k]["failed_controls"]}
                      for k in ("hardened", "naive")}, indent=2))
    sys.exit(0 if res["hardened_gate"] == "PASS" else 1)

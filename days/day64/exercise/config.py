"""Day 64: 12-factor configuration and secret hygiene for the clinical agent API.

All settings come from environment variables (12-factor config). Secrets are read
from the environment only, are never given defaults in code, and are never
printed. Simulated data only.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Mapping

SECRET_ENV_NAMES = ("CLINICAL_API_KEY", "SNOWFLAKE_PASSWORD", "SNOWFLAKE_PRIVATE_KEY", "OPENAI_API_KEY")
SECRET_NAME_RE = re.compile(r"(KEY|SECRET|PASSWORD|TOKEN|PRIVATE)", re.IGNORECASE)
PLACEHOLDER_VALUES = {"", "changeme", "change-me", "placeholder", "your-key-here", "xxx"}
VALID_ENVS = ("local", "ci", "staging", "production")


@dataclass(frozen=True)
class Settings:
    app_env: str
    app_version: str
    deploy_stage: str
    log_level: str
    port: int
    readiness_dependency_ok: bool
    _api_key: str = field(repr=False, default="")

    @property
    def api_key_configured(self) -> bool:
        return bool(self._api_key)

    def public_dict(self) -> dict:
        """Safe view for logs and /readyz: never includes secret values."""
        return {
            "app_env": self.app_env,
            "app_version": self.app_version,
            "deploy_stage": self.deploy_stage,
            "log_level": self.log_level,
            "port": self.port,
            "api_key_configured": self.api_key_configured,
        }


def _as_bool(value: str, default: bool = True) -> bool:
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env
    app_env = env.get("APP_ENV", "local")
    if app_env not in VALID_ENVS:
        raise ValueError(f"APP_ENV must be one of {VALID_ENVS}")
    try:
        port = int(env.get("PORT", "8000"))
    except ValueError as exc:
        raise ValueError("PORT must be an integer") from exc
    return Settings(
        app_env=app_env,
        app_version=env.get("APP_VERSION", "2.1.0"),
        deploy_stage=env.get("DEPLOY_STAGE", "local"),
        log_level=env.get("LOG_LEVEL", "INFO").upper(),
        port=port,
        readiness_dependency_ok=_as_bool(env.get("READINESS_DEPENDENCY_OK", "true")),
        _api_key=env.get("CLINICAL_API_KEY", ""),
    )


def find_baked_secrets(text: str) -> list[str]:
    """Return Dockerfile/compose lines that assign a literal value to a secret-like name."""
    hits = []
    assign = re.compile(
        r"^\s*(?:ENV|ARG)?\s*([A-Za-z_][A-Za-z0-9_]*)\s*[=:]\s*[\"']?([^\s\"'#]+)", re.MULTILINE
    )
    for m in assign.finditer(text):
        name, value = m.group(1), m.group(2)
        if not SECRET_NAME_RE.search(name):
            continue
        if value.startswith("${") or value.startswith("$"):
            continue  # reference to a host/CI secret, not a baked value
        hits.append(f"{name}=<literal>")
    return hits


def validate_secret_hygiene(env: Mapping[str, str], dockerfile_text: str = "", compose_text: str = "") -> dict:
    """Check that secrets are supplied at runtime and not placeholders or baked into images."""
    problems = []
    key = env.get("CLINICAL_API_KEY", "")
    if key.strip().lower() in PLACEHOLDER_VALUES:
        problems.append("CLINICAL_API_KEY missing or placeholder")
    elif len(key) < 16:
        problems.append("CLINICAL_API_KEY shorter than 16 characters")
    baked = find_baked_secrets(dockerfile_text) + find_baked_secrets(compose_text)
    if baked:
        problems.append(f"secret literal baked into build/runtime config: {', '.join(baked)}")
    return {"ok": not problems, "problems": problems, "baked_secret_count": len(baked)}

# Day 43: shared pytest setup. Offline by default (scripted mock, no key, no cost).
#   pytest                                         mock client, prompt v43, all 40 golden notes
#   PROMPT_VERSION=v43_short pytest                same tests against the "tidied up" prompt (expect failures)
#   RUN_REAL_LLM=1 GOLDEN_LIMIT=5 pytest           real API (needs LLM_API_KEY or XAI_API_KEY in your env)
import json, os, sys
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import llm_client as lc  # noqa: E402
from extractor import extract  # noqa: E402
from schema_mock import SchemaAwareMock  # noqa: E402

REAL = os.environ.get("RUN_REAL_LLM") == "1" and bool(lc.api_key())
PROMPT = os.environ.get("PROMPT_VERSION", "v43")
LIMIT = int(os.environ.get("GOLDEN_LIMIT", "5" if REAL else "1000"))
GOLDEN = [json.loads(l) for l in open(HERE / "golden_set.jsonl") if l.strip()][:LIMIT]


def pytest_report_header(config):
    return f"day43 golden tests: client={'REAL ' + lc.MODEL if REAL else 'mock (scripted, not a model)'}, prompt={PROMPT}, notes={len(GOLDEN)}"


@pytest.fixture(scope="session")
def golden():
    return {g["note_id"]: g for g in GOLDEN}


@pytest.fixture(scope="session")
def results(golden):
    """Run the extractor once per golden note (schema + Pydantic + retry) and share the results."""
    client = lc.RealClient(lc.api_key()) if REAL else SchemaAwareMock()
    model = lc.MODEL if REAL else "mock-schema-model"
    return {nid: extract(client, g["note_text"], PROMPT, "schema_retry", model=model) for nid, g in golden.items()}

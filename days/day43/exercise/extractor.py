# Day 43: one function that turns a note into a VALIDATED DischargeExtract, or fails loudly.
#   mode "prompt_only"   no response_format, one try, json.loads only (the Day 42 way, for comparison)
#   mode "prompt_retry"  no response_format, Pydantic validation, retry with the errors (max 3 attempts)
#   mode "schema_retry"  response_format = JSON Schema from Pydantic + validation + retry (what we ship)
import json
from dataclasses import dataclass, field
from pydantic import ValidationError
import llm_client as lc
from schema import DischargeExtract, response_format, short_errors
from extract_prompts import PROMPTS, RETRY

MODES = {"prompt_only": "prompt only, 1 try", "prompt_retry": "prompt + Pydantic retry", "schema_retry": "JSON schema + Pydantic retry"}


@dataclass
class Result:
    obj: dict | None                       # validated fields (plus risk_flags), or None if every attempt failed
    attempts: int = 0
    errors: list = field(default_factory=list)   # one entry per failed attempt
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    first_try_valid: bool = False
    validated: bool = False                # True only if the final output passed DischargeExtract


def extract(client, note, prompt="v43", mode="schema_retry", max_attempts=3, model="mock-schema-model"):
    msgs = PROMPTS[prompt](note)
    rf = response_format() if mode == "schema_retry" else None
    tries = 1 if mode == "prompt_only" else max_attempts
    res = Result(None)
    for attempt in range(1, tries + 1):
        resp = lc.chat_with_retries(client, msgs, model=model, temperature=0, max_tokens=400, response_format=rf)
        text, u = resp["choices"][0]["message"]["content"], resp.get("usage", {})
        res.attempts, res.tokens_in, res.tokens_out = attempt, res.tokens_in + u.get("prompt_tokens", 0), res.tokens_out + u.get("completion_tokens", 0)
        res.cost += lc.cost_usd(u)
        if mode == "prompt_only":  # Day 42 style: keep whatever json.loads can read, no checks, no retry
            try:
                obj = json.loads(text)
                res.obj = obj if isinstance(obj, dict) else None
            except json.JSONDecodeError as e:
                res.errors.append(f"reply: Invalid JSON ({e.msg})")
            try:  # measured only, NOT enforced: would this reply have passed the contract?
                DischargeExtract.model_validate_json(text)
                res.validated = res.first_try_valid = True
            except ValidationError as e:
                if res.obj is not None:
                    res.errors.append(short_errors(e))
            return res
        try:
            res.obj = DischargeExtract.model_validate_json(text).model_dump()
            res.first_try_valid, res.validated = attempt == 1, True
            return res
        except ValidationError as e:
            err = short_errors(e)
            res.errors.append(err)
            # show the model its own reply and the exact errors, then ask again
            msgs = msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": RETRY.format(errors=err)}]
    return res

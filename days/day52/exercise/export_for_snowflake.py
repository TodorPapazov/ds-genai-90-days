# Day 52: write day52_requests.csv for the Snowflake reference (snowflake_cortex_cost_note.md). No connection needed.
# One row per SIMULATED request: the normalized question (exact cache key), the guard signature, the rule router's
# choice and the static-first prompt with the trimmed context, so AI_COMPLETE sees the same prompt as the local run.
import json
import pandas as pd
import serving as S
from cost_schema import ServingConfig
from day52_cost_eval import Env, traffic

env = Env(fast=True, quiet=True)
reqs, _ = traffic(env)
th = {t["config"]: t for t in json.load(open("cost_thresholds.json"))["thresholds"]}["ci-numpy"]
cfg = ServingConfig.model_validate(th["serving"])
rows = []
for r in reqs.itertuples():
    ctx, _ = env.context(r.text, cfg)
    msgs = S.messages_static_first(r.text, ctx)
    rows.append({"RID": r.rid, "INTENT": r.intent, "FORM": r.form, "QUESTION": r.text, "QUESTION_NORM": S.normalize_q(r.text),
                 "GUARD_SIG": "|".join(sorted(S.guard_signature(r.text))), "ROUTE": S.rules_router(r.text),
                 "PROMPT": msgs[0]["content"] + "\n\n" + msgs[1]["content"]})
pd.DataFrame(rows).to_csv("day52_requests.csv", index=False)
print(f"wrote day52_requests.csv: {len(rows)} requests, {pd.DataFrame(rows).QUESTION_NORM.nunique()} distinct normalized questions")

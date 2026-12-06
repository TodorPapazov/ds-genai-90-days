# Day 51: write the eval set as one CSV row per answer, with the full judge prompts, for loading into Snowflake.
# Runs locally, needs no connection and no credentials:  python export_for_snowflake.py  ->  day51_judge_items.csv
import pandas as pd
import judge as J
from day51_judge_eval import load_items

rows = []
for it in load_items():
    z = J.judge_messages(it["query"], it["ctx"], it["answer"])
    f = J.judge_messages(it["query"], it["ctx"], it["answer"], few_shot=True)
    rows.append({"ITEM_ID": it["item_id"], "QID": it["qid"], "VARIANT": it["variant"], "N_SENTENCES": len(it["answer"].sentences),
                 "PROMPT_ZERO": z[0]["content"] + "\n\n" + z[1]["content"], "PROMPT_FEW": f[0]["content"] + "\n\n" + f[1]["content"],
                 "GOLD_FAITHFUL": it["gold"]["faithful"], "GOLD_CITATION": it["gold"]["citation"], "GOLD_RELEVANT": it["gold"]["relevant"]})
pd.DataFrame(rows).to_csv("day51_judge_items.csv", index=False)
print(f"wrote day51_judge_items.csv: {len(rows)} rows")

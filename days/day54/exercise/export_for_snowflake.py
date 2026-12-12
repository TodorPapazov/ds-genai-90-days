# Day 54: write the DE-IDENTIFIED chunks and the Day 50 questions for the Snowflake reference (snowflake_cortex_rag_note.md).
# No Snowflake connection is needed to run this file. The vault (token -> original value) is NOT exported: it stays on
# your machine. Rules-only de-identification by default (add --ner to use spaCy if installed).
# Git-ignored outputs: chunks_deid.csv, questions.csv.
import sys
import pandas as pd
import rag as R
from rag_config import RAGConfig

cfg = RAGConfig.load("config.json")
if "--ner" not in sys.argv:
    cfg = cfg.with_(**{"deid.mode": "rules+prop"})
app = R.SafeRAG(cfg)
chunks = pd.DataFrame([{"CHUNK_ID": c["id"], "NOTE_ID": c["note_id"], "SECTION": c["section"], "CHUNK_TEXT": c["text"]}
                       for c in app.chunks])
chunks.to_csv("chunks_deid.csv", index=False)
q = app.queries.reset_index(drop=True)
pd.DataFrame({"QID": range(len(q)), "QUERY": q["query"], "KIND": q["kind"]}).to_csv("questions.csv", index=False)
print(f"wrote chunks_deid.csv ({len(chunks)} de-identified SIMULATED chunks, de-identification {app.deid_mode}) "
      f"and questions.csv ({len(q)} questions); the vault was not exported")

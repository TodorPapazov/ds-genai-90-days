"""Day 68: read-only clinical tools over the simulated tables, with a simulated failure mode."""
from __future__ import annotations

import pandas as pd

from sim_data import GUIDELINE_FOR_DX

READ_TOOLS = ["get_discharge_summary", "get_medications", "get_labs", "get_readmission_risk"]


class ToolError(Exception):
    pass


class ClinicalTools:
    def __init__(self, patients: pd.DataFrame):
        self.table = patients.set_index("patient_id").to_dict(orient="index")
        self.failure_rate = 0.0
        self.calls = 0
        self.errors = 0

    def _row(self, pid: str) -> dict:
        if pid not in self.table:
            raise ToolError("patient_not_found")
        return self.table[pid]

    def call(self, tool: str, pid: str, rng=None) -> dict:
        self.calls += 1
        if tool not in READ_TOOLS:
            self.errors += 1
            raise ToolError("tool_not_registered")
        row = self._row(pid)
        if rng is not None and rng.random() < self.failure_rate:
            self.errors += 1
            raise ToolError("clinical_lookup_timeout")
        if tool == "get_discharge_summary":
            return {"diagnosis": row["diagnosis"], "department": row["department"],
                    "followup": f"{row['followup_clinic']} in {row['followup_days']} days",
                    "guideline_id": GUIDELINE_FOR_DX.get(row["diagnosis"], "GL-GEN")}
        if tool == "get_medications":
            return {"medications": row["medications"]}
        if tool == "get_labs":
            return {"labs": f"creatinine {row['creatinine']} mg/dL; sodium {row['sodium']} mmol/L; "
                            f"hemoglobin {row['hemoglobin']} g/dL"}
        return {"risk": f"{row['readmission_risk']:.2f}", "band": row["risk_band"],
                "readmitted_30d": int(row["readmitted_30d"])}

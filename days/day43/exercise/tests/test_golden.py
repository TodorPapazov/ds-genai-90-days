# Day 43: prompt regression tests over the golden set. One test per note, plus floors for the whole run.
# A prompt edit that changes a value on any golden note fails here, before it ships.
import json
from pathlib import Path
import pytest
from conftest import GOLDEN

FIELDS = ["primary_diagnosis", "age", "length_of_stay_days", "lives_alone", "medications",
          "followup_booked", "followup_days", "followup_with"]
BASELINE = json.load(open(Path(__file__).resolve().parent.parent / "golden_baseline.json"))


def diff(want, got):
    out = {}
    for f in FIELDS:
        a, b = want[f], (got or {}).get(f)
        if f == "medications":
            a, b = sorted(a), sorted(b or [])
        if a != b or type(a) is not type(b):
            out[f] = {"expected": want[f], "got": (got or {}).get(f)}
    return out


@pytest.mark.parametrize("note_id", [g["note_id"] for g in GOLDEN])
def test_note_matches_golden(note_id, golden, results):
    r = results[note_id]
    assert r.obj is not None, f"no valid output after {r.attempts} attempts: {r.errors}"
    d = diff(golden[note_id]["expected"], r.obj)
    assert not d, f"note {note_id} ({golden[note_id]['case_type']}): {d}"


def test_every_output_is_valid(results):
    bad = [k for k, r in results.items() if r.obj is None]
    assert not bad, f"notes with no valid output: {bad}"


def test_field_accuracy_floors(golden, results):
    n = len(results)
    low = {}
    for f in FIELDS:
        acc = sum(1 for k, r in results.items() if r.obj and not diff({**golden[k]["expected"]}, r.obj).get(f)) / n
        if acc < BASELINE["field_floor"][f]:
            low[f] = f"{acc:.2f} < floor {BASELINE['field_floor'][f]}"
    assert not low, f"fields below their floor (golden_baseline.json): {low}"


def test_retry_budget(results):
    avg = sum(r.attempts for r in results.values()) / len(results)
    assert avg <= BASELINE["max_avg_attempts"], f"average attempts {avg:.2f} > budget {BASELINE['max_avg_attempts']}"

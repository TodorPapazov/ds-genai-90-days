# Day 43: run the golden set through the extractor and compare modes (and prompt versions).
#   python day43_structured_eval.py --mock                          3 modes, prompt v43, all 40 notes, offline (scripted mock)
#   python day43_structured_eval.py --mock --show 12                attempts and errors for one note in each mode
#   python day43_structured_eval.py --mock --modes schema_retry --prompts v43 v43_short    the regression check
#   python day43_structured_eval.py --modes schema_retry           real API if LLM_API_KEY / XAI_API_KEY is set (3 notes)
#   python day43_structured_eval.py --modes schema_retry --limit 40 real API, all notes
# Data is simulated. Do not send real patient notes to an API without your employer's approval and a BAA.
import argparse, csv, json
import llm_client as lc
from extractor import MODES, extract
from extract_prompts import PROMPTS
from schema_mock import SchemaAwareMock

FIELDS = ["primary_diagnosis", "age", "length_of_stay_days", "lives_alone", "medications",
          "followup_booked", "followup_days", "followup_with"]


def load_golden(path="golden_set.jsonl"):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def same(fld, want, got):
    if fld == "medications":
        return isinstance(got, list) and sorted(got) == sorted(want)
    if isinstance(want, bool) or isinstance(got, bool):
        return type(got) is type(want) and got == want
    return got == want and type(got) is type(want)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="force the offline scripted mock")
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--prompts", nargs="+", default=["v43"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--show", type=int, default=None, help="note id: print attempts and errors per mode")
    a = ap.parse_args()
    real = (not a.mock) and lc.api_key()
    model = lc.MODEL if real else "mock-schema-model"
    new_client = (lambda: lc.RealClient(lc.api_key())) if real else SchemaAwareMock
    gold = load_golden()

    if a.show is not None:
        g = next(x for x in gold if x["note_id"] == a.show)
        print(f"note {a.show} ({g['case_type']}): {g['note_text']}\n")
        for mode in a.modes:
            r = extract(new_client(), g["note_text"], a.prompts[0], mode, model=model)
            print(f"[{mode}] attempts = {r.attempts}, first try valid = {r.first_try_valid}")
            for i, e in enumerate(r.errors, 1):
                print(f"   attempt {i} failed: {e}")
            print(f"   final: {json.dumps(r.obj) if r.obj else 'None (no valid output)'}\n")
        return

    gold = gold[: a.limit or (len(gold) if not real else 3)]
    print(f"client = {'real' if real else 'mock (scripted, not a model)'} | model = {model} | notes = {len(gold)} | temperature = 0")
    print(f"price card = ${lc.PRICE_IN}/M input, ${lc.PRICE_OUT}/M output (estimate)\n")
    rows, summary = [], {}
    for p in a.prompts:
        for mode in a.modes:
            client = new_client()
            for g in gold:
                r = extract(client, g["note_text"], p, mode, model=model)
                row = {"prompt": p, "mode": mode, "note_id": g["note_id"], "case_type": g["case_type"],
                       "valid": int(r.validated), "first_try_valid": int(r.first_try_valid), "attempts": r.attempts,
                       "tokens_in": r.tokens_in, "tokens_out": r.tokens_out, "cost_usd": round(r.cost, 6),
                       "errors": " | ".join(r.errors), "risk_flags": " ".join((r.obj or {}).get("risk_flags", []))}
                for fld in FIELDS:
                    row[fld] = int(r.obj is not None and same(fld, g["expected"][fld], r.obj.get(fld)))
                rows.append(row)
            vr = [x for x in rows if x["prompt"] == p and x["mode"] == mode]
            n = len(vr)
            summary[f"{p}|{mode}"] = {
                "prompt": p, "mode": mode, "n": n, "first_try_valid": sum(x["first_try_valid"] for x in vr) / n,
                "valid": sum(x["valid"] for x in vr) / n, "avg_attempts": sum(x["attempts"] for x in vr) / n,
                "acc": {f: sum(x[f] for x in vr) / n for f in FIELDS},
                "all_fields_right": sum(all(x[f] for f in FIELDS) for x in vr) / n,
                "tokens_in": sum(x["tokens_in"] for x in vr), "tokens_out": sum(x["tokens_out"] for x in vr),
                "cost": sum(x["cost_usd"] for x in vr),
                "error_types": {k: sum(k in x["errors"] for x in vr) for k in
                                ["Invalid JSON", "Input should be a valid integer", "Field required",
                                 "Extra inputs are not permitted", "followup_booked is"]}}

    print(f"{'prompt':<9} {'mode':<29} {'1st ok':>6} {'valid':>5} {'tries':>5} {'diag':>5} {'age':>5} {'los':>5} "
          f"{'alone':>5} {'meds':>5} {'bookd':>5} {'days':>5} {'with':>5} {'all8':>5} {'tok in':>7} {'cost $':>7}")
    for s in summary.values():
        A = s["acc"]
        print(f"{s['prompt']:<9} {MODES[s['mode']]:<29} {s['first_try_valid']:>6.2f} {s['valid']:>5.2f} {s['avg_attempts']:>5.2f} "
              + " ".join(f"{A[f]:>5.2f}" for f in FIELDS) + f" {s['all_fields_right']:>5.2f} {s['tokens_in']:>7,} {s['cost']:>7.4f}")
    if len(a.prompts) > 1:  # regression view: same mode, two prompt versions, cell by cell
        old, new = a.prompts[0], a.prompts[1]
        for mode in a.modes:
            o = {x["note_id"]: x for x in rows if x["prompt"] == old and x["mode"] == mode}
            nw = {x["note_id"]: x for x in rows if x["prompt"] == new and x["mode"] == mode}
            fixed = sum(1 for k in o for f in FIELDS if not o[k][f] and nw[k][f])
            broke = [(k, f) for k in o for f in FIELDS if o[k][f] and not nw[k][f]]
            print(f"\n{old} -> {new} ({mode}): {fixed} cells fixed, {len(broke)} broken")
            if broke:
                print("  broken: " + ", ".join(f"note {k} {f}" for k, f in broke))
                print(f"  outputs still valid: {sum(nw[k]['valid'] for k in nw)}/{len(nw)}  <- validation passes, the values are wrong")
    with open("results_structured.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump({"client": "real" if real else "mock", "model": model, "summary": summary}, open("run_summary.json", "w"), indent=1)
    print("\nwrote results_structured.csv and run_summary.json")
    if not real:
        print("Note: mock = scripted rules, not an LLM. These numbers show how validation and retries work, not real model quality.")


if __name__ == "__main__":
    main()

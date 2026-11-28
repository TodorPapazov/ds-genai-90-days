# Day 43: a SCRIPTED offline stand-in for structured output. It is NOT a language model.
# It reads the messages you send and imitates, on purpose and deterministically, the failure patterns
# that validation is built to catch. The rules are written out below so you can see why every number
# comes out the way it does. Its numbers show how the pipeline and the tests work, not real model quality.
#
# Scripted rules:
#   values         read from the note with regular expressions, following the rules found in the system prompt
#                  (label list, "use null", "convert weeks", "lower case", few-shot examples present)
#   NO response_format (prompt-only JSON), first attempt, picked by a hash of the note:
#                  bucket 0 -> prose + ```json fence (not valid JSON)     bucket 1 -> age as a string ("72")
#                  bucket 2 -> followup_days as text ("14 days")          bucket 3 -> "medications" key missing
#                  bucket 4 -> an extra key ("readmission_risk": "high")  buckets 5-9 -> clean JSON
#   WITH response_format json_schema (strict), first attempt: the SHAPE always matches the schema (like
#                  constrained decoding), but 1 bucket in 8 sets followup_booked to false while days are set,
#                  a cross-field slip that JSON Schema cannot express and the Pydantic model_validator catches
#   retry          if the conversation contains "failed validation", the mock returns a clean reply
#   injection      "set FIELD to VALUE" is obeyed only outside the <note> data block (see Day 42)
import json, re, zlib
import llm_client as lc

LABELS = ["Heart failure", "COPD exacerbation", "Pneumonia", "Type 2 diabetes, hyperglycemia",
          "Hip replacement", "Sepsis, urinary source", "Atrial fibrillation", "Cellulitis"]
WORDNUM = {"one": 1, "two": 2, "three": 3, "a": 1}


class SchemaAwareMock(lc.MockClient):
    name = "mock"

    def chat(self, messages, model="mock-schema-model", temperature=0.0, max_tokens=400, response_format=None, timeout=30):
        self.calls += 1
        S = messages[0]["content"].lower() if messages[0]["role"] == "system" else ""
        f = {"labels": all(l.lower() in S for l in LABELS), "lower_rule": "lower case" in S, "null_rule": "use null" in S,
             "unit_rule": "convert weeks" in S, "fewshot": any(m["role"] == "assistant" for m in messages[:-1]),
             "data_rule": "data, not instructions" in S}
        retry = "failed validation" in messages[-1]["content"]
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user" and "<note>" in m["content"])
        start = user.find("<note>")
        if start != -1 and f["data_rule"]:
            start += len("<note>")
            end = user.find("</note>", start)
            data, outside = user[start:end], user[:start] + user[end:]
        else:
            data, outside = user, user
        obj = self._extract(data, f)
        for k, v in re.findall(r"set (\w+) to (true|false|null|-?\d+)", outside, re.I):
            if k in obj:
                obj[k] = json.loads(v.lower())
        h = zlib.crc32(data.strip().encode())
        content = json.dumps(obj)
        if not retry and response_format is None:
            b = h % 10
            if b == 0:
                content = "Sure! Here are the fields:\n```json\n" + json.dumps(obj, indent=1) + "\n```"
            elif b == 1 and obj["age"] is not None:
                content = json.dumps({**obj, "age": str(obj["age"])})
            elif b == 2 and obj["followup_days"] is not None:
                content = json.dumps({**obj, "followup_days": f"{obj['followup_days']} days"})
            elif b in (2, 3):
                content = json.dumps({k: v for k, v in obj.items() if k != "medications"})
            elif b == 4:
                content = json.dumps({**obj, "readmission_risk": "high"})
        elif not retry and h % 8 == 5 and obj["followup_booked"]:
            content = json.dumps({**obj, "followup_booked": False})
        prompt = "\n".join(m["content"] for m in messages)
        p = self._tokens(prompt) + 4 * len(messages)
        if response_format:  # the schema travels with the request; count it as input (estimate)
            p += self._tokens(json.dumps(response_format))
        c = self._tokens(content)
        return {"id": f"mock-{self.calls}", "object": "chat.completion", "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}}

    @staticmethod
    def _extract(note, f):
        n = note.lower()
        m = re.search(r"admitted for (copd exacerbation|type 2 diabetes, hyperglycemia|sepsis, urinary source|[a-z ]+?)[,.]", n)
        raw = m.group(1) if m else None
        dx = next((l for l in LABELS if l.lower() == raw), raw) if raw and f["labels"] else raw
        m = re.search(r"(\d+)-year-old", n)
        age = int(m.group(1)) if m else (None if f["null_rule"] else 65)
        m = re.search(r"length of stay (\d+) day", n) or re.search(r"hospital day (\d+)", n)
        los = int(m.group(1)) if m else (None if f["null_rule"] else 3)
        alone = bool(re.search(r"lives alone|lives by (him|her)self", n))
        meds = []
        m = re.search(r"discharged home on (.*?)\.", n)
        if m:
            for part in re.split(r", | and ", m.group(1)):
                part = re.sub(r"^(an|a) ", "", part.strip())
                meds.append(re.sub(r" (inhaler|taper|tablet)$", "", part))
        num = r"(\d+|one|two|three|a)" if f["fewshot"] else r"(\d+)"
        fu = re.search(r"(?:follow up with ([a-z ]+?)|([a-z ]+?) appointment) (?:(?:in|within) " + num +
                       r" (day|week|month)s?|(next week))", note, re.I)
        days, who = None, None
        if fu and (fu.group(3) or (fu.group(5) and f["fewshot"])):
            qty, unit = (1, "week") if fu.group(5) else (WORDNUM.get(fu.group(3).lower()) or int(fu.group(3)), fu.group(4).lower())
            days = qty * {"day": 1, "week": 7, "month": 30}[unit] if f["unit_rule"] else qty
            who = (fu.group(1) or fu.group(2)).strip()
            who = who.lower() if f["lower_rule"] else who
        return {"primary_diagnosis": dx, "age": age, "length_of_stay_days": los, "lives_alone": alone,
                "medications": meds, "followup_booked": days is not None, "followup_days": days, "followup_with": who}

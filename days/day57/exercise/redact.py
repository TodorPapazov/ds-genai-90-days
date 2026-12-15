# Day 57: keep PHI out of traces.
# A trace store is a second copy of your data: it is kept for weeks, searched by engineers and often hosted by a
# vendor. So the rule is the same as for prompts (Day 53): never log raw PHI.
#   1. instrument AFTER de-identification: framework spans (retriever, LLM) only ever see de-identified text
#   2. the root span logs a HASH of the raw question, never the text; re-identified output is never logged
#   3. a Redactor scrubs every string attribute with the Day 53 rules (ids, phones, dates, addresses, names)
#   4. an audit scans exported spans for the labeled identifiers of the SIMULATED notes (possible only in a lesson,
#      where you know the answer key) and counts what still leaks: those are de-identification misses
#   5. the strictest setting logs no text at all: ids, counts, hashes and timings (Tracer(log_content=False))
import re

import deid as D


class Redactor:
    """Rule-based scrub of one string. Pseudonym tokens ([NAME_1], [MRN_2]) are already safe and pass through."""

    def __init__(self, names=True):
        self.names = names

    def scrub(self, text):
        spans = D.merge([(a, b, t, src) for a, b, t, src in D.rule_spans(text, names=self.names)])
        if not spans:
            return text, 0
        out, last = [], 0
        for a, b, t, *_ in sorted(spans):
            if a < last:
                continue
            out += [text[last:a], f"[REDACTED_{t}]"]
            last = b
        out.append(text[last:])
        return "".join(out), len(spans)


class PHIAudit:
    """Counts labeled identifier strings (answer key of the SIMULATED corpus) inside exported span dicts."""

    def __init__(self, phi_values):
        vals = sorted({v for v in phi_values if len(v) >= 4}, key=len, reverse=True)
        self.pat = re.compile(r"(?<![\w/-])(" + "|".join(map(re.escape, vals)) + r")(?![\w/-])")

    def strings(self, obj):
        if isinstance(obj, str):
            yield obj
        elif isinstance(obj, dict):
            for v in obj.values():
                yield from self.strings(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                yield from self.strings(v)

    def scan_span(self, span_dict):
        """[(attribute key, leaked value)] for one span."""
        hits = []
        for k, v in span_dict.get("attributes", {}).items():
            for s in self.strings(v):
                hits += [(k, m.group(1)) for m in self.pat.finditer(s)]
        for e in span_dict.get("events", []):
            for s in self.strings(e):
                hits += [("event:" + e["name"], m.group(1)) for m in self.pat.finditer(s)]
        return hits

    def scan(self, span_dicts):
        rows = []
        for s in span_dicts:
            for k, v in self.scan_span(s):
                rows.append({"trace_id": s["trace_id"], "span": s["name"], "attribute": k, "value_len": len(v)})
        return rows

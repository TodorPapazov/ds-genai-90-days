# Day 46: chunking strategies for long clinical notes. numpy/pandas free, standard library only.
# Every strategy returns SPANS (start, end) into the original text, so each chunk is an exact slice of the note
# and we always know where it came from (metadata: note_id, chunk_no, section, start, end).
#   fixed_spans        every `size` characters, optional overlap (simple, cuts words and facts in half)
#   sentence_spans     pack whole sentences up to max_chars
#   paragraph_spans    split on blank lines; a paragraph that is too long is split by sentences
#   recursive_spans    like Snowflake SPLIT_TEXT_RECURSIVE_CHARACTER / LangChain: try "\n\n", then "\n", then " ", then ""
#   section_spans      split on clinical headers (HPI, ASSESSMENT, PLAN, DISCHARGE MEDICATIONS ...), never cross a header
import re

HEADER = re.compile(r"^([A-Z][A-Z0-9 /()\-]+):[ \t]*$", re.M)  # a line like "HOSPITAL COURSE:" on its own
SHORT = {"CHIEF COMPLAINT": "CC", "HISTORY OF PRESENT ILLNESS (HPI)": "HPI", "PAST MEDICAL HISTORY": "PMH",
         "HOSPITAL COURSE": "COURSE", "PHYSICAL EXAM AT DISCHARGE": "EXAM", "PERTINENT RESULTS": "RESULTS",
         "ASSESSMENT": "ASSESSMENT", "PLAN": "PLAN", "DISCHARGE MEDICATIONS": "MEDICATIONS", "ALLERGIES": "ALLERGIES",
         "FOLLOW-UP": "FOLLOW_UP"}


def est_tokens(text):
    return max(1, round(len(text) / 4))  # rough rule: about 4 characters per token in English


def sections(text):
    """[(label, start, end)] for each header block. Text before the first header is labeled 'HEADER'."""
    hs = list(HEADER.finditer(text))
    out = []
    if not hs or hs[0].start() > 0:
        out.append(("HEADER", 0, hs[0].start() if hs else len(text)))
    for i, m in enumerate(hs):
        end = hs[i + 1].start() if i + 1 < len(hs) else len(text)
        out.append((SHORT.get(m.group(1), m.group(1)), m.start(), end))
    return out


def section_at(secs, pos):
    for lab, s, e in secs:
        if s <= pos < e:
            return lab
    return secs[-1][0]


def _trim(text, spans):
    """Drop leading/trailing whitespace from each span and drop empty spans."""
    out = []
    for s, e in spans:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            out.append((s, e))
    return out


def fixed_spans(text, size=500, overlap=0):
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    step, out = size - overlap, []
    for s in range(0, len(text), step):
        out.append((s, min(s + size, len(text))))
        if s + size >= len(text):
            break
    return out


SENT = re.compile(r"(?<=[.!?])\s+|\n+")  # a sentence ends at . ! ? followed by space, or at a line break


def units(text, start=0, end=None, pattern=SENT):
    """Split text[start:end] into small units (sentences by default), returned as spans."""
    end = len(text) if end is None else end
    out, s = [], start
    for m in pattern.finditer(text, start, end):
        out.append((s, m.start()))
        s = m.end()
    out.append((s, end))
    return _trim(text, out)


def pack(spans, max_chars):
    """Merge consecutive unit spans while the merged chunk stays <= max_chars (a single long unit stays alone)."""
    out = []
    for s, e in spans:
        if out and e - out[-1][0] <= max_chars:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def sentence_spans(text, max_chars=500):
    return pack(units(text), max_chars)


def paragraph_spans(text, max_chars=1000):
    out = []
    for s, e in units(text, pattern=re.compile(r"\n\s*\n")):
        out += [(s, e)] if e - s <= max_chars else sentence_spans_range(text, s, e, max_chars)
    return out


def sentence_spans_range(text, s, e, max_chars):
    return pack(units(text, s, e), max_chars)


def recursive_spans(text, size=500, overlap=100, seps=("\n\n", "\n", " ", "")):
    """Recursive character splitting (the idea behind SPLIT_TEXT_RECURSIVE_CHARACTER): split on the first
    separator; any piece still longer than `size` is split again on the next separator. Then pieces are merged
    up to `size`, and each new chunk starts with up to `overlap` characters of pieces from the previous one."""
    def split(s, e, level):
        if e - s <= size:
            return [(s, e)]
        sep = seps[level]
        if sep == "":
            return [(i, min(i + size, e)) for i in range(s, e, size)]
        pieces, i = [], s
        while True:
            j = text.find(sep, i, e)
            if j == -1:
                pieces.append((i, e)); break
            pieces.append((i, j + len(sep))); i = j + len(sep)
        out = []
        for a, b in pieces:
            out += split(a, b, level + 1) if b - a > size else [(a, b)]
        return out

    pieces = split(0, len(text), 0)
    chunks, cur = [], []
    for p in pieces:
        if cur and p[1] - cur[0][0] > size:
            chunks.append((cur[0][0], cur[-1][1]))
            keep = []  # carry trailing pieces (whole pieces only) that fit in the overlap budget
            for q in reversed(cur):
                if cur[-1][1] - q[0] <= overlap and p[1] - q[0] <= size:
                    keep.insert(0, q)
                else:
                    break
            cur = keep
        cur.append(p)
    if cur:
        chunks.append((cur[0][0], cur[-1][1]))
    return _trim(text, chunks)


def section_spans(text, max_chars=800):
    """One chunk per clinical section; a section longer than max_chars is split by sentences INSIDE the section."""
    out = []
    for lab, s, e in sections(text):
        for a, b in ([(s, e)] if e - s <= max_chars else sentence_spans_range(text, s, e, max_chars)):
            out.append((a, b, lab))
    return [(a, b, lab) for (a, b), lab in zip(_trim(text, [(a, b) for a, b, _ in out]), [x[2] for x in out])]


def chunk_note(note_id, text, strategy, **kw):
    """Chunks with metadata. `embed_text` is what gets embedded; `text` is the exact slice shown to a reader or an LLM.
    header_prefix=True puts the section name in front (helps a chunk that lost its header, e.g. part 2 of a long section)."""
    secs = sections(text)
    header_prefix = kw.pop("header_prefix", False)
    if strategy == "whole":
        spans = [(0, len(text))]
    elif strategy == "fixed":
        spans = fixed_spans(text, **kw)
    elif strategy == "sentence":
        spans = sentence_spans(text, **kw)
    elif strategy == "paragraph":
        spans = paragraph_spans(text, **kw)
    elif strategy == "recursive":
        spans = recursive_spans(text, **kw)
    elif strategy == "section":
        spans = section_spans(text, **kw)
    else:
        raise ValueError(strategy)
    out = []
    for i, sp in enumerate(spans):
        s, e = sp[0], sp[1]
        lab = sp[2] if len(sp) == 3 else section_at(secs, s)
        t = text[s:e]
        out.append({"note_id": note_id, "chunk_no": i, "section": lab, "start": s, "end": e,
                    "position": round(s / len(text), 3), "n_chars": e - s, "est_tokens": est_tokens(t),
                    "text": t, "embed_text": (f"[{lab}] " + t) if header_prefix else t})
    return out

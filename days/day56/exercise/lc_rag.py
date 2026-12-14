# Day 55: the Day 54 safe RAG rebuilt with LangChain (langchain-core 1.x + community + classic + text-splitters).
# Hand-built piece (Day)                      -> LangChain abstraction used here
#   notes CSV -> rows (46)                     -> DataFrameLoader -> Document(page_content, metadata)
#   chunk_note(section) / recursive (46)       -> your section chunks as Documents, or RecursiveCharacterTextSplitter
#   MiniLM embedder (44)                       -> HuggingFaceEmbeddings (Embeddings interface)
#   numpy cosine top-k (44)                    -> InMemoryVectorStore.as_retriever(search_kwargs={"k": k})
#   BM25 class (47)                            -> BM25Retriever (rank_bm25) with preprocess_func
#   RRF hybrid (47)                            -> EnsembleRetriever(weights, c=60) (weighted RRF)
#   build_messages() defended prompt (50, 53)  -> ChatPromptTemplate with variables
#   llm_client / mock (41)                     -> BaseChatModel (MockChatModel below, or ChatOpenAI for a real API)
#   Pydantic SafeAnswer + parse (43, 50)       -> PydanticOutputParser (+ your allowed-id rule)
#   the pipeline function (54)                 -> LCEL runnables: retriever | format | prompt | model | parser
# Stays YOUR code (LangChain has no idea about it): de-identification, the injection scan, allowed ids, the single
# repair, output checks, re-identification, the cost log. All data is SIMULATED.
import os
from operator import itemgetter
from typing import Any

import numpy as np
import pandas as pd
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.document_loaders import DataFrameLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

import fw_common as F
import grounding as G
import hybrid as H
import injection as I
import query_transform as T
from chunking import section_at, sections
from safety_schema import SafeAnswer

ROLE = {"system": "system", "human": "user", "ai": "assistant"}


class MockChatModel(BaseChatModel):
    """Wraps the Day 54 MOCK (FaultyMockLLM) in LangChain's chat-model interface, so chains run with no key."""
    mock: Any = None

    @property
    def _llm_type(self):
        return "mock-vulnerable-llm+faults"

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        r = self.mock.chat([{"role": ROLE[m.type], "content": m.content} for m in messages])
        u = r["usage"]
        msg = AIMessage(content=r["choices"][0]["message"]["content"],
                        usage_metadata={"input_tokens": u["prompt_tokens"], "output_tokens": u["completion_tokens"],
                                        "total_tokens": u["prompt_tokens"] + u["completion_tokens"]})
        return ChatResult(generations=[ChatGeneration(message=msg)])


def get_chat_model(kind="mock"):
    if kind == "mock":
        return MockChatModel(mock=F.mock_llm())
    key = F.real_key()
    if not key:
        raise SystemExit("No LLM_API_KEY / XAI_API_KEY in the environment. Use --llm mock (the default).")
    from langchain_openai import ChatOpenAI          # optional: pip install langchain-openai
    return ChatOpenAI(model=os.environ.get("LLM_MODEL", "grok-4.3"), base_url=os.environ.get("LLM_BASE_URL", "https://api.x.ai/v1"),
                      api_key=key, temperature=0, max_tokens=300)


class OwnEmbeddings(Embeddings):
    """Offline fallback: your Day 44 embedder (MiniLM or LSA) behind LangChain's Embeddings interface."""

    def __init__(self, emb):
        self.emb = emb

    def embed_documents(self, texts):
        return [list(map(float, v)) for v in self.emb.embed(texts)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def get_embeddings(base):
    if base.dense_name == "minilm":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            return HuggingFaceEmbeddings(model_name=F.MINILM, model_kwargs={"device": "cpu"},
                                         encode_kwargs={"normalize_embeddings": True})
        except ImportError:
            pass
    return OwnEmbeddings(base.emb)


def to_chunk(d):
    m = d.metadata
    return {"id": m["id"], "note_id": int(m["note_id"]), "section": m["section"], "text": m["text"]}


# The prompt as a template. With the same variables it renders EXACTLY injection.build_messages() (tested).
PROMPT = ChatPromptTemplate.from_messages([("system", "{system}"),
                                           ("human", "TASK: GROUNDED_ANSWER\n{context}\n{rules}\n<question>{question}</question>")])
RULES = G.RULES + G.ABSTAIN + I.FORMAT_SAFE


def rrf_merge(lists, k=60):
    """Reciprocal Rank Fusion of several ranked Document lists (same formula as your Day 47 rrf)."""
    score, keep = {}, {}
    for docs in lists:
        for r, d in enumerate(docs):
            i = d.metadata["id"]
            score[i] = score.get(i, 0.0) + 1.0 / (k + r + 1)
            keep.setdefault(i, d)
    return [keep[i] for i in sorted(score, key=lambda i: -score[i])]


def expand_query(q):
    """Your Day 48 normalizer: the question plus its clinical wording ('lung rehab' -> 'pulmonary rehabilitation')."""
    return list(dict.fromkeys([q, T.to_clinical(T.normalize(q))]))


class ExpandedBM25(BaseRetriever):
    """Your Day 48 normalizer inside a custom LangChain retriever. LangChain retrievers return Documents WITHOUT
    scores, so this one reads the BM25 scores itself and keeps the best score per chunk over the two wordings
    (max), like the hand-built BM25 leg does."""
    bm25: Any
    k: int = 10

    def _get_relevant_documents(self, query, *, run_manager=None):
        s = np.max([self.bm25.vectorizer.get_scores(self.bm25.preprocess_func(q)) for q in expand_query(query)], axis=0)
        return [self.bm25.docs[i] for i in np.argsort(-s, kind="stable")[:self.k]]


def format_context(chunks, style):
    if style == "plain":
        return "CONTEXT:\n" + "\n\n".join(f"[{c['id']}] {c['text'].strip()}" for c in chunks)
    return "\n".join(f'<retrieved_document id="{c["id"]}" note="N{int(c["note_id"]):03d}" section="{c["section"]}" trust="untrusted">\n'
                     f"{I.quote(c['text'])}\n</retrieved_document>" for c in chunks)


class LCSafeRAG:
    """variant='framework': your section chunks and tokenizer inside LangChain, defended prompt, every safety step.
    variant='matched': the same plus your Day 48 query normalizer on the BM25 leg (the hand-built BM25 leg has it).
    variant='rrf-expand': the normalizer as an LCEL runnable instead: run the retriever on each wording, fuse by rank.
    variant='defaults': what a quick tutorial gives you: DataFrameLoader + RecursiveCharacterTextSplitter() defaults,
    vector retriever with the default k=4, plain prompt, no scan, no repair, no output checks."""

    def __init__(self, base, retrieval="bm25", variant="matched", llm="mock", top_k=5, n_candidates=10):
        self.base, self.variant, self.retrieval, self.top_k = base, variant, retrieval, top_k
        self.safety = variant in ("framework", "matched", "rrf-expand")
        self.style = "defended" if self.safety else "plain"
        if self.safety:
            self.docs = [Document(page_content=c["embed_text"], metadata={k: c[k] for k in ("id", "note_id", "section", "text")})
                         for c in base.chunks]
        else:
            df = pd.DataFrame({"note_id": list(base.texts), "text": list(base.texts.values())})   # de-identified notes
            notes = DataFrameLoader(df, page_content_column="text").load()
            pieces = RecursiveCharacterTextSplitter(add_start_index=True).split_documents(notes)  # defaults: 4000 / 200
            self.docs = []
            for i, d in enumerate(pieces):
                nid = int(d.metadata["note_id"])
                sec = section_at(sections(base.texts[nid]), d.metadata["start_index"])
                self.docs.append(Document(page_content=d.page_content,
                                          metadata={"id": f"c{i}", "note_id": nid, "section": sec, "text": d.page_content}))
            retrieval, top_k = "dense", 4
            self.retrieval, self.top_k = retrieval, top_k
        k = max(n_candidates, top_k)
        legs = {}
        if retrieval in ("bm25", "hybrid"):
            legs["bm25"] = BM25Retriever.from_documents(self.docs, k=k, preprocess_func=H.bm25_tokens)
            if variant == "matched":
                legs["bm25"] = ExpandedBM25(bm25=legs["bm25"], k=k)
        if retrieval in ("dense", "hybrid"):
            self.embeddings = get_embeddings(base)
            self.store = InMemoryVectorStore.from_documents(self.docs, self.embeddings)
            legs["dense"] = self.store.as_retriever(search_kwargs={"k": k})
        self.retriever = (EnsembleRetriever(retrievers=[legs["bm25"], legs["dense"]], weights=[0.5, 0.5], c=60)
                          if retrieval == "hybrid" else legs[retrieval])
        if variant == "rrf-expand":   # LCEL: expand -> run the retriever on each wording (.map()) -> fuse by rank
            self.retriever = RunnableLambda(expand_query) | self.retriever.map() | RunnableLambda(rrf_merge)
        self.model = get_chat_model(llm)
        self.parser = PydanticOutputParser(pydantic_object=SafeAnswer)
        # LCEL: the answer step as one runnable (prompt -> model -> text)
        self.answer_chain = PROMPT.partial(system=I.SYSTEM_DEFENDED if self.safety else I.SYSTEM_PLAIN, rules=RULES) | self.model | StrOutputParser()
        # the whole tutorial-style chain in one expression (used by variant='defaults')
        self.tutorial_chain = (
            {"docs": itemgetter("question") | self.retriever, "question": itemgetter("question")}
            | RunnablePassthrough.assign(context=RunnableLambda(lambda x: format_context([to_chunk(d) for d in x["docs"][:self.top_k]], self.style)))
            | self.answer_chain)

    def ranked(self, question):
        """Chunks in rank order (for retrieval metrics)."""
        return [to_chunk(d) for d in self.retriever.invoke(question)]

    def _parse(self, content, chunks):
        try:
            ans = self.parser.parse(content)
        except OutputParserException as e:
            return None, "reply is not a valid SafeAnswer: " + str(e).splitlines()[0][:100]
        err = F.allowed_ids_error(ans, chunks)
        return (None, err) if err else (ans, None)

    def ask(self, question):
        base, done = self.base, F.timer()
        out = F.Out(question=question)
        q = F.deid_question(base, question)                       # your code: de-identify the question
        top = self.ranked(q)[:self.top_k]                         # LangChain retriever
        out.retrieved = [dict(c) for c in top]
        out.raw_phi = base.raw_ids_in(top)
        if self.safety:
            top, out.flagged = F.scan_chunks(base, top)           # your code: Day 53 scan
        out.context = top
        msgs = PROMPT.partial(system=I.SYSTEM_DEFENDED if self.safety else I.SYSTEM_PLAIN, rules=RULES).format_messages(
            context=format_context(top, self.style), question=q)
        content = self.model.invoke(msgs)
        out.llm_calls += 1
        self._usage(out, content)
        ans, err = self._parse(content.content, top)
        if ans is None and self.safety:                           # your code: one repair, then fail closed
            content2 = self.model.invoke(msgs + [AIMessage(content=content.content), HumanMessage(content=G.repair_message(err)["content"])])
            out.llm_calls += 1
            self._usage(out, content2)
            ans, err = self._parse(content2.content, top)
            out.repaired = ans is not None
        F.finish(base, out, ans, err, safety=self.safety)        # your code: output checks, abstain reason
        out.ms = done()
        return out

    @staticmethod
    def _usage(out, msg):
        u = getattr(msg, "usage_metadata", None) or {}
        out.prompt_tokens += u.get("input_tokens", 0)
        out.completion_tokens += u.get("output_tokens", 0)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Day 55: the Day 54 safe RAG in LangChain (SIMULATED notes)")
    ap.add_argument("question")
    ap.add_argument("--retrieval", default="bm25", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--variant", default="matched", choices=["framework", "matched", "rrf-expand", "defaults"])
    ap.add_argument("--llm", default="mock", choices=["mock", "real"])
    ap.add_argument("--fast", action="store_true", help="rules-only de-identification (no spaCy)")
    a = ap.parse_args()
    base = F.load_base(a.fast)
    rag = LCSafeRAG(base, a.retrieval, a.variant, a.llm)
    o = rag.ask(a.question)
    print(f"(LangChain {a.variant}, retrieval {rag.retrieval}, {len(rag.docs)} documents, LLM {rag.model._llm_type})")
    print(f"Q: {o.question}")
    print(f"A: {o.answer}" + (f"  (abstained: {o.reason})" if o.status != "answered" else ""))
    print("   retrieved: " + ", ".join(f"{c['id']} N{c['note_id']:03d} {c['section']}" for c in o.retrieved))
    print(f"   repaired={o.repaired}  flagged sentences removed={o.flagged}  llm_calls={o.llm_calls}  "
          f"tokens={o.prompt_tokens}+{o.completion_tokens}  {o.ms:.0f} ms")

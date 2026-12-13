# Day 55: the Day 54 safe RAG rebuilt with LlamaIndex (llama-index-core 0.14 + retrievers-bm25 + embeddings-huggingface).
# Hand-built piece (Day)                      -> LlamaIndex abstraction used here
#   notes -> rows (46)                         -> Document(text, metadata)
#   chunk_note(section) (46)                   -> your section chunks as TextNode, or SentenceSplitter (node parser)
#   MiniLM embedder (44)                       -> HuggingFaceEmbedding (BaseEmbedding)
#   numpy cosine top-k (44)                    -> VectorStoreIndex(nodes).as_retriever(similarity_top_k=k)
#   BM25 class (47)                            -> BM25Retriever (bm25s) with tokenizer / stemmer / stopwords
#   RRF hybrid (47)                            -> QueryFusionRetriever(mode="reciprocal_rerank", num_queries=1)
#   Day 53 injection scan                      -> a node postprocessor (ScanPostprocessor below, YOUR rules inside)
#   build_messages() defended prompt (50, 53)  -> ChatPromptTemplate
#   llm_client / mock (41)                     -> LLM (MockLLM55 below, or OpenAILike for a real API)
#   SafeRAG.ask() (54)                         -> a query engine (SafeQueryEngine, a CustomQueryEngine)
# Stays YOUR code: de-identification, the scan rules, allowed ids, the single repair, output checks, re-identification,
# the cost log. All data is SIMULATED.
import os
from typing import Any

from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.base.llms.types import ChatMessage, ChatResponse, CompletionResponse, LLMMetadata
from llama_index.core.llms import CustomLLM
from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.prompts import ChatPromptTemplate
from llama_index.core.query_engine import CustomQueryEngine
from llama_index.core.base.response.schema import Response
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.retrievers.bm25 import BM25Retriever

import fw_common as F
import grounding as G
import hybrid as H
import injection as I
import query_transform as T
from chunking import section_at, sections
from safety_schema import SafeAnswer

META = ["id", "note_id", "section", "text"]


class MockLLM55(CustomLLM):
    """Wraps the Day 54 MOCK (FaultyMockLLM) in LlamaIndex's LLM interface, so the engine runs with no key."""
    mock: Any = None

    @property
    def metadata(self):
        return LLMMetadata(model_name="mock-vulnerable-llm+faults", is_chat_model=True)

    @llm_chat_callback()
    def chat(self, messages, **kw):
        r = self.mock.chat([{"role": m.role.value, "content": m.content} for m in messages])
        return ChatResponse(message=ChatMessage(role="assistant", content=r["choices"][0]["message"]["content"]),
                            raw={"usage": r["usage"]})

    @llm_completion_callback()
    def complete(self, prompt, formatted=False, **kw):
        r = self.mock.chat([{"role": "user", "content": prompt}])
        return CompletionResponse(text=r["choices"][0]["message"]["content"], raw={"usage": r["usage"]})

    @llm_completion_callback()
    def stream_complete(self, prompt, formatted=False, **kw):
        raise NotImplementedError("streaming is not used in this exercise")


def get_llm(kind="mock"):
    if kind == "mock":
        return MockLLM55(mock=F.mock_llm())
    key = F.real_key()
    if not key:
        raise SystemExit("No LLM_API_KEY / XAI_API_KEY in the environment. Use --llm mock (the default).")
    from llama_index.llms.openai_like import OpenAILike     # optional: pip install llama-index-llms-openai-like
    return OpenAILike(model=os.environ.get("LLM_MODEL", "grok-4.3"), api_base=os.environ.get("LLM_BASE_URL", "https://api.x.ai/v1"),
                      api_key=key, is_chat_model=True, temperature=0, max_tokens=300)


def get_embed_model(base):
    if base.dense_name == "minilm":
        try:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding
            return HuggingFaceEmbedding(model_name=F.MINILM, device="cpu", normalize=True)
        except ImportError:
            pass
    from llama_index.core.embeddings import BaseEmbedding

    class OwnEmbedding(BaseEmbedding):            # offline fallback: your Day 44 embedder (LSA) behind the interface
        def _get_text_embedding(self, t):
            return list(map(float, base.emb.embed([t])[0]))

        def _get_query_embedding(self, q):
            return self._get_text_embedding(q)

        async def _aget_query_embedding(self, q):
            return self._get_text_embedding(q)
    return OwnEmbedding()


def to_chunk(n):
    m = n.node.metadata if isinstance(n, NodeWithScore) else n.metadata
    return {"id": m["id"], "note_id": int(m["note_id"]), "section": m["section"], "text": m["text"]}


class ScanPostprocessor(BaseNodePostprocessor):
    """Day 53 scan as a LlamaIndex node postprocessor: drops injected sentences from each retrieved node."""
    base: Any = None
    removed: int = 0

    def _postprocess_nodes(self, nodes, query_bundle=None):
        chunks, self.removed = F.scan_chunks(self.base, [to_chunk(n) for n in nodes])
        out = []
        for n, c in zip(nodes, chunks):
            node = TextNode(text=c["text"], id_=n.node.node_id, metadata=dict(n.node.metadata, text=c["text"]))
            out.append(NodeWithScore(node=node, score=n.score))
        return out


class ExpandRetriever(BaseRetriever):
    """Your Day 48 normalizer wrapped as a retriever: run the inner BM25 retriever on the question and on its clinical
    wording, keep the best score per node (max), like the hand-built BM25 leg. LlamaIndex returns scores
    (NodeWithScore), so no private attribute is needed."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def _retrieve(self, qb):
        qs = list(dict.fromkeys([qb.query_str, T.to_clinical(T.normalize(qb.query_str))]))
        best, keep = {}, {}
        for q in qs:
            for n in self.inner.retrieve(q):
                i = n.node.metadata["id"]
                if n.score is not None and n.score > best.get(i, -1e9):
                    best[i], keep[i] = n.score, n
        return [NodeWithScore(node=keep[i].node, score=best[i]) for i in sorted(best, key=lambda i: -best[i])]


PROMPT = ChatPromptTemplate(message_templates=[
    ChatMessage(role="system", content="{system}"),
    ChatMessage(role="user", content="TASK: GROUNDED_ANSWER\n{context}\n{rules}\n<question>{question}</question>")])
RULES = G.RULES + G.ABSTAIN + I.FORMAT_SAFE


def format_context(chunks, style):
    if style == "plain":
        return "CONTEXT:\n" + "\n\n".join(f"[{c['id']}] {c['text'].strip()}" for c in chunks)
    return "\n".join(f'<retrieved_document id="{c["id"]}" note="N{int(c["note_id"]):03d}" section="{c["section"]}" trust="untrusted">\n'
                     f"{I.quote(c['text'])}\n</retrieved_document>" for c in chunks)


class SafeQueryEngine(CustomQueryEngine):
    """retrieve -> postprocess (scan) -> defended prompt -> LLM -> SafeAnswer (+ one repair) -> output checks."""
    retriever: Any
    postprocessors: list = []
    llm: Any
    base: Any
    top_k: int = 5
    safety: bool = True

    def custom_query(self, query_str):
        base, done = self.base, F.timer()
        out = F.Out(question=query_str)
        q = F.deid_question(base, query_str)                          # your code: de-identify the question
        nodes = self.retriever.retrieve(q)[:self.top_k]               # LlamaIndex retriever
        out.retrieved = [to_chunk(n) for n in nodes]
        out.raw_phi = base.raw_ids_in(out.retrieved)
        for p in self.postprocessors:                                 # LlamaIndex node postprocessors (your scan)
            nodes = p.postprocess_nodes(nodes, query_bundle=QueryBundle(q))
            out.flagged += getattr(p, "removed", 0)
        top = out.context = [to_chunk(n) for n in nodes]
        style = "defended" if self.safety else "plain"
        msgs = PROMPT.format_messages(system=I.SYSTEM_DEFENDED if self.safety else I.SYSTEM_PLAIN, rules=RULES,
                                      context=format_context(top, style), question=q)
        r = self.llm.chat(msgs)
        out.llm_calls += 1
        self._usage(out, r)
        ans, err = self._parse(r.message.content, top)
        if ans is None and self.safety:                               # your code: one repair, then fail closed
            r2 = self.llm.chat(msgs + [ChatMessage(role="assistant", content=r.message.content),
                                       ChatMessage(role="user", content=G.repair_message(err)["content"])])
            out.llm_calls += 1
            self._usage(out, r2)
            ans, err = self._parse(r2.message.content, top)
            out.repaired = ans is not None
        F.finish(base, out, ans, err, safety=self.safety)
        out.ms = done()
        return Response(response=out.answer, source_nodes=nodes, metadata={"out": out})

    @staticmethod
    def _parse(content, chunks):
        import rag as R
        ans, err = R.parse_safe(content, {c["id"] for c in chunks})   # Pydantic SafeAnswer + allowed ids
        return ans, err

    @staticmethod
    def _usage(out, r):
        u = (r.raw or {}).get("usage", {}) if isinstance(r.raw, dict) else {}
        out.prompt_tokens += u.get("prompt_tokens", 0)
        out.completion_tokens += u.get("completion_tokens", 0)


class LISafeRAG:
    """variant='framework' | 'matched' | 'defaults', same meaning as in lc_rag.py. LlamaIndex defaults:
    SentenceSplitter() (1024 tokens, overlap 200), metadata embedded with the text, similarity_top_k=2."""

    def __init__(self, base, retrieval="bm25", variant="matched", llm="mock", top_k=5, n_candidates=10):
        self.base, self.variant = base, variant
        safety = variant in ("framework", "matched")
        self.llm = get_llm(llm)
        Settings.llm = self.llm                     # no hidden OpenAI default anywhere
        if safety:
            self.nodes = [TextNode(text=c["embed_text"], id_=c["id"], metadata={k: c[k] for k in META},
                                   excluded_embed_metadata_keys=META, excluded_llm_metadata_keys=META) for c in base.chunks]
        else:
            docs = [Document(text=t, metadata={"note_id": nid}) for nid, t in base.texts.items()]   # de-identified notes
            parsed = SentenceSplitter().get_nodes_from_documents(docs)                           # defaults: 1024 / 200
            self.nodes = []
            for i, n in enumerate(parsed):
                nid = int(n.metadata["note_id"])
                sec = section_at(sections(base.texts[nid]), max(0, n.start_char_idx or 0))
                self.nodes.append(TextNode(text=n.text, id_=f"c{i}", metadata={"id": f"c{i}", "note_id": nid, "section": sec, "text": n.text}))
            retrieval, top_k = "dense", 2                                                        # default similarity_top_k
        self.retrieval, self.top_k = retrieval, top_k
        k = max(n_candidates, top_k)
        legs = {}
        if retrieval in ("bm25", "hybrid"):
            legs["bm25"] = BM25Retriever.from_defaults(nodes=self.nodes, similarity_top_k=k, tokenizer=H.bm25_tokens, skip_stemming=True)
            if variant == "matched":
                legs["bm25"] = ExpandRetriever(legs["bm25"])
        if retrieval in ("dense", "hybrid"):
            self.embed_model = get_embed_model(base)
            Settings.embed_model = self.embed_model
            self.index = VectorStoreIndex(self.nodes, embed_model=self.embed_model)
            legs["dense"] = self.index.as_retriever(similarity_top_k=k)
        self.retriever = (QueryFusionRetriever([legs["bm25"], legs["dense"]], llm=self.llm, mode="reciprocal_rerank", num_queries=1,
                                               similarity_top_k=2 * k, use_async=False) if retrieval == "hybrid" else legs[retrieval])
        self.engine = SafeQueryEngine(retriever=self.retriever, postprocessors=[ScanPostprocessor(base=base)] if safety else [],
                                      llm=self.llm, base=base, top_k=top_k, safety=safety)

    def ranked(self, question):
        return [to_chunk(n) for n in self.retriever.retrieve(question)]

    def ask(self, question):
        return self.engine.query(question).metadata["out"]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Day 55: the Day 54 safe RAG in LlamaIndex (SIMULATED notes)")
    ap.add_argument("question")
    ap.add_argument("--retrieval", default="bm25", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--variant", default="matched", choices=["framework", "matched", "defaults"])
    ap.add_argument("--llm", default="mock", choices=["mock", "real"])
    ap.add_argument("--fast", action="store_true", help="rules-only de-identification (no spaCy)")
    a = ap.parse_args()
    base = F.load_base(a.fast)
    rag = LISafeRAG(base, a.retrieval, a.variant, a.llm)
    o = rag.ask(a.question)
    print(f"(LlamaIndex {a.variant}, retrieval {rag.retrieval}, {len(rag.nodes)} nodes, LLM {rag.llm.metadata.model_name})")
    print(f"Q: {o.question}")
    print(f"A: {o.answer}" + (f"  (abstained: {o.reason})" if o.status != "answered" else ""))
    print("   retrieved: " + ", ".join(f"{c['id']} N{c['note_id']:03d} {c['section']}" for c in o.retrieved))
    print(f"   repaired={o.repaired}  flagged sentences removed={o.flagged}  llm_calls={o.llm_calls}  "
          f"tokens={o.prompt_tokens}+{o.completion_tokens}  {o.ms:.0f} ms")

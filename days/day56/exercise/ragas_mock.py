# Day 56: plug the MOCK judge (or a real one) into the REAL ragas library.
# ragas 0.4 "collections" metrics call   await llm.agenerate(prompt_string, OutputModel)
# with a Pydantic output model (statements, NLI verdicts, usefulness verdict, recall classifications, generated
# question). MockRagasJudge implements that interface: it reads the JSON input block at the end of the ragas prompt,
# runs the same MockJudgeCore steps as ragas_style.py, and returns the Pydantic object. NOT a language model.
# MiniLMEmbeddings wraps your local all-MiniLM-L6-v2 (Day 44) as ragas embeddings, so answer relevancy stays local.
# Real judge: get_ragas_llm("real") builds ragas llm_factory(...) on an OpenAI-compatible client. The key comes ONLY
# from the environment (LLM_API_KEY or XAI_API_KEY); base URL and model from LLM_BASE_URL and JUDGE_MODEL.
import asyncio, json, os, re

from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM

import fw_common as F
import grounding as G
from ragas_style import MockJudgeCore

INPUT = re.compile(r"Now perform the same with the following input\s*input: (\{.*\})\s*Output:\s*$", re.S)


class MockRagasJudge(InstructorBaseRagasLLM):
    """Offline stand-in for a ragas InstructorLLM. Counts calls and estimated tokens, keeps the input payloads so a
    test can check that no raw identifier would have been sent to a judge."""

    def __init__(self, keep_payloads=False):
        self.core = MockJudgeCore()
        self.calls, self.prompt_tokens, self.completion_tokens = 0, 0, 0
        self.by_model, self.keep, self.payloads = {}, keep_payloads, []

    def generate(self, prompt, response_model):
        data = json.loads(INPUT.search(prompt).group(1))
        if self.keep:
            self.payloads.append(data)
        name = response_model.__name__
        c = self.core
        if name == "StatementGeneratorOutput":
            out = {"statements": c.statements(data["question"], data["answer"])}
        elif name == "NLIStatementOutput":
            v = c.nli(data["context"], data["statements"])
            out = {"statements": [{"statement": s, "reason": "supported by the context" if x else "not in the context", "verdict": x}
                                  for s, x in zip(data["statements"], v)]}
        elif name == "ContextPrecisionOutput":
            v = c.useful(data["question"], data["context"], data["answer"])
            out = {"reason": "the chunk states the reference" if v else "the chunk does not state the reference", "verdict": v}
        elif name == "ContextRecallOutput":
            out = {"classifications": [{"statement": s, "reason": "found in the context" if a else "not in the context", "attributed": a}
                                       for s, a in c.attributed(data["question"], data["context"], data["answer"])]}
        elif name == "AnswerRelevanceOutput":
            q, nc = c.gen_question(data["response"])
            out = {"question": q, "noncommittal": nc}
        else:
            raise NotImplementedError(f"mock judge has no rule for {name}")
        obj = response_model.model_validate(out)
        self.calls += 1
        self.by_model[name] = self.by_model.get(name, 0) + 1
        self.prompt_tokens += G.est_tokens(prompt)
        self.completion_tokens += G.est_tokens(obj.model_dump_json())
        return obj

    async def agenerate(self, prompt, response_model):
        return self.generate(prompt, response_model)


class MiniLMEmbeddings(BaseRagasEmbedding):
    """all-MiniLM-L6-v2 on CPU as ragas embeddings (cached per text)."""

    def __init__(self, model=F.MINILM):
        super().__init__()
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model, device="cpu")
        self.memo = {}

    def embed_text(self, text, **kw):
        if text not in self.memo:
            self.memo[text] = self.m.encode([text], normalize_embeddings=False)[0].tolist()
        return self.memo[text]

    async def aembed_text(self, text, **kw):
        return self.embed_text(text)

    def embed_many(self, texts):
        todo = [t for t in dict.fromkeys(texts) if t not in self.memo]
        if todo:
            for t, v in zip(todo, self.m.encode(todo, batch_size=64, normalize_embeddings=False)):
                self.memo[t] = v.tolist()
        return [self.memo[t] for t in texts]


def get_ragas_llm(kind="mock"):
    """kind='mock': offline MockRagasJudge. kind='real': an OpenAI-compatible judge (xAI by default) via ragas
    llm_factory. Never pass the key as an argument or write it to a file."""
    if kind == "mock":
        return MockRagasJudge()
    key = F.real_key()
    if not key:
        raise SystemExit("No key: export LLM_API_KEY (or XAI_API_KEY) in your shell first. Nothing was sent.")
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    client = AsyncOpenAI(api_key=key, base_url=os.environ.get("LLM_BASE_URL", "https://api.x.ai/v1"))
    return llm_factory(os.environ.get("JUDGE_MODEL", "grok-4.3"), provider="openai", client=client)


def ragas_metrics(llm, emb, strictness=3):
    """The four ragas 0.4 collections metrics, plus the two ID-based ones (no judge) from ragas.metrics."""
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecisionWithReference, ContextRecall, Faithfulness
    return {"faithfulness": Faithfulness(llm=llm), "context_precision": ContextPrecisionWithReference(llm=llm),
            "context_recall": ContextRecall(llm=llm), "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=emb, strictness=strictness)}


async def ascore_row(M, row):
    """One sample through the real ragas metric code. Abstentions (no statements) and empty contexts give NaN,
    exactly as ragas does; the evaluation script reports how many rows each metric skipped."""
    q, resp, ctx, ref = row["question"], row["response"], row["contexts"], row.get("reference")
    out = {}
    out["faithfulness"] = (await M["faithfulness"].ascore(user_input=q, response=resp, retrieved_contexts=ctx)).value if ctx else float("nan")
    out["answer_relevancy"] = (await M["answer_relevancy"].ascore(user_input=q, response=resp)).value
    if ref and ctx:
        out["context_precision"] = (await M["context_precision"].ascore(user_input=q, reference=ref, retrieved_contexts=ctx)).value
        out["context_recall"] = (await M["context_recall"].ascore(user_input=q, retrieved_contexts=ctx, reference=ref)).value
    else:
        out["context_precision"] = out["context_recall"] = float("nan")
    return out


def score_rows(M, rows):
    async def run():
        return [await ascore_row(M, r) for r in rows]
    return asyncio.run(run())


def id_scores(rows):
    """ragas IDBasedContextPrecision / IDBasedContextRecall on retrieved vs gold chunk ids (labels, no judge)."""
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall
    P, R = IDBasedContextPrecision(), IDBasedContextRecall()

    async def run():
        out = []
        for r in rows:
            if not r.get("gold_ids") or not r["context_ids"]:
                out.append({"id_precision": float("nan"), "id_recall": float("nan")})
                continue
            s = SingleTurnSample(user_input=r["question"], retrieved_context_ids=r["context_ids"], reference_context_ids=r["gold_ids"])
            out.append({"id_precision": await P.single_turn_ascore(s), "id_recall": await R.single_turn_ascore(s)})
        return out
    return asyncio.run(run())

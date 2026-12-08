# Day 50: the grounded answer is a Pydantic schema, validated in two layers.
#   1. Shape: status is "answered" or "not_found"; every sentence has 1 to 3 citation ids that look like c123;
#      "answered" needs at least one sentence, "not_found" must have none; unknown keys are rejected.
#   2. Against THIS prompt: every cited id must be one of the chunk ids that was in the context block.
#      The allowed ids arrive through Pydantic's validation context:
#      GroundedAnswer.model_validate_json(text, context={"allowed_ids": {"c12", "c40"}})
# Also: the answer card and the regression thresholds for pytest (same idea as the Day 49 pipeline card).
from datetime import date
from typing import Annotated, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

ChunkId = Annotated[str, Field(pattern=r"^c\d+$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Sentence(Strict):
    text: str = Field(min_length=3, max_length=400)
    citations: list[ChunkId] = Field(min_length=1, max_length=3)   # no citation -> invalid

    @field_validator("citations")
    @classmethod
    def cited_ids_are_in_the_context(cls, v, info: ValidationInfo):
        allowed = (info.context or {}).get("allowed_ids")
        if allowed is not None:
            missing = [c for c in v if c not in allowed]
            if missing:
                raise ValueError(f"cited ids not in the context: {missing}")
        return list(dict.fromkeys(v))   # drop duplicate ids, keep order


class GroundedAnswer(Strict):
    status: Literal["answered", "not_found"]
    sentences: list[Sentence] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def status_matches_sentences(self):
        if self.status == "answered" and not self.sentences:
            raise ValueError("status 'answered' needs at least one sentence")
        if self.status == "not_found" and self.sentences:
            raise ValueError("status 'not_found' must have no sentences")
        return self

    def cited_ids(self):
        return list(dict.fromkeys(c for s in self.sentences for c in s.citations))

    def render(self):
        if self.status == "not_found":
            return "Not found in the retrieved notes."
        return " ".join(f"{s.text} [{', '.join(s.citations)}]" for s in self.sentences)


class AnswerThresholds(Strict):
    config: str
    retrieval: str
    support: Literal["overlap", "nli", "both"]
    k: int = Field(ge=1, le=20)
    tau: float = Field(ge=0, le=1)
    min_correct_rate: float = Field(ge=0, le=1)
    min_correct_not_found: float = Field(ge=0, le=1)
    max_false_abstain: float = Field(ge=0, le=1)
    max_hallucinated: float = Field(ge=0, le=1)
    min_citation_precision: float = Field(ge=0, le=1)
    max_unsupported_kept: int = Field(ge=0)


class AnswerMetrics(Strict):
    n_answerable: int
    n_unanswerable: int
    correct_rate: float
    precision_when_answered: float
    false_abstain_rate: float
    correct_not_found_rate: float
    hallucinated_rate: float
    raw_citation_validity: float
    raw_sentence_citation_coverage: float
    citation_precision: float
    sentence_support_rate_before_filter: float
    unsupported_kept: int
    prompt_tokens_mean: float
    completion_tokens_mean: float
    usd_per_1k_questions: float


class AnswerCard(Strict):
    card_version: Literal["1.0"] = "1.0"
    created: date
    purpose: str
    retrieval_config: str
    generator: str
    support_check: str
    k: int
    tau: float
    data: str
    metrics: AnswerMetrics
    thresholds: list[AnswerThresholds]
    known_failures: list[str]
    caveats: list[str] = Field(min_length=1)
    not_run: list[str]

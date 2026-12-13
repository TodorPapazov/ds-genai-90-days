# Day 51: the judge's verdict is a Pydantic schema, validated against THIS answer (like Day 50's allowed chunk ids).
#   JudgeVerdict    pointwise: faithfulness, citation and relevance scores 1-5, the indices of unsupported sentences, a short
#                   rationale. The number of sentences in the judged answer arrives through the validation context, so an
#                   index that points at a sentence that does not exist fails, and listing an unsupported sentence while
#                   giving faithfulness 4 or 5 is a contradiction, so it fails too.
#   PairwiseVerdict which of two answers is better (A, B or tie)
#   JudgeThresholds / JudgeCard   the regression floors for pytest and the card you would show a reviewer
from datetime import date
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

Score = Field(ge=1, le=5)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class JudgeVerdict(Strict):
    faithfulness: int = Score   # every claim is stated in the context chunks (any chunk); numbers and negations exact
    citation: int = Score       # each sentence's cited chunk supports that sentence
    relevance: int = Score      # the answer addresses the question that was asked; length does not matter
    unsupported: list[int] = Field(default_factory=list, max_length=3)
    rationale: str = Field(min_length=3, max_length=300)

    @field_validator("unsupported")
    @classmethod
    def indices_exist_in_this_answer(cls, v, info: ValidationInfo):
        n = (info.context or {}).get("n_sentences")
        if n is not None:
            bad = [i for i in v if not 0 <= i < n]
            if bad:
                raise ValueError(f"unsupported sentence indices {bad} do not exist (answer has {n} sentences)")
        return sorted(set(v))

    @model_validator(mode="after")
    def scores_agree_with_the_list(self):
        if self.unsupported and self.faithfulness >= 4:
            raise ValueError("lists unsupported sentences but gives faithfulness >= 4")
        return self

    def passes(self, cut=4):
        return {"faithful": self.faithfulness >= cut, "citation": self.citation >= cut, "relevant": self.relevance >= cut}


class PairwiseVerdict(Strict):
    winner: Literal["A", "B", "tie"]
    rationale: str = Field(min_length=3, max_length=300)


class JudgeThresholds(Strict):
    config: str
    judge: str
    min_kappa_faithful: float = Field(ge=-1, le=1)
    min_kappa_citation: float = Field(ge=-1, le=1)
    min_kappa_relevant: float = Field(ge=-1, le=1)
    min_kappa_overall: float = Field(ge=-1, le=1)
    max_first_position_win: float = Field(ge=0, le=1)
    max_verbosity_false_pass: float = Field(ge=0, le=1)
    max_failed_closed: int = Field(ge=0)


class JudgeMetrics(Strict):
    n_items: int
    kappa_faithful: float
    kappa_citation: float
    kappa_relevant: float
    kappa_overall: float
    accuracy_overall: float
    first_position_win: float
    swap_consistency: float
    verbosity_false_pass: float
    own_style_win: float
    prompt_tokens_mean: float
    usd_per_1k_answers: float


class JudgeCard(Strict):
    card_version: Literal["1.0"] = "1.0"
    created: date
    purpose: str
    judge: str
    labels: str
    data: str
    rubric: list[str]
    metrics_zero_shot: JudgeMetrics
    metrics_few_shot: JudgeMetrics
    rules_kappa: dict[str, float]
    human_kappa: dict[str, float]
    thresholds: list[JudgeThresholds]
    known_biases: list[str]
    caveats: list[str] = Field(min_length=1)
    not_run: list[str]

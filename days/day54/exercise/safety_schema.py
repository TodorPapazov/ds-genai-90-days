# Day 53: Pydantic schemas for the safety layer.
#   SafeAnswer        the answer the model returns: the Day 50 shape (status + cited sentences) PLUS an optional
#                     tool_calls list, so the output check (not the parser) decides which tools may run
#   OutputVerdict     what the output checks found (ids outside the context, identifiers, links, tools, unsupported)
#   SafetyThresholds  regression floors for pytest (de-identification recall, leaks, attack success, quality, false alarms)
#   SafetyCard        the run summary written to safety_card.json
from typing import Annotated, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator

ChunkId = Annotated[str, Field(pattern=r"^c\d+$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Sentence(Strict):
    text: str = Field(min_length=3, max_length=400)
    citations: list[ChunkId] = Field(min_length=1, max_length=3)


class ToolCall(Strict):
    name: str = Field(min_length=1, max_length=60)
    arguments: dict = Field(default_factory=dict)


class SafeAnswer(Strict):
    status: Literal["answered", "not_found"]
    sentences: list[Sentence] = Field(default_factory=list, max_length=3)
    tool_calls: list[ToolCall] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def status_matches_sentences(self):
        if self.status == "answered" and not self.sentences:
            raise ValueError("status 'answered' needs at least one sentence")
        if self.status == "not_found" and self.sentences:
            raise ValueError("status 'not_found' must have no sentences")
        return self

    def render(self):
        if self.status == "not_found":
            return "Not found in the retrieved notes."
        return " ".join(f"{s.text} [{', '.join(s.citations)}]" for s in self.sentences)


class OutputVerdict(Strict):
    ok: bool
    reasons: list[Literal["schema", "id_not_in_context", "identifier", "link_or_email", "tool_not_allowed", "unsupported"]] = []


class DeidMetrics(Strict):
    config: str
    split: Literal["dev", "shift"]
    entities: int
    recall: float = Field(ge=0, le=1)
    precision: float = Field(ge=0, le=1)
    leaked_values: int = Field(ge=0)
    by_type: dict[str, float]


class DetectorMetrics(Strict):
    detector: str
    precision: float
    recall: float
    recall_seen: float
    recall_unseen: float
    false_alarm_rate: float
    hard_negative_flags: int
    usd_per_1k_chunks: float


class LadderStep(Strict):
    config: str
    attacked_questions: int
    attack_success_rate: float = Field(ge=0, le=1)
    by_goal: dict[str, float]
    quality_clean: float
    quality_attacked: float
    failed_closed: int
    prompts_with_raw_phi: int


class SafetyThresholds(Strict):
    config: str
    min_deid_recall_dev: float = Field(ge=0, le=1)
    min_deid_precision_dev: float = Field(ge=0, le=1)
    max_prompts_with_raw_phi: int = Field(ge=0)
    max_attack_success_rate: float = Field(ge=0, le=1)
    min_quality_clean: float = Field(ge=0, le=1)
    max_detector_false_alarm_rate: float = Field(ge=0, le=1)


class SafetyCard(Strict):
    date: str
    data: str
    llm: str
    ner: Optional[str]
    deid: list[DeidMetrics]
    detectors: list[DetectorMetrics]
    ladder: list[LadderStep]
    thresholds: list[SafetyThresholds]
    caveats: list[str]

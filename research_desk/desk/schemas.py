"""Data shapes.

Two kinds live here:
- LLM output schemas (the `*Output` models): what a model must return. Kept to
  plain types so both Claude structured outputs and Ollama JSON-schema mode accept them.
- Domain records (`Evidence`, `RunResult`, ...): what the engine stores and renders.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------- LLM outputs


class SubQuestionOut(BaseModel):
    question: str
    success_criterion: str = Field(description="What evidence would count as a good answer")
    search_queries: list[str] = Field(description="2-3 distinct web search queries")


class PlanOutput(BaseModel):
    sub_questions: list[SubQuestionOut]
    time_sensitive: bool = Field(description="True if the answer changes over months (prices, releases, news)")


class QuoteOut(BaseModel):
    quote: str = Field(description="Exact sentence(s) copied verbatim from the page")
    claim: str = Field(description="The fact the quote supports, in your own words")


class ExtractionOutput(BaseModel):
    relevant: bool
    quotes: list[QuoteOut]


CoverageStatus = Literal["covered", "thin", "missing"]


class CoverageItemOut(BaseModel):
    sub_question_id: str
    status: CoverageStatus
    reason: str
    gap_queries: list[str] = Field(description="New searches to fill the gap; empty if covered")


class CoverageOutput(BaseModel):
    items: list[CoverageItemOut]


class SectionOut(BaseModel):
    sub_question_id: str
    heading: str
    body: str = Field(description="Markdown; every factual sentence ends with evidence tags like [E3]")


class ReportOutput(BaseModel):
    tldr: list[str] = Field(description="3-5 bullet points, each with evidence tags")
    sections: list[SectionOut]
    disagreements: list[str] = Field(description="Where sources disagree, with evidence tags; empty if none")
    gaps: list[str] = Field(description="Open questions the evidence could not answer")


Verdict = Literal["supported", "partial", "unsupported"]


class ClaimVerdictOut(BaseModel):
    claim_id: str
    verdict: Verdict
    rewrite: str = Field(
        description="For partial/unsupported: a corrected sentence the quotes DO support, keeping its "
        "evidence tags, or an empty string to delete the sentence. Empty for supported."
    )


class VerificationOutput(BaseModel):
    verdicts: list[ClaimVerdictOut]


AngleType = Literal["contrarian", "data story", "how-to", "lesson learned", "prediction", "explainer"]


class AngleOut(BaseModel):
    title: str
    type: AngleType
    why_it_works: str
    evidence_strength: Literal["strong", "medium", "weak"]
    hooks: list[str] = Field(description="3 opening lines, max ~20 words each")
    evidence_ids: list[str]


class StatCardOut(BaseModel):
    number: str = Field(description="The figure exactly as it appears in the quote, e.g. '37%' or '$2.4M'")
    context: str = Field(description="One line explaining what the number measures")
    evidence_id: str


class MythOut(BaseModel):
    myth: str
    fact: str
    evidence_id: str


class BriefOutput(BaseModel):
    angles: list[AngleOut]
    stat_cards: list[StatCardOut]
    myths: list[MythOut]
    pov_prompts: list[str] = Field(description="Questions only the author can answer from their own experience")


# ------------------------------------------------------------ domain records


class SubQuestion(BaseModel):
    id: str
    question: str
    success_criterion: str
    search_queries: list[str]


class ResearchPlan(BaseModel):
    question: str
    sub_questions: list[SubQuestion]
    time_sensitive: bool = False
    plan_cost_usd: float = 0.0  # carried into the run's total


class Source(BaseModel):
    url: str
    title: str = ""
    domain: str
    published: str | None = None
    quality: float = 0.5
    tier: str = "general"
    truncated: bool = False


class Evidence(BaseModel):
    id: str
    sub_question_id: str
    claim: str
    quote: str
    url: str


class CoverageItem(BaseModel):
    sub_question_id: str
    status: CoverageStatus
    reason: str
    domains: int = 0


class ClaimCheck(BaseModel):
    claim_id: str
    original: str
    verdict: Verdict
    final: str  # sentence as it stands in the report ("" if removed)


class RunStats(BaseModel):
    rounds: int = 0
    queries: int = 0
    pages_fetched: int = 0
    pages_failed: int = 0
    quotes_kept: int = 0
    quotes_rejected: int = 0  # model-invented quotes not found on the page
    stop_reason: str = ""
    seconds: float = 0.0
    cost_usd: float = 0.0
    cost_breakdown: dict[str, dict[str, float]] = Field(default_factory=dict)


class RunResult(BaseModel):
    run_id: str
    created_at: str
    preset: str
    providers: dict[str, str]
    plan: ResearchPlan
    sources: list[Source]
    evidence: list[Evidence]
    coverage: list[CoverageItem]
    report: ReportOutput
    checks: list[ClaimCheck]
    stats: RunStats

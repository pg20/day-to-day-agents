"""Test doubles: a scripted LLM, search and fetcher, so tests run offline and free."""

from __future__ import annotations

import re
import sys
from datetime import date
from pathlib import Path
from typing import Callable

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from desk.config import Settings  # noqa: E402
from desk.costs import CostTracker  # noqa: E402
from desk.engine import ResearchEngine  # noqa: E402
from desk.fetch import Page  # noqa: E402
from desk.schemas import (  # noqa: E402
    ClaimVerdictOut,
    CoverageItemOut,
    CoverageOutput,
    ExtractionOutput,
    PlanOutput,
    QuoteOut,
    ReportOutput,
    SectionOut,
    SubQuestionOut,
    VerificationOutput,
)
from desk.search import SearchHit  # noqa: E402


class FakeLLM:
    """Answers by schema with scripted handlers; records every call."""

    def __init__(self, handlers: dict[type, Callable[[str, str], object]], provider: str = "fake", model: str = "fake-model"):
        self.handlers = handlers
        self.provider = provider
        self.model = model
        self.calls: list[tuple[str, str]] = []

    def generate(self, *, system, prompt, schema, effort="medium", max_tokens=16000):
        self.calls.append((schema.__name__, prompt))
        return self.handlers[schema](system, prompt)


class FakeSearch:
    name = "fake"

    def __init__(self, results: dict[str, list[SearchHit]]):
        self.results = results
        self.queries: list[str] = []

    def search(self, query, max_results):
        self.queries.append(query)
        return self.results.get(query, [])[:max_results]


PAGES = {
    "https://alpha.dev/post": Page(
        url="https://alpha.dev/post",
        title="Alpha post",
        text="Agents with fewer tools are more reliable. In our tests, accuracy rose from 61% to 78% after cutting tools. " * 3,
        published="2026-10-01",
        domain="alpha.dev",
    ),
    "https://beta.org/paper": Page(
        url="https://beta.org/paper",
        title="Beta paper",
        text="Multi-agent systems cost about 4x more tokens than single agents on the same tasks. Coordination overhead dominates. " * 3,
        published="2026-06-01",
        domain="beta.org",
    ),
    "https://gamma.io/blog": Page(
        url="https://gamma.io/blog",
        title="Gamma blog",
        text="Single agents struggle past twenty tools because tool selection degrades. Splitting work helps only for parallel tasks. " * 3,
        published="2025-01-01",
        domain="gamma.io",
    ),
}

REAL_QUOTES = {
    "alpha.dev": "In our tests, accuracy rose from 61% to 78% after cutting tools.",
    "beta.org": "Multi-agent systems cost about 4x more tokens than single agents on the same tasks.",
    "gamma.io": "Single agents struggle past twenty tools because tool selection degrades.",
}


def fake_fetch(url: str, timeout: float = 0) -> Page | None:
    return PAGES.get(url)


def plan_handler(system, prompt):
    return PlanOutput(
        time_sensitive=True,
        sub_questions=[
            SubQuestionOut(question="Are single agents more reliable?", success_criterion="2 sources with numbers", search_queries=["single agent reliability", "unused query"]),
            SubQuestionOut(question="What does multi-agent cost?", success_criterion="token cost comparison", search_queries=["multi agent cost"]),
        ],
    )


def extraction_handler(system, prompt):
    domain = re.search(r"\(https://([^/]+)/", prompt).group(1)
    return ExtractionOutput(
        relevant=True,
        quotes=[
            QuoteOut(quote=REAL_QUOTES[domain], claim=f"claim from {domain}"),
            QuoteOut(quote="This sentence was invented by the model and is not on the page.", claim="invented"),
        ],
    )


def make_coverage_handler(script: list[dict[str, str]]):
    """Each call pops the next {sub_question_id: status} dict."""
    calls = iter(script)

    def handler(system, prompt):
        statuses = next(calls)
        return CoverageOutput(
            items=[
                CoverageItemOut(sub_question_id=k, status=v, reason=f"{k} is {v}", gap_queries=["multi agent cost benchmark"] if v != "covered" else [])
                for k, v in statuses.items()
            ]
        )

    return handler


def synth_handler(system, prompt):
    return ReportOutput(
        tldr=["Fewer tools improved accuracy from 61% to 78% [E1].", "This bullet cites nothing real [E99]."],
        sections=[
            SectionOut(sub_question_id="Q1", heading="Reliability", body="Cutting tools raised accuracy to 78% [E1]. Agents always fail past 5 tools [E2]."),
            SectionOut(sub_question_id="Q2", heading="Cost", body="Multi-agent runs cost about 4x the tokens. [E3]"),
        ],
        disagreements=[],
        gaps=["No data on latency."],
    )


def verify_handler(system, prompt):
    verdicts = []
    for claim_id, claim in re.findall(r"claim_id: (C\d+)\nclaim: (.*)", prompt):
        if "always fail" in claim:
            verdicts.append(ClaimVerdictOut(claim_id=claim_id, verdict="partial", rewrite="Single agents struggle past twenty tools [E2]."))
        else:
            verdicts.append(ClaimVerdictOut(claim_id=claim_id, verdict="supported", rewrite=""))
    return VerificationOutput(verdicts=verdicts)


SEARCH_RESULTS = {
    "single agent reliability": [SearchHit("https://alpha.dev/post"), SearchHit("https://gamma.io/blog"), SearchHit("https://dead.link/x")],
    "multi agent cost": [SearchHit("https://beta.org/paper")],
    "multi agent cost benchmark": [SearchHit("https://gamma.io/blog")],
}


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", watchlist_path=tmp_path / "watchlist.yaml", max_workers=2)


@pytest.fixture
def make_engine(settings):
    def build(coverage_script=None, search_results=None, watchlist=None):
        costs = CostTracker()
        main = FakeLLM(
            {
                PlanOutput: plan_handler,
                CoverageOutput: make_coverage_handler(coverage_script or [{"Q1": "covered", "Q2": "thin"}, {"Q1": "covered", "Q2": "covered"}]),
                ReportOutput: synth_handler,
                VerificationOutput: verify_handler,
            }
        )
        worker = FakeLLM({ExtractionOutput: extraction_handler})
        search = FakeSearch(search_results or SEARCH_RESULTS)
        events = []
        engine = ResearchEngine(
            settings=settings,
            main=main,
            worker=worker,
            search=search,
            costs=costs,
            watchlist=watchlist,
            fetcher=fake_fetch,
            on_event=events.append,
            today=date(2026, 12, 2),
        )
        return engine, main, worker, search, events

    return build

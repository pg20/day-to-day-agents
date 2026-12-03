"""The research engine.

plan -> [search -> read pages -> extract quotes -> check coverage] x rounds -> synthesize -> verify

The control flow lives in code, not in a model's head: the number of rounds,
the budget, which quotes count and when to stop are all decided here. Models
are called for judgement (planning, extraction, coverage, writing, checking).
"""

from __future__ import annotations

import logging
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Callable

from . import prompts
from .config import Preset, Settings
from .costs import CostTracker
from .fetch import Page, domain_of, fetch_page
from .grounding import cited_ids, has_figure, quote_on_page, split_sentences, strip_evidence_mentions, strip_pseudo_tags
from .llm import LLM, LLMError
from .quality import is_banned, score_source
from .schemas import (
    ClaimCheck,
    CoverageItem,
    CoverageOutput,
    Evidence,
    ExtractionOutput,
    PlanOutput,
    ReportOutput,
    ResearchPlan,
    RunResult,
    RunStats,
    Source,
    SubQuestion,
    VerificationOutput,
)
from .search import SearchError, SearchHit, SearchProvider
from .watchlist import Watchlist

log = logging.getLogger(__name__)

MIN_DOMAINS_FOR_COVERED = 2  # a sub-question resting on one site is "thin", whatever the model says
MIN_SOURCE_QUALITY = 0.2
VERIFY_BATCH = 25


class ResearchError(RuntimeError):
    pass


@dataclass
class Event:
    kind: str  # plan | round | search | read | coverage | synthesize | verify | warn | done
    message: str
    data: dict = field(default_factory=dict)


EventHandler = Callable[[Event], None]


def slugify(text: str, max_len: int = 50) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].rstrip("-") or "research"


@dataclass
class _RunState:
    plan: ResearchPlan
    preset: Preset
    pages: dict[str, Page | None] = field(default_factory=dict)  # by search-hit URL
    sources: dict[str, Source] = field(default_factory=dict)  # by final URL
    evidence: list[Evidence] = field(default_factory=list)
    tried_queries: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    read_pairs: set[tuple[str, str]] = field(default_factory=set)  # (sub_question_id, final URL)
    coverage: dict[str, CoverageItem] = field(default_factory=dict)
    gap_queries: dict[str, list[str]] = field(default_factory=dict)
    stats: RunStats = field(default_factory=RunStats)


class ResearchEngine:
    def __init__(
        self,
        *,
        settings: Settings,
        main: LLM,
        worker: LLM,
        search: SearchProvider,
        costs: CostTracker,
        watchlist: Watchlist | None = None,
        fetcher: Callable[[str, float], Page | None] = fetch_page,
        on_event: EventHandler | None = None,
        today: date | None = None,
    ):
        self.settings = settings
        self.main = main
        self.worker = worker
        self.search = search
        self.costs = costs
        self.watchlist = watchlist
        self.fetcher = fetcher
        self.on_event = on_event or (lambda e: None)
        self.today = today or date.today()
        # A local model runs one request at a time: parallel requests only queue,
        # and on a laptop GPU they can exhaust memory and crash the Ollama server.
        self.worker_threads = 1 if worker.provider == "ollama" else settings.max_workers
        self.main_threads = 1 if main.provider == "ollama" else settings.max_workers

    def emit(self, kind: str, message: str, **data) -> None:
        log.info("%s: %s", kind, message)
        self.on_event(Event(kind, message, data))

    # ------------------------------------------------------------------ plan

    def plan(self, question: str, context: str = "") -> ResearchPlan:
        out = self.main.generate(
            system=prompts.PLAN_SYSTEM.format(today=self.today.isoformat()),
            prompt=prompts.PLAN_USER.format(question=question, context=context),
            schema=PlanOutput,
            effort="medium",
        )
        if not out.sub_questions:
            raise ResearchError("The planner returned no sub-questions")
        plan = ResearchPlan(
            question=question,
            time_sensitive=out.time_sensitive,
            plan_cost_usd=round(self.costs.spent, 4),
            sub_questions=[
                SubQuestion(id=f"Q{i}", question=sq.question, success_criterion=sq.success_criterion, search_queries=sq.search_queries)
                for i, sq in enumerate(out.sub_questions[:6], start=1)
            ],
        )
        self.emit("plan", f"{len(plan.sub_questions)} sub-questions", plan=plan.model_dump())
        return plan

    # ------------------------------------------------------------------- run

    def run(self, plan: ResearchPlan, preset: Preset) -> RunResult:
        started = time.monotonic()
        self.costs.limit_usd = preset.max_cost_usd
        if plan.plan_cost_usd:
            self.costs.add_usd("planning", plan.plan_cost_usd)
        state = _RunState(plan=plan, preset=preset)

        for round_no in range(1, preset.max_rounds + 1):
            work = self._queries_for_round(state, round_no)
            if not work:
                state.stats.stop_reason = "coverage met"
                break
            if self.costs.over(preset.research_share):
                state.stats.stop_reason = "budget reached"
                break
            state.stats.rounds = round_no
            self.emit("round", f"Round {round_no}: {sum(len(q) for q in work.values())} searches", round=round_no)
            self._research_round(state, work)
            self._check_coverage(state)
            if all(item.status == "covered" for item in state.coverage.values()):
                state.stats.stop_reason = "coverage met"
                break
        else:
            state.stats.stop_reason = "round limit"

        if not state.evidence:
            raise ResearchError("No usable evidence was found. Try a different question or search provider.")

        report = self._synthesize(state)
        report, checks = self._verify(state, report)

        state.stats.seconds = round(time.monotonic() - started, 1)
        state.stats.cost_usd = round(self.costs.spent, 4)
        state.stats.cost_breakdown = self.costs.breakdown()
        now = datetime.now()
        result = RunResult(
            run_id=f"{now:%Y%m%d-%H%M%S}-{slugify(plan.question)}",
            created_at=now.isoformat(timespec="seconds"),
            preset=preset.name,
            providers=self.settings.describe(),
            plan=plan,
            sources=list(state.sources.values()),
            evidence=state.evidence,
            coverage=[state.coverage[sq.id] for sq in plan.sub_questions if sq.id in state.coverage],
            report=report,
            checks=checks,
            stats=state.stats,
        )
        self.emit("done", f"Done in {state.stats.seconds}s, ${state.stats.cost_usd:.2f}", stop_reason=state.stats.stop_reason)
        return result

    def _queries_for_round(self, state: _RunState, round_no: int) -> dict[str, list[str]]:
        n = state.preset.queries_per_question
        if round_no == 1:
            return {sq.id: sq.search_queries[:n] or [sq.question] for sq in state.plan.sub_questions}
        work = {}
        for sq in state.plan.sub_questions:
            item = state.coverage.get(sq.id)
            if item and item.status == "covered":
                continue
            fresh = [q for q in state.gap_queries.get(sq.id, []) if q not in state.tried_queries[sq.id]]
            if fresh:
                work[sq.id] = fresh[:n]
        return work

    # ---------------------------------------------------- search/read/extract

    def _research_round(self, state: _RunState, work: dict[str, list[str]]) -> None:
        jobs = [(sq_id, q) for sq_id, queries in work.items() for q in queries]
        search_threads = getattr(self.search, "max_parallel", self.settings.max_workers)
        with ThreadPoolExecutor(search_threads) as pool:
            results = list(pool.map(lambda job: self._safe_search(job[1], state.preset.results_per_query), jobs))
        state.stats.queries += len(jobs)
        for sq_id, q in jobs:
            state.tried_queries[sq_id].append(q)
        if all(r is None for r in results):
            raise ResearchError("Every search failed; check the search provider settings and your connection.")

        candidates: list[tuple[str, SearchHit]] = []
        for (sq_id, _), hits in zip(jobs, results):
            candidates += [(sq_id, hit) for hit in hits or []]

        new_urls = sorted({hit.url for _, hit in candidates if hit.url not in state.pages})
        self.emit("read", f"Reading {len(new_urls)} new pages")
        with ThreadPoolExecutor(self.settings.max_workers) as pool:
            for url, page in zip(new_urls, pool.map(lambda u: self.fetcher(u, self.settings.fetch_timeout_s), new_urls)):
                state.pages[url] = page
                if page is None:
                    state.stats.pages_failed += 1
                    self.emit("read", f"Unreadable (blocked, scanned PDF or empty): {url}", url=url)
                else:
                    state.stats.pages_fetched += 1
                    self.emit("read", f"Fetched {page.domain}: {page.title[:70]}", url=page.url)

        extract_jobs: list[tuple[str, Page, Source]] = []
        for sq_id, hit in candidates:
            page = state.pages.get(hit.url)
            if page is None or (sq_id, page.url) in state.read_pairs:
                continue
            source = self._source_for(state, page)
            if source is None:
                continue
            state.read_pairs.add((sq_id, page.url))
            extract_jobs.append((sq_id, page, source))

        sq_text = {sq.id: sq.question for sq in state.plan.sub_questions}

        def extract(i: int) -> ExtractionOutput | None:
            sq_id, page, _ = extract_jobs[i]
            self.emit("read", f"[{i + 1}/{len(extract_jobs)}] Extracting quotes from {page.domain} for {sq_id}", url=page.url)
            return self._safe_extract(sq_text[sq_id], page)

        with ThreadPoolExecutor(self.worker_threads) as pool:
            outputs = list(pool.map(extract, range(len(extract_jobs))))

        for (sq_id, page, source), out in zip(extract_jobs, outputs):
            if out is None or not out.relevant:
                continue
            for q in out.quotes:
                if quote_on_page(q.quote, page.text):
                    state.evidence.append(
                        Evidence(id=f"E{len(state.evidence) + 1}", sub_question_id=sq_id, claim=q.claim, quote=q.quote.strip(), url=source.url)
                    )
                    state.stats.quotes_kept += 1
                else:
                    state.stats.quotes_rejected += 1
        self.emit(
            "read",
            f"{state.stats.quotes_kept} quotes kept so far, {state.stats.quotes_rejected} rejected (not found on the page)",
            kept=state.stats.quotes_kept,
            rejected=state.stats.quotes_rejected,
        )

    def _safe_search(self, query: str, n: int) -> list[SearchHit] | None:
        try:
            hits = self.search.search(query, n)
            self.emit("search", f"{query!r}: {len(hits)} results")
            return hits
        except SearchError as exc:
            self.emit("warn", str(exc))
            return None

    def _safe_extract(self, sub_question: str, page: Page) -> ExtractionOutput | None:
        text = page.text[: self.settings.page_char_limit]
        try:
            return self.worker.generate(
                system=prompts.EXTRACT_SYSTEM,
                prompt=prompts.EXTRACT_USER.format(sub_question=sub_question, title=page.title, url=page.url, text=text),
                schema=ExtractionOutput,
                effort="low",
                max_tokens=4000,
            )
        except LLMError as exc:
            self.emit("warn", f"Could not read {page.domain}: {exc}")
            return None

    def _source_for(self, state: _RunState, page: Page) -> Source | None:
        if page.url in state.sources:
            return state.sources[page.url]
        if is_banned(page.domain, self.watchlist):
            return None
        score, tier = score_source(page.domain, page.url, page.published, time_sensitive=state.plan.time_sensitive, watchlist=self.watchlist, today=self.today)
        if score < MIN_SOURCE_QUALITY:
            return None
        source = Source(
            url=page.url,
            title=page.title,
            domain=page.domain,
            published=page.published,
            quality=score,
            tier=tier,
            truncated=len(page.text) > self.settings.page_char_limit,
        )
        state.sources[page.url] = source
        return source

    # --------------------------------------------------------------- coverage

    def _check_coverage(self, state: _RunState) -> None:
        by_sq: dict[str, list[Evidence]] = defaultdict(list)
        for ev in state.evidence:
            by_sq[ev.sub_question_id].append(ev)

        blocks = []
        for sq in state.plan.sub_questions:
            lines = [f"[{ev.id}] ({domain_of(ev.url)}) {ev.claim}" for ev in by_sq[sq.id]] or ["(no evidence yet)"]
            blocks.append(
                f"sub_question_id: {sq.id}\nQuestion: {sq.question}\nSuccess criterion: {sq.success_criterion}\n"
                f"Queries tried: {'; '.join(state.tried_queries[sq.id])}\nEvidence:\n" + "\n".join(lines)
            )
        try:
            out = self.main.generate(
                system=prompts.COVERAGE_SYSTEM.format(n_queries=state.preset.queries_per_question),
                prompt=prompts.COVERAGE_USER.format(question=state.plan.question, blocks="\n\n".join(blocks)),
                schema=CoverageOutput,
                effort="low",
                max_tokens=8000,
            )
            verdicts = {item.sub_question_id: item for item in out.items}
        except LLMError as exc:
            self.emit("warn", f"Coverage check failed ({exc}); continuing with what was found")
            verdicts = {}

        for sq in state.plan.sub_questions:
            domains = len({domain_of(ev.url) for ev in by_sq[sq.id]})
            v = verdicts.get(sq.id)
            status = v.status if v else ("thin" if by_sq[sq.id] else "missing")
            reason = strip_evidence_mentions(v.reason) if v else "not assessed"
            if status == "covered" and domains < MIN_DOMAINS_FOR_COVERED:
                status = "thin"
                reason = f"Downgraded to thin: all evidence comes from {domains} site(s); covered needs {MIN_DOMAINS_FOR_COVERED}. Reviewer's note: {reason}"
            state.coverage[sq.id] = CoverageItem(sub_question_id=sq.id, status=status, reason=reason, domains=domains)
            state.gap_queries[sq.id] = v.gap_queries if v else [sq.question]
        summary = ", ".join(f"{sq_id} {item.status}" for sq_id, item in state.coverage.items())
        self.emit("coverage", summary, coverage={k: v.model_dump() for k, v in state.coverage.items()})

    # -------------------------------------------------------------- synthesis

    def _evidence_block(self, state: _RunState, evidence: list[Evidence]) -> str:
        lines = []
        for ev in evidence:
            src = state.sources.get(ev.url)
            meta = f"{src.domain}, {src.tier}, {src.published or 'undated'}" if src else domain_of(ev.url)
            lines.append(f'[{ev.id}] ({ev.sub_question_id}; {meta}) {ev.claim}\n    quote: "{ev.quote}"')
        return "\n".join(lines)

    def _synthesize(self, state: _RunState) -> ReportOutput:
        self.emit("synthesize", f"Writing report from {len(state.evidence)} quotes")
        sub_qs = "\n".join(f"{sq.id}: {sq.question}" for sq in state.plan.sub_questions)
        return self.main.generate(
            system=prompts.SYNTH_SYSTEM,
            prompt=prompts.SYNTH_USER.format(question=state.plan.question, sub_questions=sub_qs, evidence=self._evidence_block(state, state.evidence)),
            schema=ReportOutput,
            effort="medium",
            max_tokens=32000,
        )

    # ----------------------------------------------------------- verification

    def _verify(self, state: _RunState, report: ReportOutput) -> tuple[ReportOutput, list[ClaimCheck]]:
        evidence = {ev.id: ev for ev in state.evidence}
        report = _strip_pseudo_tags(report)
        # Each claim remembers where it lives so a rewrite lands in the right place.
        claims: list[tuple[str, str, int, str]] = []  # (claim_id, field, index, sentence)
        uncited: list[tuple[str, str, int, str]] = []  # sentences stating a figure with no evidence tag
        fields = [("tldr", i, t) for i, t in enumerate(report.tldr)]
        fields += [("section", i, s.body) for i, s in enumerate(report.sections)]
        fields += [("disagreement", i, d) for i, d in enumerate(report.disagreements)]
        for field_name, index, text in fields:
            for sentence in split_sentences(text):
                if cited_ids(sentence):
                    claims.append((f"C{len(claims) + 1}", field_name, index, sentence))
                elif has_figure(sentence):
                    uncited.append((f"U{len(uncited) + 1}", field_name, index, sentence))

        self.emit("verify", f"Checking {len(claims)} claims against their quotes")
        batches = [claims[i : i + VERIFY_BATCH] for i in range(0, len(claims), VERIFY_BATCH)]
        with ThreadPoolExecutor(self.main_threads) as pool:
            outputs = list(pool.map(lambda batch: self._verify_batch(batch, evidence), batches))
        verdicts = {v.claim_id: v for out in outputs if out for v in out.verdicts}

        checks: list[ClaimCheck] = []
        for claim_id, field_name, index, sentence in claims:
            unknown = [eid for eid in cited_ids(sentence) if eid not in evidence]
            v = verdicts.get(claim_id)
            if unknown and len(unknown) == len(cited_ids(sentence)):
                verdict, final = "unsupported", ""  # cites only evidence that does not exist
            elif v is None:
                continue  # batch failed; leave the sentence and don't claim it was checked
            else:
                verdict = v.verdict
                final = sentence if verdict == "supported" else v.rewrite.strip()
            if final != sentence:
                report = _replace_in_report(report, field_name, index, sentence, final)
            checks.append(ClaimCheck(claim_id=claim_id, original=sentence, verdict=verdict, final=final))

        # A number with no evidence behind it is the most damaging thing a post can repeat: remove it.
        for claim_id, field_name, index, sentence in uncited:
            report = _replace_in_report(report, field_name, index, sentence, "")
            checks.append(ClaimCheck(claim_id=claim_id, original=sentence, verdict="unsupported", final=""))

        # Drop bullets emptied by removals only now, so indices above stayed valid.
        report.tldr = [t for t in report.tldr if t.strip()]
        report.disagreements = [d for d in report.disagreements if d.strip()]

        cited = [c for c in checks if not c.claim_id.startswith("U")]
        counts = {k: sum(c.verdict == k for c in cited) for k in ("supported", "partial", "unsupported")}
        counts["uncited_figures"] = len(uncited)
        self.emit(
            "verify",
            f"{counts['supported']} supported, {counts['partial']} corrected, {counts['unsupported']} unsupported; "
            f"{len(uncited)} uncited figure(s) removed",
            **counts,
        )
        return report, checks

    def _verify_batch(self, batch: list[tuple[str, str, int, str]], evidence: dict[str, Evidence]) -> VerificationOutput | None:
        blocks = []
        for claim_id, _, _, sentence in batch:
            quotes = [f'  [{eid}] "{evidence[eid].quote}"' for eid in cited_ids(sentence) if eid in evidence]
            blocks.append(f"claim_id: {claim_id}\nclaim: {sentence}\nquotes:\n" + ("\n".join(quotes) or "  (none)"))
        try:
            return self.main.generate(
                system=prompts.VERIFY_SYSTEM,
                prompt=prompts.VERIFY_USER.format(claims="\n\n".join(blocks)),
                schema=VerificationOutput,
                effort="low",
                max_tokens=16000,
            )
        except LLMError as exc:
            self.emit("warn", f"Verification batch failed: {exc}")
            return None


def _strip_pseudo_tags(report: ReportOutput) -> ReportOutput:
    report = report.model_copy(deep=True)
    report.tldr = [strip_pseudo_tags(t) for t in report.tldr]
    report.disagreements = [strip_pseudo_tags(d) for d in report.disagreements]
    for section in report.sections:
        section.body = strip_pseudo_tags(section.body)
    return report


def _replace_in_report(report: ReportOutput, field_name: str, index: int, old: str, new: str) -> ReportOutput:
    def swap(text: str) -> str:
        text = re.sub(r"[ \t]{2,}", " ", text.replace(old, new, 1))
        # A removed list item would leave a bare "2." or "-" line behind.
        text = re.sub(r"(?m)^[ \t]*(?:\d+[.)]|[-*+])[ \t]*$\n?", "", text)
        return text.strip()

    report = report.model_copy(deep=True)
    if field_name == "tldr":
        report.tldr[index] = swap(report.tldr[index])
    elif field_name == "section":
        report.sections[index].body = swap(report.sections[index].body)
    else:
        report.disagreements[index] = swap(report.disagreements[index])
    return report

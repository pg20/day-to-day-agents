import pytest

from desk.config import PRESETS
from desk.engine import ResearchError
from desk.schemas import CoverageOutput
from desk.watchlist import Watchlist


def run(make_engine, preset="standard", **kwargs):
    engine, main, worker, search, events = make_engine(**kwargs)
    plan = engine.plan("Do multi-agent systems beat single agents?")
    result = engine.run(plan, PRESETS[preset])
    return result, main, worker, search, events


def test_plan_has_ids_and_carries_queries(make_engine):
    engine, *_ = make_engine()
    plan = engine.plan("q")
    assert [sq.id for sq in plan.sub_questions] == ["Q1", "Q2"]
    assert plan.time_sensitive


def test_invented_quotes_are_rejected_and_real_ones_kept(make_engine):
    result, *_ = run(make_engine)
    assert result.stats.quotes_kept == 4
    assert result.stats.quotes_rejected == 4
    assert all("invented" not in ev.quote for ev in result.evidence)
    assert [ev.id for ev in result.evidence] == ["E1", "E2", "E3", "E4"]


def test_gap_round_runs_only_for_uncovered_questions(make_engine):
    result, _, _, search, _ = run(make_engine)
    assert result.stats.rounds == 2
    assert result.stats.stop_reason == "coverage met"
    # Round 2 searched only the gap query for Q2, not Q1 again.
    assert search.queries.count("single agent reliability") == 1
    assert "multi agent cost benchmark" in search.queries
    assert {c.sub_question_id: c.status for c in result.coverage} == {"Q1": "covered", "Q2": "covered"}


def test_covered_needs_two_independent_domains(make_engine):
    # Model says Q2 is covered after round 1, but it rests on beta.org alone.
    result, *_ = run(make_engine, preset="quick", coverage_script=[{"Q1": "covered", "Q2": "covered"}])
    q2 = next(c for c in result.coverage if c.sub_question_id == "Q2")
    assert q2.status == "thin"
    assert "Downgraded to thin" in q2.reason
    assert result.stats.stop_reason == "round limit"


def test_verification_rewrites_and_removes_claims(make_engine):
    result, *_ = run(make_engine)
    by_verdict = {c.verdict: c for c in result.checks}
    assert by_verdict["partial"].final == "Single agents struggle past twenty tools [E2]."
    assert "always fail" not in result.report.sections[0].body
    assert "Single agents struggle past twenty tools [E2]." in result.report.sections[0].body
    # A bullet citing only non-existent evidence is dropped entirely.
    assert result.report.tldr == ["Fewer tools improved accuracy from 61% to 78% [E1]."]
    assert any(c.verdict == "unsupported" and c.final == "" for c in result.checks)


def test_budget_stops_research_early(make_engine):
    engine, main, *_ = make_engine()
    plan = engine.plan("q")
    engine.costs.add_usd("already spent", 10.0)
    with pytest.raises(ResearchError, match="No usable evidence"):
        engine.run(plan, PRESETS["standard"])


def test_banned_watchlist_domain_is_never_used(make_engine, settings):
    wl = Watchlist(settings.watchlist_path)
    wl.add("https://gamma.io", priority="banned")
    result, *_ = run(make_engine, watchlist=wl, coverage_script=[{"Q1": "covered", "Q2": "thin"}, {"Q1": "covered", "Q2": "thin"}])
    assert all(s.domain != "gamma.io" for s in result.sources)


def test_boosted_watchlist_domain_scores_highest(make_engine, settings):
    wl = Watchlist(settings.watchlist_path)
    wl.add("https://alpha.dev", priority="high")
    result, *_ = run(make_engine, watchlist=wl)
    alpha = next(s for s in result.sources if s.domain == "alpha.dev")
    assert alpha.tier == "watchlist"
    assert alpha.quality == max(s.quality for s in result.sources)


def test_all_searches_failing_raises(make_engine):
    from desk.search import SearchError

    engine, *_ = make_engine()

    def broken(query, n):
        raise SearchError("down")

    engine.search.search = broken
    with pytest.raises(ResearchError, match="Every search failed"):
        engine.run(engine.plan("q"), PRESETS["quick"])


def test_coverage_failure_does_not_crash(make_engine):
    from desk.llm import LLMError

    engine, main, *_ = make_engine()

    def fail(system, prompt):
        raise LLMError("boom")

    main.handlers[CoverageOutput] = fail
    result = engine.run(engine.plan("q"), PRESETS["quick"])
    assert result.report.sections
    assert all(c.reason == "not assessed" for c in result.coverage)


def test_events_are_emitted(make_engine):
    *_, events = run(make_engine)
    kinds = {e.kind for e in events}
    assert {"plan", "round", "search", "read", "coverage", "synthesize", "verify", "done"} <= kinds


def test_uncited_numbers_and_pseudo_tags_are_removed(make_engine):
    from desk.schemas import ReportOutput, SectionOut

    engine, main, *_ = make_engine()
    main.handlers[ReportOutput] = lambda s, p: ReportOutput(
        tldr=["Fewer tools improved accuracy from 61% to 78% [E1]."],
        sections=[
            SectionOut(
                sub_question_id="Q1",
                heading="Reliability",
                body="Cutting tools raised accuracy to 78% [E1]. Batch size of 64 doubles the gain. [gaps] Context matters a lot.",
            )
        ],
        disagreements=[],
        gaps=[],
    )
    result = engine.run(engine.plan("q"), PRESETS["standard"])
    body = result.report.sections[0].body
    assert "64" not in body and "[gaps]" not in body
    assert "Context matters a lot." in body  # uncited but no figure: kept
    assert any(c.claim_id.startswith("U") and c.final == "" for c in result.checks)


def test_numbered_list_keeps_markers_and_drops_uncited_items(make_engine):
    from desk.render import verification_line
    from desk.schemas import ReportOutput, SectionOut

    engine, main, *_ = make_engine()
    body = "Two phases:\n1. **Drafting** proposes 3–12 tokens.\n2. **Verification** is lossless [E1].\n3. Uses GPT-4 as an example."
    main.handlers[ReportOutput] = lambda s, p: ReportOutput(
        tldr=["Fewer tools improved accuracy [E1]."], sections=[SectionOut(sub_question_id="Q1", heading="How", body=body)], disagreements=[], gaps=[]
    )
    result = engine.run(engine.plan("q"), PRESETS["standard"])
    lines = result.report.sections[0].body.splitlines()
    assert lines == ["Two phases:", "2. **Verification** is lossless [E1].", "3. Uses GPT-4 as an example."]
    assert [c.claim_id for c in result.checks if c.claim_id.startswith("U")] == ["U1"]
    assert "1 figure(s) stated without a source were removed" in verification_line(result)

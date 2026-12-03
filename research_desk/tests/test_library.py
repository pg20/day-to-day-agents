from desk.config import PRESETS
from desk.lenses import make_brief, verify_stats
from desk.library import Library
from desk.render import brief_markdown, report_markdown
import re

from desk.schemas import AngleOut, BriefOutput, ClaimVerdictOut, MythOut, StatCardOut, VerificationOutput

from .conftest import FakeLLM


def all_supported(system, prompt):
    return VerificationOutput(verdicts=[ClaimVerdictOut(claim_id=c, verdict="supported", rewrite="") for c in re.findall(r"claim_id: (\S+)", prompt)])


def brief_llm(brief_handler, **kwargs):
    return FakeLLM({BriefOutput: brief_handler, VerificationOutput: all_supported}, **kwargs)


def finished_run(make_engine):
    engine, *_ = make_engine()
    return engine.run(engine.plan("Do multi-agent systems beat single agents?"), PRESETS["standard"])


def brief_output():
    return BriefOutput(
        angles=[
            AngleOut(title="Cut your tools", type="data story", why_it_works="Numbers", evidence_strength="strong",
                     hooks=["We deleted 12 tools.", "78%.", "Fewer tools, better agent."], evidence_ids=["E1"])
        ],
        stat_cards=[
            StatCardOut(number="78%", context="accuracy after cutting tools", evidence_id="E1"),
            StatCardOut(number="95%", context="made-up figure", evidence_id="E1"),
            StatCardOut(number="4x", context="token cost of multi-agent", evidence_id="E3"),
        ],
        myths=[MythOut(myth="More agents = better", fact="They cost 4x tokens", evidence_id="E3")],
        pov_prompts=["Have you cut tools from an agent?"],
    )


def test_report_renders_numbered_sources_and_checks(make_engine):
    md = report_markdown(finished_run(make_engine))
    assert "[E1]" not in md and "[1]" in md
    assert "## Sources" in md and "alpha.dev" in md
    assert "## How this was checked" in md
    assert "rejected as not on the page" in md


def test_stat_cards_keep_only_numbers_in_their_quote(make_engine):
    result = finished_run(make_engine)
    kept, dropped = verify_stats(brief_output().stat_cards, result)
    assert [s.number for s in kept] == ["78%", "4x"]
    assert dropped == 1


def test_brief_and_library_roundtrip(make_engine, settings):
    result = finished_run(make_engine)
    llm = brief_llm(lambda s, p: brief_output())
    brief = make_brief(llm, result, "builder")
    assert llm.calls[0][0] == "BriefOutput"
    assert brief.checked
    # "We deleted 12 tools." states a figure that is not in E1's quote: removed by code.
    assert "We deleted 12 tools." not in brief.output.angles[0].hooks

    lib = Library(settings.data_dir)
    run_dir = lib.save_run(result)
    lib.save_brief(result, brief)
    assert (run_dir / "report.md").exists() and (run_dir / "brief_builder.md").exists()

    assert lib.list_runs()[0].run_id == result.run_id
    assert lib.load_run(result.run_id).evidence == result.evidence
    assert lib.load_brief(result.run_id, "builder").stats == brief.stats
    assert lib.load_brief(result.run_id, "pm") is None

    assert [r.run_id for r in lib.find_related("single agent tools")] == [result.run_id]
    assert lib.find_related("kubernetes autoscaling") == []
    assert lib.search_evidence("accuracy")[0]["url"] == "https://alpha.dev/post"

    md = brief_markdown(brief, result)
    assert "Stat cards (verified)" in md and "95%" not in md
    assert "1 stat card(s) dropped" in md


def test_saving_twice_does_not_duplicate(make_engine, settings):
    result = finished_run(make_engine)
    lib = Library(settings.data_dir)
    lib.save_run(result)
    lib.save_run(result)
    assert len(lib.list_runs()) == 1
    assert len(lib.find_related("agents")) == 1


def test_brief_retries_when_model_returns_too_few_angles(make_engine):
    result = finished_run(make_engine)
    one_angle = brief_output()
    five = brief_output()
    five.angles = five.angles * 5
    answers = iter([one_angle, five])
    llm = brief_llm(lambda s, p: next(answers))
    brief = make_brief(llm, result, "builder")
    brief_calls = [prompt for name, prompt in llm.calls if name == "BriefOutput"]
    assert len(brief_calls) == 2 and "only 1 angle" in brief_calls[1]
    assert len(brief.output.angles) == 5


def test_write_briefs_for_saved_run_without_new_research(make_engine, settings, monkeypatch):
    from desk.desk import Desk

    result = finished_run(make_engine)
    desk = Desk(settings)
    desk.library.save_run(result)
    engine, main, *_ = make_engine()
    main.handlers[BriefOutput] = lambda s, p: brief_output()
    main.handlers[VerificationOutput] = all_supported
    monkeypatch.setattr(desk, "_engine", lambda costs, on_event: engine)

    outcome = desk.write_briefs(result.run_id, audiences=("pm",))
    assert set(outcome.briefs) == {"pm"}
    assert desk.library.load_brief(result.run_id, "pm") is not None
    assert {name for name, _ in main.calls} == {"BriefOutput", "VerificationOutput"}  # no plan/search/synthesis


def test_failed_brief_retry_keeps_first_answer(make_engine):
    from desk.llm import LLMError

    result = finished_run(make_engine)
    calls = iter([brief_output(), LLMError("cut off")])

    def answer(s, p):
        nxt = next(calls)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    brief = make_brief(brief_llm(answer), result, "builder")
    assert len(brief.output.angles) == 1  # first answer survives the failed retry


def test_local_models_write_briefs_with_low_reasoning(make_engine):
    result = finished_run(make_engine)
    efforts = []

    class Recorder(FakeLLM):
        def generate(self, *, system, prompt, schema, effort="medium", max_tokens=16000):
            if schema is VerificationOutput:
                return all_supported(system, prompt)
            efforts.append(effort)
            five = brief_output()
            five.angles = five.angles * 5
            return five

    make_brief(Recorder({}, provider="ollama"), result, "builder")
    make_brief(Recorder({}, provider="anthropic"), result, "builder")
    assert efforts == ["low", "medium"]


# ------------------------------------------------------------------ brief checks


def checked_brief(make_engine, output, verdicts=None, fail=False):
    """Run check_brief with a scripted verifier: `verdicts` maps claim text -> (verdict, rewrite)."""
    from desk.lenses import Brief, check_brief
    from desk.llm import LLMError

    result = finished_run(make_engine)
    verdicts = verdicts or {}

    def verify(system, prompt):
        if fail:
            raise LLMError("verifier down")
        out = []
        for claim_id, claim in re.findall(r"claim_id: (\S+)\nclaim: (.*)", prompt):
            verdict, rewrite = verdicts.get(claim, ("supported", ""))
            out.append(ClaimVerdictOut(claim_id=claim_id, verdict=verdict, rewrite=rewrite))
        return VerificationOutput(verdicts=out)

    brief = Brief(audience="builder", output=output, stats=[], dropped_stats=0)
    return check_brief(FakeLLM({VerificationOutput: verify}), brief, result), result


def angle(title, why, hooks, ids):
    return AngleOut(title=title, type="explainer", why_it_works=why, evidence_strength="strong", hooks=hooks, evidence_ids=ids)


def test_brief_check_drops_angles_and_myths_without_real_evidence(make_engine):
    out = BriefOutput(
        angles=[angle("Real", "Fewer tools helped.", ["Cut tools."], ["E1"]), angle("Ghost", "Made up.", ["Trust me."], ["E99"])],
        stat_cards=[],
        myths=[MythOut(myth="m", fact="f", evidence_id="E42")],
        pov_prompts=[],
    )
    brief, _ = checked_brief(make_engine, out)
    assert [a.title for a in brief.output.angles] == ["Real"]
    assert brief.output.myths == [] and (brief.dropped_angles, brief.dropped_myths) == (1, 1)


def test_brief_check_rewrites_overstated_hooks_and_removes_unsupported(make_engine):
    out = BriefOutput(
        angles=[angle("Tools", "Fewer tools raised accuracy.", ["Agents ALWAYS fail with many tools.", "Tools are evil.", "Cut tools."], ["E1"])],
        stat_cards=[],
        myths=[],
        pov_prompts=[],
    )
    brief, _ = checked_brief(
        make_engine,
        out,
        {
            "Agents ALWAYS fail with many tools.": ("partial", "Cutting tools raised accuracy."),
            "Tools are evil.": ("unsupported", ""),
        },
    )
    assert brief.output.angles[0].hooks == ["Cutting tools raised accuracy.", "Cut tools."]
    assert {c.verdict for c in brief.checks} == {"supported", "partial", "unsupported"}


def test_brief_check_rejects_rewrites_that_invent_figures(make_engine):
    out = BriefOutput(angles=[angle("Tools", "Fewer tools helped.", ["Tools hurt.", "Cut tools."], ["E1"])], stat_cards=[], myths=[], pov_prompts=[])
    brief, _ = checked_brief(make_engine, out, {"Tools hurt.": ("partial", "Tools cut accuracy by 40%.")})
    assert brief.output.angles[0].hooks == ["Cut tools."]


def test_angle_with_unsupported_reasoning_is_dropped(make_engine):
    out = BriefOutput(angles=[angle("Bad", "Agents are conscious.", ["Cut tools."], ["E1"])], stat_cards=[], myths=[], pov_prompts=[])
    brief, _ = checked_brief(make_engine, out, {"Agents are conscious.": ("unsupported", "")})
    assert brief.output.angles == [] and brief.dropped_angles == 1


def test_failed_check_keeps_brief_and_warns(make_engine):
    out = BriefOutput(angles=[angle("Tools", "Fewer tools helped.", ["Cut tools."], ["E1"])], stat_cards=[], myths=[], pov_prompts=[])
    brief, result = checked_brief(make_engine, out, fail=True)
    assert not brief.checked and len(brief.output.angles) == 1
    assert "Verify angles and hooks yourself" in brief_markdown(brief, result)


def test_brief_markdown_shows_what_changed(make_engine):
    out = BriefOutput(angles=[angle("Tools", "Fewer tools helped.", ["Tools are evil.", "Cut tools."], ["E1"])], stat_cards=[], myths=[], pov_prompts=[])
    brief, result = checked_brief(make_engine, out, {"Tools are evil.": ("unsupported", "")})
    md = brief_markdown(brief, result)
    assert "3 statements, 2 supported, 0 corrected, 1 removed" in md
    assert "~~Tools are evil.~~" in md


def test_rewrites_that_collide_are_deduplicated(make_engine):
    out = BriefOutput(angles=[angle("Tools", "Fewer tools helped.", ["Tools are bad.", "Tools always hurt.", "Cut tools."], ["E1"])], stat_cards=[], myths=[], pov_prompts=[])
    same = ("partial", "Cutting tools raised accuracy.")
    brief, _ = checked_brief(make_engine, out, {"Tools are bad.": same, "Tools always hurt.": same})
    assert brief.output.angles[0].hooks == ["Cutting tools raised accuracy.", "Cut tools."]

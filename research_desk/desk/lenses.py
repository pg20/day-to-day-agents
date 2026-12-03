"""Lenses turn one research run into outputs for a specific use.

Phase 1: the LinkedIn Brief (one per audience). The Analyst Report lens is the
rendered report itself (see render.py). New lenses plug in here without
touching the engine.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel

from . import prompts
from .grounding import has_figure, number_in_quote
from .llm import LLM, LLMError
from .render import report_markdown
from .schemas import BriefOutput, ClaimCheck, RunResult, StatCardOut, VerificationOutput


@dataclass(frozen=True)
class Audience:
    key: str
    name: str
    who: str
    cares: str
    style: str


AUDIENCES: dict[str, Audience] = {
    "builder": Audience(
        key="builder",
        name="AI engineers / builders (primary)",
        who="Engineers and tech leads building LLM apps and agents.",
        cares="How it works, architecture, code, benchmarks, cost per call, latency, failure modes, tools worth using.",
        style="'I built X, here is what broke', architecture breakdowns, benchmark surprises, contrarian engineering takes.",
    ),
    "pm": Audience(
        key="pm",
        name="Product managers / founders (secondary)",
        who="PMs, founders and product leads deciding what to build with AI.",
        cares="Whether to build it, use cases, ROI, cost, risk, adoption, team impact, decisions and trade-offs.",
        style="Decision frameworks, '3 questions before you...', myths vs reality, business numbers, case studies.",
    ),
}


class VerifiedStat(BaseModel):
    number: str
    context: str
    evidence_id: str
    quote: str
    url: str


class Brief(BaseModel):
    audience: str
    output: BriefOutput
    stats: list[VerifiedStat]
    dropped_stats: int  # stat cards whose number was not in the cited quote
    # Source checks on angles, hooks and myth facts (defaults keep older saved briefs loadable).
    checks: list[ClaimCheck] = []
    dropped_angles: int = 0  # angles with no valid evidence, or nothing left after checks
    dropped_myths: int = 0
    checked: bool = False  # False if the check could not run (the brief is shown with a warning)


def verify_stats(cards: list[StatCardOut], result: RunResult) -> tuple[list[VerifiedStat], int]:
    evidence = {ev.id: ev for ev in result.evidence}
    kept: list[VerifiedStat] = []
    for card in cards:
        ev = evidence.get(card.evidence_id)
        if ev and number_in_quote(card.number, ev.quote):
            kept.append(VerifiedStat(number=card.number, context=card.context, evidence_id=ev.id, quote=ev.quote, url=ev.url))
    return kept, len(cards) - len(kept)


MIN_ANGLES = 3


def make_brief(llm: LLM, result: RunResult, audience_key: str) -> Brief:
    audience = AUDIENCES[audience_key]
    evidence = "\n".join(f'[{ev.id}] {ev.claim} | quote: "{ev.quote}"' for ev in result.evidence)
    system = prompts.BRIEF_SYSTEM.format(
        audience_name=audience.name, audience_who=audience.who, audience_cares=audience.cares, audience_style=audience.style
    )
    prompt = prompts.BRIEF_USER.format(question=result.plan.question, report=report_markdown(result, with_sources=False), evidence=evidence)
    # Local reasoning models (gpt-oss) at "medium" can spend the whole token budget thinking
    # before writing a brief; the research is already done, so "low" is enough there.
    effort = "low" if llm.provider == "ollama" else "medium"
    out = llm.generate(system=system, prompt=prompt, schema=BriefOutput, effort=effort, max_tokens=16000)
    if len(out.angles) < MIN_ANGLES:
        # Smaller models often stop after one angle; one nudge usually fixes it. Keep the richer
        # answer, and never lose the first one if the retry itself fails.
        try:
            retry = llm.generate(
                system=system,
                prompt=prompt + f"\n\nYour previous answer had only {len(out.angles)} angle(s). Return 5 distinct angles.",
                schema=BriefOutput,
                effort="low",  # the content is already known; long reasoning only risks running out of tokens
                max_tokens=16000,
            )
            if len(retry.angles) > len(out.angles):
                out = retry
        except LLMError:
            pass
    stats, dropped = verify_stats(out.stat_cards, result)
    brief = Brief(audience=audience_key, output=out, stats=stats, dropped_stats=dropped)
    return check_brief(llm, brief, result)


# --------------------------------------------------------------- brief checks
#
# Every factual statement in a brief (an angle's "why it works", each hook, each
# myth's fact) is checked against the quotes its angle or myth cites, like report
# claims. Code decides what counts as evidence; the model only judges support.

VERIFY_BATCH = 25
_Claim = tuple[str, str, list[str]]  # (claim_id, text, evidence ids)


def _brief_claims(out: BriefOutput) -> list[_Claim]:
    claims: list[_Claim] = []
    for i, angle in enumerate(out.angles):
        claims.append((f"A{i}W", angle.why_it_works, angle.evidence_ids))
        claims += [(f"A{i}H{j}", hook, angle.evidence_ids) for j, hook in enumerate(angle.hooks)]
    claims += [(f"M{k}", myth.fact, [myth.evidence_id]) for k, myth in enumerate(out.myths)]
    return claims


def check_brief(llm: LLM, brief: Brief, result: RunResult) -> Brief:
    evidence = {ev.id: ev for ev in result.evidence}
    out = brief.output

    # 1. Evidence must exist. An angle or myth citing nothing real has nothing to stand on.
    #    (New objects throughout: the brief we were given is never modified.)
    kept_angles = []
    for angle in out.angles:
        ids = [e for e in angle.evidence_ids if e in evidence]
        if ids:
            kept_angles.append(angle.model_copy(update={"evidence_ids": ids}))
    dropped_angles = len(out.angles) - len(kept_angles)
    kept_myths = [m for m in out.myths if m.evidence_id in evidence]
    dropped_myths = len(out.myths) - len(kept_myths)
    out = out.model_copy(update={"angles": kept_angles, "myths": kept_myths})

    # 2. Figures are checked by code: every number must appear in the cited quotes.
    verdicts: dict[str, tuple[str, str]] = {}  # claim_id -> (verdict, rewrite; "" = remove)
    to_model: list[_Claim] = []
    for claim_id, text, ids in _brief_claims(out):
        quotes = " ".join(evidence[e].quote for e in ids)
        if has_figure(text) and not number_in_quote(text, quotes):
            verdicts[claim_id] = ("unsupported", "")
        else:
            to_model.append((claim_id, text, ids))

    # 3. The rest is judged by the model against the quotes.
    checked = True
    for start in range(0, len(to_model), VERIFY_BATCH):
        batch = to_model[start : start + VERIFY_BATCH]
        blocks = []
        for claim_id, text, ids in batch:
            quotes = "\n".join(f'  [{e}] "{evidence[e].quote}"' for e in ids)
            blocks.append(f"claim_id: {claim_id}\nclaim: {text}\nquotes:\n{quotes}")
        try:
            res = llm.generate(
                system=prompts.BRIEF_VERIFY_SYSTEM,
                prompt="\n\n".join(blocks),
                schema=VerificationOutput,
                effort="low",
                max_tokens=16000,
            )
        except LLMError:
            checked = False
            continue
        for v in res.verdicts:
            verdicts[v.claim_id] = (v.verdict, v.rewrite.strip())

    # 4. Apply: keep supported text, use rewrites, remove what can't be supported.
    checks: list[ClaimCheck] = []
    for claim_id, text, ids in _brief_claims(out):
        if claim_id not in verdicts:
            continue  # its batch failed; left as is and reported as unchecked
        verdict, rewrite = verdicts[claim_id]
        final = text if verdict == "supported" else rewrite
        quotes = " ".join(evidence[e].quote for e in ids)
        if final and has_figure(final) and not number_in_quote(final, quotes):
            final = ""  # a rewrite may not introduce a figure the quotes don't contain
        checks.append(ClaimCheck(claim_id=claim_id, original=text, verdict=verdict, final=final))

    final_text = {c.claim_id: c.final for c in checks}
    angles = []
    for i, angle in enumerate(out.angles):
        why = final_text.get(f"A{i}W", angle.why_it_works)
        hooks = [h for j, hook in enumerate(angle.hooks) if (h := final_text.get(f"A{i}H{j}", hook))]
        hooks = list(dict.fromkeys(hooks))  # two hooks can be rewritten into the same sentence
        if why and hooks:
            angles.append(angle.model_copy(update={"why_it_works": why, "hooks": hooks}))
        else:
            dropped_angles += 1
    myths = []
    for k, myth in enumerate(out.myths):
        fact = final_text.get(f"M{k}", myth.fact)
        if fact:
            myths.append(myth.model_copy(update={"fact": fact}))
        else:
            dropped_myths += 1
    out = out.model_copy(update={"angles": angles, "myths": myths})

    return brief.model_copy(
        update={"output": out, "checks": checks, "dropped_angles": dropped_angles, "dropped_myths": dropped_myths, "checked": checked}
    )

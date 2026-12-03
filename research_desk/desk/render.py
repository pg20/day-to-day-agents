"""Markdown rendering for reports and briefs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .fetch import domain_of
from .grounding import renumber_citations, strip_evidence_mentions
from .schemas import RunResult

if TYPE_CHECKING:
    from .lenses import Brief

STATUS_ICON = {"covered": "✅", "thin": "⚠️", "missing": "❌"}


def _cited(result: RunResult) -> tuple[list[str], list[str]]:
    """All report text with [E#] tags turned into [n] refs, plus the ordered source URLs."""
    r = result.report
    texts = r.tldr + [s.body for s in r.sections] + r.disagreements
    evidence_url = {ev.id: ev.url for ev in result.evidence}
    return renumber_citations(texts, evidence_url)


def report_markdown(result: RunResult, with_sources: bool = True) -> str:
    r = result.report
    texts, urls = _cited(result)
    n_tldr, n_sec = len(r.tldr), len(r.sections)
    tldr, bodies, disagreements = texts[:n_tldr], texts[n_tldr : n_tldr + n_sec], texts[n_tldr + n_sec :]

    out = [f"# {result.plan.question}", "", f"*{result.created_at[:10]} · preset {result.preset} · {len(urls)} sources cited*", "", "## TL;DR"]
    out += [f"- {t}" for t in tldr]
    for section, body in zip(r.sections, bodies):
        out += ["", f"## {section.heading}", "", body]
    if disagreements:
        out += ["", "## Where sources disagree"] + [f"- {d}" for d in disagreements]
    if r.gaps:
        out += ["", "## Gaps & open questions"] + [f"- {g}" for g in r.gaps]

    if with_sources:
        sources = {s.url: s for s in result.sources}
        out += ["", "## Sources"]
        for i, url in enumerate(urls, start=1):
            s = sources.get(url)
            label = f"{s.title} — {s.domain} ({s.tier}{', ' + s.published if s.published else ''})" if s else url
            out.append(f"{i}. [{label}]({url})")
        out += ["", "## How this was checked", "", coverage_table(result), "", verification_line(result), "", stats_line(result)]
    return "\n".join(out) + "\n"


def coverage_table(result: RunResult) -> str:
    questions = {sq.id: sq.question for sq in result.plan.sub_questions}
    rows = ["| | Sub-question | Status | Sources | Note |", "|---|---|---|---|---|"]
    for item in result.coverage:
        rows.append(
            f"| {item.sub_question_id} | {questions.get(item.sub_question_id, '')} | {STATUS_ICON[item.status]} {item.status} "
            f"| {item.domains} | {strip_evidence_mentions(item.reason).replace('|', '/')} |"
        )
    return "\n".join(rows)


def verification_line(result: RunResult) -> str:
    # Claim ids starting with "U" are uncited figures removed by rule, not checked against quotes.
    cited = [x for x in result.checks if not x.claim_id.startswith("U")]
    uncited = len(result.checks) - len(cited)
    supported = sum(x.verdict == "supported" for x in cited)
    fixed = sum(x.verdict != "supported" and bool(x.final) for x in cited)
    removed = sum(not x.final for x in cited)
    line = (
        f"**Claim check:** {len(cited)} cited claims checked against their quotes: {supported} supported, "
        f"{fixed} corrected, {removed} removed."
    )
    if uncited:
        line += f" {uncited} figure(s) stated without a source were removed."
    return line


def stats_line(result: RunResult) -> str:
    s = result.stats
    return (
        f"**Run:** {s.rounds} round(s), {s.queries} searches, {s.pages_fetched} pages read ({s.pages_failed} unreadable), "
        f"{s.quotes_kept} quotes kept, {s.quotes_rejected} rejected as not on the page. "
        f"Stopped: {s.stop_reason}. {s.seconds}s, ${s.cost_usd:.2f}."
    )


def brief_markdown(brief: "Brief", result: RunResult) -> str:
    from .lenses import AUDIENCES

    o = brief.output
    _, urls = _cited(result)
    ref = {url: i for i, url in enumerate(urls, start=1)}
    evidence_url = {ev.id: ev.url for ev in result.evidence}

    def refs(ids: list[str]) -> str:
        nums = sorted({ref[evidence_url[e]] for e in ids if e in evidence_url and evidence_url[e] in ref})
        return "".join(f"[{n}]" for n in nums)

    out = [f"# LinkedIn brief — {AUDIENCES[brief.audience].name}", "", f"**Research:** {result.plan.question}", "", "## Angles"]
    for i, a in enumerate(o.angles, start=1):
        out += ["", f"### {i}. {a.title}", f"*{a.type} · evidence {a.evidence_strength}* {refs(a.evidence_ids)}", "", a.why_it_works, "", "Hooks:"]
        out += [f"- {h}" for h in a.hooks]
    if brief.stats:
        out += ["", "## Stat cards (verified)"]
        for s in brief.stats:
            out += ["", f"> **{s.number}** — {s.context}  ", f'> "{s.quote}" — [{domain_of(s.url)}]({s.url}) ✅']
    if o.myths:
        out += ["", "## Myth vs fact"] + [f"- **Myth:** {m.myth}  \n  **Fact:** {m.fact} {refs([m.evidence_id])}" for m in o.myths]
    out += ["", "## Your POV (answer these before writing)"] + [f"- {p}" for p in o.pov_prompts]
    out += ["", "## How this brief was checked", "", brief_check_summary(brief)]
    changed = [c for c in brief.checks if c.verdict != "supported"]
    if changed:
        out += ["", "<details><summary>What changed</summary>", ""]
        for c in changed:
            out.append(f"- ~~{c.original}~~ → {c.final or '*(removed: not in the sources)*'}")
        out += ["", "</details>"]
    out += ["", "## Sources"] + [f"{n}. {url}" for url, n in ref.items()]
    return "\n".join(out) + "\n"


def brief_check_summary(brief: "Brief") -> str:
    if not brief.checks and not brief.checked:
        return "⚠️ **Not checked against sources.** Verify angles and hooks yourself before posting."
    supported = sum(c.verdict == "supported" for c in brief.checks)
    corrected = sum(c.verdict != "supported" and bool(c.final) for c in brief.checks)
    removed = sum(not c.final for c in brief.checks)
    line = (
        f"Angles, hooks and myth facts were checked against the quotes they cite: {len(brief.checks)} statements, "
        f"{supported} supported, {corrected} corrected, {removed} removed."
    )
    if brief.dropped_angles or brief.dropped_myths:
        line += f" Dropped for lack of evidence: {brief.dropped_angles} angle(s), {brief.dropped_myths} myth(s)."
    if brief.dropped_stats:
        line += f" {brief.dropped_stats} stat card(s) dropped: the number was not in the cited quote."
    if not brief.checked:
        line += " ⚠️ Part of the check failed; unchecked statements are left as written."
    return line

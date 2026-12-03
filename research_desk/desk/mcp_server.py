"""MCP server so Claude Code (or any MCP client) can use the Research Desk.

Run:  .venv/bin/python -m desk.mcp_server
Register with Claude Code (from the research_desk folder):
    claude mcp add research-desk -- "$PWD/.venv/bin/python" -m desk.mcp_server
"""

from __future__ import annotations

from fastmcp import FastMCP

from .config import PRESETS
from .desk import Desk
from .lenses import AUDIENCES
from .render import brief_markdown, report_markdown

mcp = FastMCP("research-desk")
_desk: Desk | None = None


def desk() -> Desk:
    global _desk
    if _desk is None:
        _desk = Desk()
    return _desk


@mcp.tool
def research(question: str, preset: str = "standard", audiences: list[str] | None = None) -> str:
    """Run deep research on a question: plan, search, read sources, verify claims, and write
    LinkedIn briefs. Takes 1-10 minutes and costs up to the preset's budget
    (quick $0.40, standard $1, deep $3). Returns the report path, TL;DR and brief paths."""
    if preset not in PRESETS:
        return f"Unknown preset {preset!r}. Choose one of {list(PRESETS)}."
    chosen = tuple(audiences or ["builder", "pm"])
    outcome = desk().research(question, preset=preset, audiences=chosen)
    r = outcome.result
    lines = [f"Run {r.run_id} ({r.stats.stop_reason}, ${r.stats.cost_usd:.2f})", f"Report: {outcome.run_dir}/report.md"]
    lines += [f"Brief ({k}): {outcome.run_dir}/brief_{k}.md" for k in outcome.briefs]
    lines += ["", "TL;DR:"] + [f"- {t}" for t in r.report.tldr]
    return "\n".join(lines)


@mcp.tool
def list_research(limit: int = 20) -> str:
    """List past research runs, newest first."""
    runs = desk().library.list_runs(limit)
    return "\n".join(f"{r.run_id} | {r.created_at[:10]} | {r.question}" for r in runs) or "No research yet."


@mcp.tool
def find_related_research(topic: str) -> str:
    """Find past research runs related to a topic, to avoid repeating work."""
    runs = desk().related(topic)
    return "\n".join(f"{r.run_id} | {r.created_at[:10]} | {r.question}" for r in runs) or "Nothing related found."


@mcp.tool
def get_report(run_id: str) -> str:
    """Return the full markdown report of a past run, with sources and checks."""
    return report_markdown(desk().library.load_run(run_id))


@mcp.tool
def get_brief(run_id: str, audience: str = "builder") -> str:
    """Return the LinkedIn brief of a past run for an audience ('builder' or 'pm')."""
    if audience not in AUDIENCES:
        return f"Unknown audience {audience!r}. Choose one of {list(AUDIENCES)}."
    lib = desk().library
    brief = lib.load_brief(run_id, audience)
    return brief_markdown(brief, lib.load_run(run_id)) if brief else f"No {audience} brief for {run_id}."


@mcp.tool
def write_brief(run_id: str, audience: str = "builder") -> str:
    """(Re)write the LinkedIn brief for a past run without redoing the research
    (e.g. after a failure, or for an audience that was skipped)."""
    if audience not in AUDIENCES:
        return f"Unknown audience {audience!r}. Choose one of {list(AUDIENCES)}."
    outcome = desk().write_briefs(run_id, audiences=(audience,))
    brief = outcome.briefs.get(audience)
    return brief_markdown(brief, outcome.result) if brief else f"Writing the {audience} brief failed; see the server log."


@mcp.tool
def search_evidence(text: str) -> str:
    """Search verified quotes collected in all past research (claim, quote, source URL)."""
    rows = desk().library.search_evidence(text)
    return "\n\n".join(f'{r["claim"]}\n  "{r["quote"]}"\n  {r["url"]} ({r["run_id"]})' for r in rows) or "No matching evidence."


if __name__ == "__main__":
    mcp.run()

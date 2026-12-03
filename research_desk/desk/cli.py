"""Command line interface.

    python -m desk research "question" [--preset standard] [--audience builder pm] [--yes]
    python -m desk runs
    python -m desk brief RUN_ID [--audience builder pm]     (re)write briefs for a saved run
    python -m desk show RUN_ID [--brief builder]
    python -m desk watchlist list | add URL [--name N] [--priority high] [--audience builder] | remove URL
"""

from __future__ import annotations

import argparse
import logging
import sys

from .config import PRESETS, ConfigError
from .desk import Desk
from .engine import Event, ResearchError
from .lenses import AUDIENCES
from .llm import LLMError
from .render import brief_markdown, report_markdown
from .schemas import ResearchPlan
from .search import SearchError


def _print_event(event: Event) -> None:
    prefix = {"warn": "  ! ", "round": "\n> ", "done": "\n✓ "}.get(event.kind, "  · ")
    print(prefix + event.message, flush=True)


def _show_plan(plan: ResearchPlan) -> None:
    print(f"\nPlan for: {plan.question}" + ("  (time-sensitive)" if plan.time_sensitive else ""))
    for sq in plan.sub_questions:
        print(f"  {sq.id}. {sq.question}\n      success: {sq.success_criterion}\n      queries: {' | '.join(sq.search_queries)}")


def _edit_plan(plan: ResearchPlan) -> ResearchPlan | None:
    """Minimal terminal plan review: drop sub-questions or abort."""
    while True:
        answer = input("\n[Enter] run · d Q2 = drop Q2 · q = quit: ").strip()
        if answer == "":
            return plan
        if answer.lower() == "q":
            return None
        parts = answer.split()
        if len(parts) == 2 and parts[0].lower() == "d":
            remaining = [sq for sq in plan.sub_questions if sq.id.lower() != parts[1].lower()]
            if remaining and len(remaining) < len(plan.sub_questions):
                plan = plan.model_copy(update={"sub_questions": remaining})
                _show_plan(plan)
                continue
        print("Not understood.")


def cmd_research(desk: Desk, args: argparse.Namespace) -> int:
    for past in desk.related(args.question)[:3]:
        print(f"Related past research: {past.created_at[:10]} — {past.question}  ({past.run_id})")
    plan = desk.plan(args.question)
    _show_plan(plan)
    if not args.yes:
        plan = _edit_plan(plan)
        if plan is None:
            print("Cancelled.")
            return 0
    outcome = desk.run(plan, preset=args.preset, audiences=tuple(args.audience), on_event=_print_event)
    print(f"\nSaved to {outcome.run_dir}")
    print(f"Report: {outcome.run_dir}/report.md")
    for key in outcome.briefs:
        print(f"Brief ({key}): {outcome.run_dir}/brief_{key}.md")
    return 0


def cmd_brief(desk: Desk, args: argparse.Namespace) -> int:
    outcome = desk.write_briefs(args.run_id, audiences=tuple(args.audience), on_event=_print_event)
    for key in outcome.briefs:
        print(f"Brief ({key}): {outcome.run_dir}/brief_{key}.md")
    return 0 if len(outcome.briefs) == len(args.audience) else 1


def cmd_runs(desk: Desk, args: argparse.Namespace) -> int:
    runs = desk.library.list_runs()
    if not runs:
        print("No research yet. Try: python -m desk research \"your question\"")
    for r in runs:
        print(f"{r.run_id}  ${r.cost_usd or 0:.2f}  {r.n_sources} sources  {r.question}")
    return 0


def cmd_show(desk: Desk, args: argparse.Namespace) -> int:
    result = desk.library.load_run(args.run_id)
    if args.brief:
        brief = desk.library.load_brief(args.run_id, args.brief)
        if brief is None:
            print(f"No {args.brief} brief for this run.", file=sys.stderr)
            return 1
        print(brief_markdown(brief, result))
    else:
        print(report_markdown(result))
    return 0


def cmd_watchlist(desk: Desk, args: argparse.Namespace) -> int:
    wl = desk.watchlist
    if args.action == "list":
        if not wl.entries:
            print("Watchlist is empty. Add one: python -m desk watchlist add https://example.com --priority high")
        for e in wl.entries:
            print(f"{e.priority:7} {e.type:9} {e.audience:8} {e.name}  {e.url}")
        return 0
    if not args.url:
        print("A URL is required.", file=sys.stderr)
        return 2
    if args.action == "add":
        entry = wl.add(args.url, name=args.name or "", audience=args.audience, priority=args.priority)
        wl.save()
        print(f"Added {entry.name} ({entry.type}, {entry.priority})")
    else:
        if not wl.remove(args.url):
            print("Not on the watchlist.", file=sys.stderr)
            return 1
        wl.save()
        print("Removed.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m desk", description="Research Desk: deep research for content")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("research", help="research a question and write briefs")
    r.add_argument("question")
    r.add_argument("--preset", choices=list(PRESETS), default="standard")
    r.add_argument("--audience", nargs="+", choices=list(AUDIENCES), default=["builder", "pm"])
    r.add_argument("--yes", action="store_true", help="skip plan review")

    b = sub.add_parser("brief", help="(re)write LinkedIn briefs for a saved run")
    b.add_argument("run_id")
    b.add_argument("--audience", nargs="+", choices=list(AUDIENCES), default=["builder", "pm"])

    sub.add_parser("runs", help="list past research")

    s = sub.add_parser("show", help="print a past report or brief")
    s.add_argument("run_id")
    s.add_argument("--brief", choices=list(AUDIENCES))

    w = sub.add_parser("watchlist", help="manage sources and creators")
    w.add_argument("action", choices=["list", "add", "remove"])
    w.add_argument("url", nargs="?")
    w.add_argument("--name")
    w.add_argument("--priority", choices=["high", "normal", "banned"], default="normal")
    w.add_argument("--audience", choices=["builder", "pm", "both"], default="both")
    return p


COMMANDS = {"research": cmd_research, "brief": cmd_brief, "runs": cmd_runs, "show": cmd_show, "watchlist": cmd_watchlist}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        return COMMANDS[args.command](Desk(), args)
    except (ConfigError, LLMError, SearchError, ResearchError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130

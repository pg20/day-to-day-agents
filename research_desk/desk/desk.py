"""The Desk: one entry point that wires settings, providers, engine, lenses and library.

The CLI, the Streamlit dashboard and the MCP server all go through this class,
so they behave the same way.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import PRESETS, Settings
from .costs import CostTracker
from .engine import EventHandler, ResearchEngine
from .lenses import AUDIENCES, Brief, make_brief
from .library import Library, RunSummary
from .llm import LLMError, make_llm
from .schemas import ResearchPlan, RunResult
from .search import make_search
from .watchlist import Watchlist


@dataclass
class Outcome:
    result: RunResult
    briefs: dict[str, Brief]
    run_dir: str


class Desk:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.library = Library(self.settings.data_dir)

    @property
    def watchlist(self) -> Watchlist:
        # Re-read each time so edits from the dashboard or the file apply immediately.
        return Watchlist(self.settings.watchlist_path)

    def _engine(self, costs: CostTracker, on_event: EventHandler | None) -> ResearchEngine:
        return ResearchEngine(
            settings=self.settings,
            main=make_llm("main", self.settings, costs),
            worker=make_llm("worker", self.settings, costs),
            search=make_search(self.settings, costs),
            costs=costs,
            watchlist=self.watchlist,
            on_event=on_event,
        )

    def related(self, question: str) -> list[RunSummary]:
        return self.library.find_related(question)

    def plan(self, question: str, on_event: EventHandler | None = None) -> ResearchPlan:
        costs = CostTracker()
        return self._engine(costs, on_event).plan(question)

    def run(
        self,
        plan: ResearchPlan,
        preset: str = "standard",
        audiences: tuple[str, ...] = ("builder", "pm"),
        on_event: EventHandler | None = None,
    ) -> Outcome:
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; choose from {list(PRESETS)}")
        _check_audiences(audiences)

        costs = CostTracker()
        engine = self._engine(costs, on_event)
        result = engine.run(plan, PRESETS[preset])
        run_dir = self.library.save_run(result)
        briefs = self._write_briefs(engine, costs, result, audiences)
        return Outcome(result=result, briefs=briefs, run_dir=str(run_dir))

    def write_briefs(self, run_id: str, audiences: tuple[str, ...] = ("builder", "pm"), on_event: EventHandler | None = None) -> Outcome:
        """(Re)write briefs for a saved run without redoing the research.

        Use it when a brief failed (timeout, laptop asleep), for an audience you skipped,
        or after improving the brief prompt.
        """
        _check_audiences(audiences)
        result = self.library.load_run(run_id)
        costs = CostTracker()
        costs.add_usd("research (earlier)", result.stats.cost_usd)
        engine = self._engine(costs, on_event)
        briefs = self._write_briefs(engine, costs, result, audiences)
        return Outcome(result=result, briefs=briefs, run_dir=str(self.library.runs_dir / run_id))

    def _write_briefs(self, engine: ResearchEngine, costs: CostTracker, result: RunResult, audiences: tuple[str, ...]) -> dict[str, Brief]:
        briefs: dict[str, Brief] = {}
        for key in audiences:
            engine.emit("brief", f"Writing {AUDIENCES[key].name} brief")
            try:
                briefs[key] = make_brief(engine.main, result, key)
            except LLMError as exc:  # the report is saved; `python -m desk brief <run_id>` retries
                engine.emit("warn", f"{AUDIENCES[key].name} brief failed: {str(exc).rstrip('.')}. Retry with: python -m desk brief {result.run_id}")
                continue
            self.library.save_brief(result, briefs[key])

        # Briefs cost money too: record the running total on the saved run.
        result.stats.cost_usd = round(costs.spent, 4)
        result.stats.cost_breakdown = costs.breakdown()
        self.library.save_run(result)
        return briefs

    def research(self, question: str, preset: str = "standard", audiences: tuple[str, ...] = ("builder", "pm"), on_event: EventHandler | None = None) -> Outcome:
        """Plan and run without a human checkpoint (CLI --yes, MCP, evals)."""
        return self.run(self.plan(question, on_event), preset, audiences, on_event)


def _check_audiences(audiences: tuple[str, ...]) -> None:
    unknown = set(audiences) - set(AUDIENCES)
    if unknown:
        raise ValueError(f"Unknown audience(s) {sorted(unknown)}; choose from {list(AUDIENCES)}")

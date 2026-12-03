"""Research library: every run saved to disk and indexed in SQLite.

Layout:
    data/library.db             index of runs, sources and evidence (+ full-text search)
    data/runs/<run_id>/         run.json, report.md, brief_<audience>.md

The index makes old research findable ("already covered on Nov 12") and
reusable by later lenses and use cases.
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path

from pydantic import BaseModel

from .lenses import Brief
from .render import brief_markdown, report_markdown
from .schemas import RunResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    question TEXT NOT NULL,
    preset TEXT NOT NULL,
    stop_reason TEXT,
    cost_usd REAL,
    n_sources INTEGER,
    n_evidence INTEGER,
    tldr TEXT
);
CREATE TABLE IF NOT EXISTS sources (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    url TEXT NOT NULL,
    domain TEXT,
    title TEXT,
    tier TEXT,
    quality REAL,
    published TEXT,
    PRIMARY KEY (run_id, url)
);
CREATE TABLE IF NOT EXISTS evidence (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    evidence_id TEXT NOT NULL,
    sub_question_id TEXT,
    claim TEXT,
    quote TEXT,
    url TEXT,
    PRIMARY KEY (run_id, evidence_id)
);
CREATE VIRTUAL TABLE IF NOT EXISTS runs_fts USING fts5(run_id UNINDEXED, question, tldr, claims);
"""

STOPWORDS = set(
    "a an and are as at be by can do does for from how i in is it its of on or should the this to vs what when which who why will with "
    "my our your their you we they".split()
)


class RunSummary(BaseModel):
    run_id: str
    created_at: str
    question: str
    preset: str
    stop_reason: str | None
    cost_usd: float | None
    n_sources: int
    n_evidence: int


class Library:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.runs_dir = data_dir / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = data_dir / "library.db"
        with closing(self._connect()) as db:
            db.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    # ----------------------------------------------------------------- write

    def save_run(self, result: RunResult) -> Path:
        run_dir = self.runs_dir / result.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run.json").write_text(result.model_dump_json(indent=2))
        (run_dir / "report.md").write_text(report_markdown(result))

        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    result.run_id, result.created_at, result.plan.question, result.preset, result.stats.stop_reason,
                    result.stats.cost_usd, len(result.sources), len(result.evidence), "\n".join(result.report.tldr),
                ),
            )
            db.executemany(
                "INSERT OR REPLACE INTO sources VALUES (?,?,?,?,?,?,?)",
                [(result.run_id, s.url, s.domain, s.title, s.tier, s.quality, s.published) for s in result.sources],
            )
            db.executemany(
                "INSERT OR REPLACE INTO evidence VALUES (?,?,?,?,?,?)",
                [(result.run_id, e.id, e.sub_question_id, e.claim, e.quote, e.url) for e in result.evidence],
            )
            db.execute("DELETE FROM runs_fts WHERE run_id = ?", (result.run_id,))
            db.execute(
                "INSERT INTO runs_fts VALUES (?,?,?,?)",
                (result.run_id, result.plan.question, "\n".join(result.report.tldr), "\n".join(e.claim for e in result.evidence)),
            )
        return run_dir

    def save_brief(self, result: RunResult, brief: Brief) -> Path:
        run_dir = self.runs_dir / result.run_id
        (run_dir / f"brief_{brief.audience}.json").write_text(brief.model_dump_json(indent=2))
        path = run_dir / f"brief_{brief.audience}.md"
        path.write_text(brief_markdown(brief, result))
        return path

    # ------------------------------------------------------------------ read

    def list_runs(self, limit: int = 50) -> list[RunSummary]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT run_id, created_at, question, preset, stop_reason, cost_usd, n_sources, n_evidence "
                "FROM runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [RunSummary(**dict(r)) for r in rows]

    def load_run(self, run_id: str) -> RunResult:
        path = self.runs_dir / run_id / "run.json"
        if not path.exists():
            raise FileNotFoundError(f"No run {run_id!r} in {self.runs_dir}")
        return RunResult.model_validate_json(path.read_text())

    def load_brief(self, run_id: str, audience: str) -> Brief | None:
        path = self.runs_dir / run_id / f"brief_{audience}.json"
        return Brief.model_validate_json(path.read_text()) if path.exists() else None

    def find_related(self, text: str, limit: int = 5) -> list[RunSummary]:
        """Past runs that share keywords with `text` (best matches first)."""
        words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 2]
        if not words:
            return []
        match = " OR ".join(f'"{w}"' for w in dict.fromkeys(words))
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT r.run_id, r.created_at, r.question, r.preset, r.stop_reason, r.cost_usd, r.n_sources, r.n_evidence "
                "FROM runs_fts f JOIN runs r ON r.run_id = f.run_id WHERE runs_fts MATCH ? ORDER BY bm25(runs_fts) LIMIT ?",
                (match, limit),
            ).fetchall()
        return [RunSummary(**dict(r)) for r in rows]

    def search_evidence(self, text: str, limit: int = 20) -> list[dict]:
        """Evidence from past runs whose claim or quote mentions any keyword."""
        words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 2][:8]
        if not words:
            return []
        where = " OR ".join("(lower(claim) LIKE ? OR lower(quote) LIKE ?)" for _ in words)
        params = [p for w in words for p in (f"%{w}%", f"%{w}%")]
        with closing(self._connect()) as db:
            rows = db.execute(f"SELECT run_id, evidence_id, claim, quote, url FROM evidence WHERE {where} LIMIT ?", (*params, limit)).fetchall()
        return [dict(r) for r in rows]

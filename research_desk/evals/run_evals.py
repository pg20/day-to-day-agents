"""Evals: Research Desk vs a single-pass baseline on questions with known answers.

    .venv/bin/python -m evals.run_evals --limit 3 --preset quick     # small, cheap check
    .venv/bin/python -m evals.run_evals                              # full set (asks before spending)

Baseline = what most "research agents" do: one search, read the top pages,
one model call writes a cited answer. No plan, no coverage loop, no quote
checks, no claim verification.

Metrics per question:
- fact recall: share of expected facts present in the answer (judged by the main model)
- quotes rejected: model-invented quotes caught by the page check (desk only)
- claims corrected: cited claims the verifier fixed or removed (desk only)
- cost and time

Results go to evals/results/<timestamp>.json and .md. Eval runs use their own
library folder so they never mix with your real research.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from desk.config import PRESETS, Settings  # noqa: E402
from desk.costs import CostTracker  # noqa: E402
from desk.desk import Desk  # noqa: E402
from desk.fetch import fetch_page  # noqa: E402
from desk.llm import LLM, make_llm  # noqa: E402
from desk.render import report_markdown  # noqa: E402
from desk.search import make_search  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
BASELINE_PAGES = 4
BASELINE_CHARS = 4000


class BaselineAnswer(BaseModel):
    answer: str


class FactCheck(BaseModel):
    fact: str
    present: bool


class Judgement(BaseModel):
    facts: list[FactCheck]


JUDGE_SYSTEM = """You grade a research answer against a list of expected facts.
For each expected fact, present=true only if the answer clearly states it (paraphrase is fine; vague or contradicting statements are false).
Return the facts in the given order, copied exactly."""


def judge(llm: LLM, answer: str, facts: list[str]) -> float:
    out = llm.generate(
        system=JUDGE_SYSTEM,
        prompt="Expected facts:\n" + "\n".join(f"- {f}" for f in facts) + f"\n\nAnswer:\n{answer}",
        schema=Judgement,
        effort="low",
        max_tokens=4000,
    )
    present = sum(f.present for f in out.facts[: len(facts)])
    return present / len(facts)


def run_baseline(settings: Settings, question: str) -> dict:
    costs = CostTracker()
    started = time.monotonic()
    llm = make_llm("main", settings, costs)
    hits = make_search(settings, costs).search(question, BASELINE_PAGES)
    pages = [p for p in (fetch_page(h.url, settings.fetch_timeout_s) for h in hits) if p]
    context = "\n\n".join(f"[{i}] {p.title} ({p.url})\n{p.text[:BASELINE_CHARS]}" for i, p in enumerate(pages, start=1))
    out = llm.generate(
        system="Answer the question using the sources. Cite sources as [n].",
        prompt=f"Question: {question}\n\nSources:\n{context or '(no sources found)'}",
        schema=BaselineAnswer,
        effort="medium",
    )
    return {"answer": out.answer, "cost": costs.spent, "seconds": time.monotonic() - started, "sources": len(pages)}


def run_desk(desk: Desk, question: str, preset: str) -> dict:
    started = time.monotonic()
    outcome = desk.research(question, preset=preset, audiences=())
    r = outcome.result
    return {
        "answer": report_markdown(r, with_sources=False),
        "cost": r.stats.cost_usd,
        "seconds": time.monotonic() - started,
        "sources": len(r.sources),
        "quotes_rejected": r.stats.quotes_rejected,
        "quotes_kept": r.stats.quotes_kept,
        "claims_checked": len(r.checks),
        "claims_corrected": sum(c.verdict != "supported" for c in r.checks),
        "stop_reason": r.stats.stop_reason,
        "run_id": r.run_id,
    }


def summarize(rows: list[dict]) -> str:
    def avg(system: str, key: str) -> float:
        vals = [row[system][key] for row in rows if row.get(system) and key in row[system]]
        return sum(vals) / len(vals) if vals else float("nan")

    lines = [
        "| System | Fact recall | Cost / question | Time / question | Sources | Invented quotes caught | Claims corrected |",
        "|---|---|---|---|---|---|---|",
    ]
    for system in ("baseline", "desk"):
        if not any(row.get(system) for row in rows):
            continue
        caught = sum(row[system].get("quotes_rejected", 0) for row in rows if row.get(system))
        corrected = sum(row[system].get("claims_corrected", 0) for row in rows if row.get(system))
        extra = (f"{caught}", f"{corrected}") if system == "desk" else ("n/a", "n/a")
        lines.append(
            f"| {system} | {avg(system, 'recall'):.0%} | ${avg(system, 'cost'):.3f} | {avg(system, 'seconds'):.0f}s "
            f"| {avg(system, 'sources'):.1f} | {extra[0]} | {extra[1]} |"
        )
    lines += ["", "| Question | Baseline recall | Desk recall |", "|---|---|---|"]
    for row in rows:
        b = row.get("baseline", {}).get("recall")
        d = row.get("desk", {}).get("recall")
        lines.append(f"| {row['id']} | {'' if b is None else f'{b:.0%}'} | {'' if d is None else f'{d:.0%}'} |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=list(PRESETS), default="quick")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--only", choices=["desk", "baseline"])
    parser.add_argument("--yes", action="store_true", help="don't ask before spending")
    args = parser.parse_args()

    questions = yaml.safe_load((EVAL_DIR / "questions.yaml").read_text())[: args.limit]
    settings = dataclasses.replace(Settings.from_env(), data_dir=RESULTS_DIR / "library")
    systems = [args.only] if args.only else ["baseline", "desk"]
    max_cost = len(questions) * (("desk" in systems) * PRESETS[args.preset].max_cost_usd + ("baseline" in systems) * 0.10)
    print(f"{len(questions)} questions × {systems} on {settings.describe()}")
    print(f"Worst-case cost: ${max_cost:.2f} (typical runs use far less; local Ollama runs are free)")
    if not args.yes and input("Run? [y/N] ").strip().lower() != "y":
        return 0

    desk = Desk(settings)
    judge_costs = CostTracker()
    judge_llm = make_llm("main", settings, judge_costs)
    rows: list[dict] = []
    for q in questions:
        row: dict = {"id": q["id"], "question": q["question"]}
        for system in systems:
            print(f"[{q['id']}] {system}…", flush=True)
            try:
                out = run_baseline(settings, q["question"]) if system == "baseline" else run_desk(desk, q["question"], args.preset)
                out["recall"] = judge(judge_llm, out["answer"], q["facts"])
                print(f"    recall {out['recall']:.0%}, ${out['cost']:.3f}, {out['seconds']:.0f}s")
            except Exception as exc:  # one failed question must not lose the whole eval
                print(f"    failed: {exc}")
                out = {"error": str(exc)}
            row[system] = out if "error" not in out else {}
            row[f"{system}_error"] = out.get("error")
        rows.append(row)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    table = summarize(rows)
    meta = f"Preset `{args.preset}` · models {settings.describe()} · judge cost ${judge_costs.spent:.3f}"
    (RESULTS_DIR / f"{stamp}.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=2))
    (RESULTS_DIR / f"{stamp}.md").write_text(f"# Eval {stamp}\n\n{meta}\n\n{table}\n")
    print("\n" + table + f"\n\nSaved evals/results/{stamp}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Eval harness: does the agent get exact answers, and how often does it fix itself?

Ground truth is computed directly with pandas from the same CSV, so the eval is
honest: an answer passes only if it contains the exact figures.

    python evals.py                  # every question once, default model
    python evals.py --runs 3         # 3 runs per question (models are not deterministic)
    AGENT_MODEL=qwen3.5:9b python evals.py

Writes evals/results.md and evals/results.json.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from agent import DataAgent

HERE = Path(__file__).parent
CSV = HERE / "sample_data" / "sales.csv"


@dataclass
class Case:
    question: str
    numbers: list[float] = field(default_factory=list)  # every one must appear in the answer
    contains: list[str] = field(default_factory=list)  # every word must appear (case-insensitive)
    first_of: tuple[list[str], str] | None = None  # of these candidates, the first mentioned must be X


def build_cases(df: pd.DataFrame) -> list[Case]:
    d = df.copy()
    d["rev"] = pd.to_numeric(d["Revenue ($)"].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
    d["reg"] = d["Region"].str.strip().str.title()
    d["date"] = pd.to_datetime(d["Order Date"])

    by_region = d.groupby("reg")["rev"].sum().round(2).sort_values(ascending=False)
    monthly = d.groupby(d["date"].dt.month)["rev"].sum().round(2)
    peak_month = pd.Timestamp(2025, int(monthly.idxmax()), 1).strftime("%B")
    online = d[d["Channel"] == "Online"]
    rpu = (online.groupby("Product")["rev"].sum() / online.groupby("Product")["Units"].sum()).sort_values()
    q4 = d[d["date"].dt.month >= 10].groupby("Channel")["rev"].sum().round(2).sort_values()
    regions, products, channels = list(by_region.index), sorted(d["Product"].unique()), sorted(d["Channel"].unique())

    return [
        Case(
            "What was total revenue by region? Which region is top?",
            numbers=list(by_region.values),
            first_of=(regions, by_region.index[0]),
        ),
        Case(
            "Which month of 2025 had the highest revenue, and how much was it?",
            numbers=[monthly.max()],
            contains=[peak_month],
        ),
        Case(
            "Which product has the highest revenue per unit in the Online channel?",
            first_of=(products, rpu.index[-1]),
        ),
        Case("How many orders are missing a revenue value?", numbers=[int(d["rev"].isna().sum())]),
        Case(
            "How many Laptop units were sold in the South region?",
            numbers=[float(d[(d["reg"] == "South") & (d["Product"] == "Laptop")]["Units"].sum())],
        ),
        Case(
            "Which sales channel brought in the most revenue in Q4 2025 (October to December), and how much?",
            numbers=[q4.iloc[-1]],
            first_of=(channels, q4.index[-1]),
        ),
        Case("What is the total revenue across all orders?", numbers=[round(d["rev"].sum(), 2)]),
    ]


# --------------------------------------------------------------------------- #
# Grading
# --------------------------------------------------------------------------- #


def _numbers_in(text: str) -> list[float]:
    # "237,065.25" / "237 065.25" (narrow no-break space) -> 237065.25
    text = re.sub(r"(?<=\d)[,   ](?=\d{3}\b)", "", text)
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]


def _close(a: float, b: float) -> bool:
    return abs(a - b) < 0.006 or (b >= 1000 and abs(a - b) <= 0.5)  # allow whole-dollar rounding


_RANK_WORDS = re.compile(r"\b(top|highest|most|largest|leads?|leading|best|peak|biggest|winner)\b")


def grade(case: Case, answer: str) -> tuple[bool, list[str]]:
    problems = []
    found = _numbers_in(answer)
    for n in case.numbers:
        if not any(_close(f, n) for f in found):
            problems.append(f"missing number {n:,}")
    low = answer.lower()
    for w in case.contains:
        if w.lower() not in low:
            problems.append(f"missing '{w}'")
    if case.first_of:
        candidates, expected = case.first_of
        # Tables are often alphabetical, so look for the winner on the line that
        # announces it ("top", "highest"...); fall back to the first mention overall.
        lines = [ln for ln in low.splitlines() if _RANK_WORDS.search(ln)]
        named = None
        for text in lines + [low]:
            positions = {c: text.find(c.lower()) for c in candidates if c.lower() in text}
            if positions:
                named = min(positions, key=positions.get)
                break
        if named != expected:
            problems.append(f"named {named!r} as the answer, expected {expected!r}")
    return not problems, problems


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--only", type=int, nargs="*", help="question numbers to run (1-based)")
    ap.add_argument("--label", default="", help="what changed since the last run, for evals/HISTORY.md")
    args = ap.parse_args()

    df = pd.read_csv(CSV)
    cases = build_cases(df)
    picked = [(i, c) for i, c in enumerate(cases, 1) if not args.only or i in args.only]
    rows = []
    model = DataAgent(df, client=object()).model  # resolve model name without a real client

    for i, case in picked:
        for run in range(1, args.runs + 1):
            agent = DataAgent(df)
            t0 = time.time()
            res = agent.run(case.question)
            secs = time.time() - t0
            ok, problems = grade(case, res.answer)
            rows.append(
                {
                    "q": i,
                    "run": run,
                    "question": case.question,
                    "passed": ok,
                    "problems": problems,
                    "tool_calls": res.tool_calls,
                    "errors": sum(e.kind == "tool_error" for e in res.events),
                    "self_corrections": res.self_corrections,
                    "seconds": round(secs, 1),
                    "stop_reason": res.stop_reason,
                    "answer": res.answer,
                }
            )
            mark = "PASS" if ok else "FAIL"
            print(f"Q{i} run {run}: {mark}  {secs:5.0f}s  tools={res.tool_calls} "
                  f"fixes={res.self_corrections}  {'; '.join(problems)}", flush=True)

    n = len(rows)
    passed = sum(r["passed"] for r in rows)
    with_err = [r for r in rows if r["errors"]]
    recovered = [r for r in with_err if r["passed"]]
    summary = {
        "model": model,
        "runs": n,
        "accuracy": passed / n if n else 0,
        "runs_with_errors": len(with_err),
        "recovered_and_correct": len(recovered),
        "self_corrections": sum(r["self_corrections"] for r in rows),
        "median_seconds": float(pd.Series([r["seconds"] for r in rows]).median()) if n else 0,
        "cases": [asdict(c) for c in cases],
    }

    out = HERE / "evals"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, default=str))
    lines = [
        f"# Eval results · `{model}`",
        "",
        f"- **Accuracy:** {passed}/{n} answers had the exact figures ({summary['accuracy']:.0%})",
        f"- **Hit an error mid-run:** {len(with_err)}/{n} · of those, still correct: {len(recovered)}",
        f"- **Self-corrections:** {summary['self_corrections']}",
        f"- **Median time per question:** {summary['median_seconds']:.0f}s",
        "",
        "| # | Run | Result | Tool calls | Errors | Self-corrections | Time | Notes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['q']} | {r['run']} | {'✅' if r['passed'] else '❌'} | {r['tool_calls']} | {r['errors']} | "
            f"{r['self_corrections']} | {r['seconds']:.0f}s | {'; '.join(r['problems'])} |"
        )
    lines += ["", "## Questions", ""] + [f"{i}. {c.question}" for i, c in enumerate(cases, 1)]
    (out / "results.md").write_text("\n".join(lines) + "\n")

    # Keep every run: a timestamped copy in evals/runs/ plus one line in evals/HISTORY.md.
    stamp = time.strftime("%Y-%m-%d_%H%M")
    runs_dir = out / "runs"
    runs_dir.mkdir(exist_ok=True)
    name = f"{stamp}_{model.replace(':', '-')}"
    (runs_dir / f"{name}.md").write_text("\n".join(lines) + "\n")
    (runs_dir / f"{name}.json").write_text((out / "results.json").read_text())
    append_history(out / "HISTORY.md", stamp, model, args.label, summary, passed, n, f"runs/{name}.md")
    print(f"\n{passed}/{n} correct · wrote {out / 'results.md'} and {runs_dir / name}.md")


HISTORY_HEADER = """# Eval history

Every run of `python evals.py`, oldest first. Ground truth computed with pandas.
Small sample, and local models vary run to run, so compare trends, not single runs.

| Run | Change | Accuracy | Runs with an error → still correct | Self-corrections | Median time | Details |
|---|---|---|---|---|---|---|
"""


def append_history(path: Path, stamp: str, model: str, label: str, summary: dict,
                   passed: int, n: int, link: str) -> None:
    """Add one row to the table in HISTORY.md (inside the table, not after any notes)."""
    if not path.exists():
        path.write_text(HISTORY_HEADER)
    lines = path.read_text().splitlines()
    table_rows = [i for i, ln in enumerate(lines) if ln.startswith("| ")]
    run_no = max(len(table_rows) - 1, 0) + 1  # minus the header row
    change = f"{label} · " if label else ""
    row = (
        f"| {run_no} | {change}`{model}`, {stamp.replace('_', ' ')} | **{passed}/{n}** | "
        f"{summary['runs_with_errors']} → {summary['recovered_and_correct']} | "
        f"{summary['self_corrections']} | {summary['median_seconds']:.0f}s | [run {run_no}]({link}) |"
    )
    last = max(i for i, ln in enumerate(lines) if ln.startswith("|"))
    lines.insert(last + 1, row)
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

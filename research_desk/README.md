# Research Desk

A deep research agent for producing LinkedIn content every day or week. Ask a question and you get:

- **an analyst report** in which every claim cites a quote that was checked word for word against the source page
- **LinkedIn briefs** for AI builders (primary audience) and PMs (secondary): angles, hooks, verified stat cards, myths vs facts, and POV prompts
- **a research library** that remembers everything, so later work builds on it instead of starting over

Every model call can run on Claude or on a local Ollama model. Search can run on Gemini, Ollama web search, or DuckDuckGo (no key needed).

See [PLAN.md](PLAN.md) for the roadmap. This is Phase 1.

## How it works

```
question ─▶ plan (you review/edit) ─▶ ┌ search ─▶ read pages ─▶ extract quotes ─▶ coverage check ┐ × rounds
                                      └──────── gap queries for thin / missing sub-questions ◀───┘
          ─▶ synthesize report ─▶ verify every cited claim ─▶ LinkedIn briefs ─▶ library
```

| Step | What decides | Guard |
|---|---|---|
| Plan | main model | You can edit, add or delete sub-questions before anything is spent |
| Search | search provider | Failures are reported; the run stops only if every search fails |
| Read | code (httpx + trafilatura; pypdf for PDFs, first 40 pages) | Banned watchlist domains, low-quality sites and scanned (image-only) PDFs are skipped |
| Extract quotes | worker model | **Code checks that every quote is really on the page**; invented quotes are rejected and counted |
| Coverage | main model + code | "Covered" needs ≥2 independent domains, whatever the model says |
| Stop | code | Coverage met, round limit, or budget (research may use 60% of the budget; the rest is kept for writing) |
| Synthesize | main model | Writes only from evidence, with `[E#]` tags on each sentence |
| Verify | main model + code | Each cited claim is checked against its quotes: supported claims are kept, partial ones rewritten, unsupported ones removed |
| Briefs | main model + code | A stat card is kept only if its number appears in its quote |

Source quality uses a simple heuristic: primary sources (docs, papers, official blogs) rank above community sites, which rank above general sites. Stale pages lose points on time-sensitive topics, and **high-priority watchlist entries** rank above everything else.

## Setup

```bash
cd research_desk
uv venv -p 3.13 .venv && uv pip install -p .venv/bin/python -r requirements.txt
cp .env.example .env   # then fill in keys for the providers you use
```

### Providers

| Role | Default | Local alternative |
|---|---|---|
| main (plan, coverage, write, verify, briefs) | `claude-opus-5-5` | `MAIN_PROVIDER=ollama` (`gpt-oss:20b`) |
| worker (quote extraction) | `claude-haiku-5-5` | `WORKER_PROVIDER=ollama` |
| search | Gemini grounded search | `SEARCH_PROVIDER=duckduckgo` (no key) or `ollama` (ollama.com web search) |

For a fully local setup with no API keys, set `MAIN_PROVIDER=ollama`, `WORKER_PROVIDER=ollama` and `SEARCH_PROVIDER=duckduckgo`. Local models are slower and weaker at synthesis, but the code-level checks (quotes, coverage, stat cards) hold the same standard whichever model runs.

## Use

**Dashboard:**
```bash
.venv/bin/streamlit run app.py
```
There are three pages:
- **Research:** question → editable plan → live progress → briefs, report, coverage, evidence, sources, claim checks
- **Library:** every past run, with search
- **Watchlist:** add sources and creators. `high` boosts a source, `banned` excludes it.

**CLI:**
```bash
.venv/bin/python -m desk research "When does a multi-agent system beat one agent with tools?"
.venv/bin/python -m desk research "..." --preset deep --audience builder --yes
.venv/bin/python -m desk runs
.venv/bin/python -m desk show <run_id> --brief builder
.venv/bin/python -m desk watchlist add https://simonwillison.net --priority high --audience builder
```

**From Claude Code (MCP):**
```bash
claude mcp add research-desk -- "$PWD/.venv/bin/python" -m desk.mcp_server
```
The MCP tools are `research`, `list_research`, `find_related_research`, `get_report`, `get_brief` and `search_evidence`.

### Presets

| Preset | Rounds | Queries / sub-question | Pages / query | Budget cap |
|---|---|---|---|---|
| quick | 1 | 1 | 3 | $0.40 |
| standard | 2 | 2 | 4 | $1.00 |
| deep | 3 | 3 | 5 | $3.00 |

The cap stops *new research* at 60% of the budget so the report always gets written. Briefs are added on top (two briefs cost roughly $0.05–0.15 on Claude). Gemini prices are estimates; set them in `.env`.

## Output

Each run is saved to `data/runs/<run_id>/`:
- `report.md`
- `brief_builder.md`
- `brief_pm.md`
- `run.json`, which holds the full evidence and checks

Every run is also indexed in `data/library.db`, which uses SQLite full-text search for "related research".

## Tests and evals

```bash
.venv/bin/python -m pytest              # offline, free: scripted models, search and pages
.venv/bin/python -m evals.run_evals --limit 3 --preset quick   # real calls; asks before spending
```

The evals compare the desk with a **single-pass baseline** (one search, top pages, one cited answer) on 15 AI-engineering questions with known facts. They report:
- fact recall
- cost and time
- invented quotes caught
- claims corrected by the verifier

## Layout

```
desk/
  config.py      settings, presets, provider selection
  llm.py         Claude + Ollama behind one structured-output interface
  search.py      Gemini / Ollama web search / DuckDuckGo
  fetch.py       page + PDF fetching and text extraction
  quality.py     source scoring
  grounding.py   quote / number / citation checks (pure code)
  engine.py      the research loop
  lenses.py      LinkedIn briefs (audiences live here)
  render.py      markdown output
  library.py     SQLite + files
  watchlist.py   your sources and creators
  desk.py        wires it all together (used by CLI, dashboard, MCP)
  cli.py, mcp_server.py
app.py           Streamlit dashboard
evals/           eval questions + runner
tests/           offline test suite
```

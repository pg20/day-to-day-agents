# Day 1 · CSV Analyst Agent

Upload any CSV, ask a question in plain English. The agent picks its own tools,
computes exact answers with pandas, draws charts, and **fixes its own errors**,
which you can watch happen live in the UI.

Built with the Anthropic Python SDK and a hand-written tool-use loop (no agent framework).

**What makes it more than a demo:**

- **Runs 100% locally** on an open-weight model (`gpt-oss:20b` via Ollama): $0 per question, and the CSV never leaves your machine.
- **Guardrails in code, not in the prompt:** the executor blocks unsafe code and rejects answers that are obviously wrong (empty, all-NaN, split categories), so the agent has to fix them.
- **Evals with exact ground truth:** `python evals.py` scores the agent against answers computed directly with pandas. See [evals/HISTORY.md](evals/HISTORY.md) for every run.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull gpt-oss:20b                       # local open-source model, 13 GB
ollama create gpt-oss-csv -f Modelfile        # same weights, 16K context window
streamlit run app.py
```

Why the Modelfile: Ollama loads models with a 4,096-token context by default,
which the system prompt, tool schemas and data previews can fill, and it then
silently drops earlier turns. `gpt-oss-csv` is `gpt-oss:20b` with `num_ctx 16384`.
No extra download or disk space.

Tested on an M3 MacBook (24 GB): "total revenue by region" took 56 s, 4 tool calls,
and matched pandas ground truth exactly. `qwen3.8:27b` (18 GB) did **not** fit:
macOS gives the GPU ~17 GB of a 24 GB Mac, so it ran out of GPU memory.

By default the agent runs a **local open-source model through Ollama** (no API key, no cost).
Ollama serves a Claude-compatible `/v1/messages` endpoint, so the same Anthropic
SDK and the same loop drive both backends.

| Env var | Default | Notes |
|---|---|---|
| `AGENT_PROVIDER` | `ollama` | `ollama` or `anthropic` |
| `AGENT_MODEL` | `gpt-oss-csv` / `claude-sonnet-5-5` | Any tool-capable Ollama model works, e.g. `qwen3.5:9b` |
| `OLLAMA_HOST` | `http://localhost:11434` | |
| `ANTHROPIC_API_KEY` | — | Only for `AGENT_PROVIDER=anthropic`. Never hardcode it. |
| `AGENT_EFFORT` | `medium` | Claude only |

Small local models are weaker at tool calling than Claude. If the agent answers
without calling tools, or writes the tool call as plain text, try a bigger or newer model.

Tests (no API key needed, the client is mocked):

```bash
pytest
```

## How it works

```
question ─► Claude ──tool_use──► ToolExecutor ──result / error+hint──► Claude ─► … ─► answer
```

| File | What it does |
|---|---|
| `agent.py` | `DataAgent(df, client=None)`. `run(question, on_event=None)` drives the loop and returns an `AgentResult` (answer, charts, events, tool-call and self-correction counts, token usage). History is kept, so follow-up questions work. |
| `tools.py` | Three tools: `get_schema`, `run_pandas`, `create_chart`, plus the executor that runs them. |
| `app.py` | Streamlit UI with a live step-by-step trace. |
| `make_sample_data.py` | Builds `sample_data/sales.csv`, which is messy on purpose. |
| `evals.py` | 7 questions with pandas-computed ground truth. Passes only if the answer has the exact figures. `--runs N` repeats each question. |

### The self-correction

Errors are never hidden from the model. When code fails, the executor returns an
`is_error` tool result with the exception **plus a targeted hint**:

- Wrong column → `Column 'Revenue' does not exist. Did you mean 'Revenue ($)'?`
- Maths on text → which columns are text, and the exact `pd.to_numeric(...)` cleanup
- `.dt` on a string → convert with `pd.to_datetime` first

It also catches answers that *ran* but are clearly wrong, and returns them as
errors so the agent retries instead of reporting nonsense:

- **Duplicate categories:** a grouped result (or chart) with keys like
  `'North'`, `' north'` and `'NORTH '` means the totals are split. The agent is told to
  normalise with `.str.strip().str.title()` and regroup. On the sample data this
  is the most common self-correction. Code that's deliberately inspecting raw
  values (`.unique()`, `.value_counts()`) isn't flagged.
- **Partial filters:** `df[df['Region'] == 'South']` when the column also holds
  `' south'` and `'SOUTH '`. This one never errors, it just returns a number that's
  too small (94 instead of 110 on the sample data), so it's checked before the code
  runs. Code that already normalises (`.str.strip()`, `.str.lower()`, `case=False`...)
  is left alone.
- **Empty results** (a filter matched nothing) and **all-NaN results** (maths on text).
- **Number grounding** ([grounding.py](grounding.py)): every figure in the final
  answer must match a number a tool actually returned (allowing for rounding,
  `$237.1K`-style display and percentages). Mental maths or an invented figure
  sends the draft back with the offending numbers listed. After 2 retries the answer is
  shown with a ⚠️ listing what couldn't be verified, rather than hidden.
  Small integers (≤10) and years are ignored, so "top 3" and "2025" don't trip it.

Harmless imports (`pandas`, `numpy`, `math`, `matplotlib.pyplot`) are allowed
so local models that always write `import pandas as pd` don't waste an attempt.

The agent tracks failures per tool. When a later call succeeds, it emits a
`self_correction` event. The UI shows the failed attempt in red, the retry with
an orange **RETRY** badge, and a green **Self-corrected** card, plus a counter.

### Demo tips

The sample data has revenue stored as `"$1,234.50"`, dates as strings, and
regions like `" north"` and `"NORTH "`. These questions tend to trip a first attempt:

- "What was total revenue by region? Which region is top?"
- "Plot monthly revenue for 2025 and tell me which month peaked."

The model doesn't fail on every run; it often cleans the data correctly the
first time. Run a question a few times for the take you want in the video.

## Notes

- **Safety:** model-written code runs in-process. AST checks block imports,
  dunder access, file I/O and `eval`/`exec`, and each call gets a fresh copy
  of `df`. That's fine for a local demo, but it is not a sandbox. Don't host
  this publicly without isolating execution.
- **Refusals:** on models that support it, requests use the server-side
  refusal fallback (`fallbacks="default"`). A declined request is retried on a
  fallback model, and a final refusal is shown as an error.
- Loop limits: 12 model turns per question; the prompt asks the model to stop after 3 failed attempts at one step.

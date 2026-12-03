# Day-to-day agents

One AI agent a day for 30 days. Each agent lives in its own folder with its own
README, tests and evals.

| Day | Agent | What it shows |
|---|---|---|
| 1 | [CSV Analyst](day01_csv_analyst/) | Ask questions about any CSV in plain English. Runs locally on an open-weight model via Ollama, fixes its own errors, and is scored by an eval with exact ground truth. |

## Projects

| Project | What it is |
|---|---|
| [Research Desk](research_desk/) | Deep research agent for daily/weekly LinkedIn content: verified quotes, coverage loop, claim checks, briefs per audience, research library. Claude or local Ollama. |

## Running an agent

Each folder is self-contained:

```bash
cd day01_csv_analyst
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Then follow that folder's README.

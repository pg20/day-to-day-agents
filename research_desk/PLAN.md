# Research Desk — Plan

A personal deep research agent for producing LinkedIn content every day or week.
It started from the AI Engineer workshop
[designing-real-world-ai-agents-workshop](https://github.com/iusztinpaul/designing-real-world-ai-agents-workshop)
and fixes that agent's weak spots: it concatenates results instead of
synthesising them, never verifies citations, never checks coverage, has no
research evals, and has no memory between runs.

## Decisions

| Topic | Decision |
|---|---|
| Primary audience | AI engineers / builders (~70% of posts) |
| Secondary audience | AI for product managers (~30%), plus "bridge" topics that work for both |
| Scheduling | Weekly Topic Radar runs locally on the Mac (launchd); if the Mac is asleep, it runs on wake |
| Delivery | Streamlit dashboard as the inbox; no notifications for now |
| Search | Gemini with Google Search grounding (as in the workshop) |
| Reasoning | Claude for planning, synthesis and verification; a cheaper model for extraction |
| Local option | Every model role can run on Ollama; search can run on DuckDuckGo (no key) |
| Storage | SQLite (library + evidence) + markdown files per run |
| Interfaces | Streamlit UI, CLI, MCP server (usable from Claude Code) |

## How it's used

**Weekly (Monday, automatic):** the Radar scans the niche and produces 8–10 ranked
ideas. Each idea is tagged with an audience (🛠 Builder / 📦 PM / 🔀 Both), freshness,
evidence strength, LinkedIn saturation, and "already covered" if a past run touched it.
You pick 2–3 and research runs on each.

**Daily (on demand):** research a topic and get a brief; draft a post from a
brief; fact-check a draft; get a short "what's new" digest.

## Architecture

```
                    ┌──────────────── Research Engine ─────────────────┐
question/idea  ───▶ │ plan (you approve) → search → read pages          │
                    │ → coverage loop (gap queries) → evidence store    │
                    │ → synthesize → verify claims                       │
                    └───────────┬──────────────────────────────────────┘
                                ▼
          Lenses:  LinkedIn Brief (Builder / PM)  ·  Analyst Report  ·  later: more
                                ▼
          Library (SQLite + md): reports, claims, sources, topics covered, costs
                                ▲
          Topic Radar (weekly) ─┘   Writer (your voice)   Fact-checker   Evals
```

### Engine steps
1. **plan_research**: breaks the question into 3–6 sub-questions, each with a success criterion. You can edit the plan in the UI before anything is spent.
2. **search**: runs Gemini grounded search per sub-question.
3. **read_source**: fetches each page, extracts the main text, and pulls exact quotes with URL, date and domain into the evidence store.
4. **check_coverage**: marks each sub-question covered, thin or missing (by its criterion, with ≥2 independent domains), then runs gap queries for the thin and missing ones. It stops when coverage is met or the budget is spent, and records why.
5. **source quality**: scores sources (primary > aggregator > SEO), penalises stale ones for time-sensitive topics, and caps citations per domain.
6. **synthesize**: writes a TL;DR, a section per sub-question with [n] citations, "Where sources disagree", and "Gaps & open questions".
7. **verify_claims**: checks every claim against its quote (supported / partial / unsupported). Unsupported claims are rewritten or removed.
8. **budget**: enforces a per-run call cap and a $ cap, presets (Quick / Standard / Deep), and logs cost.

### LinkedIn Brief lens
- 5 angles, ranked by novelty × evidence strength
- 3 hooks per angle
- Stat cards: number, context, source, date, ✅ verified (ready for carousels)
- Myth vs fact
- White-space: what's already been posted on LinkedIn about this, so open vs saturated angles
- POV prompts: questions only you can answer from your own experience
- A Builder version and a PM version from the same research run

## Watchlist: your sources and creators

You choose specific sources and creators, and the agent collects their content regularly.

**Input:** paste any URL or handle in the dashboard's Watchlist page (it detects the type),
or edit `watchlist.yaml`. Each entry has: name, type, audience tag (Builder / PM / Both),
priority (high / normal), and how often to check.

| Type | Examples | How it's collected | Cost |
|---|---|---|---|
| Blogs / newsletters / Substack | eng blogs, AI newsletters | RSS / sitemap | free |
| YouTube channels | conference talks, creators | channel RSS for new videos; Gemini transcript + summary only when needed | low |
| GitHub repos / orgs | frameworks you follow | releases + README changes | free |
| arXiv authors / keywords | researchers you trust | arXiv API | free |
| Podcasts | AI podcasts | RSS (show notes; transcript if available) | free |
| LinkedIn creators | people in your niche | Apify creator-posts scraper (shares the ~$1/run budget) | paid, small |
| X / Twitter accounts | — | not in v1: no reliable cheap access; revisit later | — |

**What the agent does with it:**
- **Collects** new items on a schedule, deduplicates them, summarises each, tags topics, and stores them in the library.
- **Radar:** ideas backed by your watchlist rank higher ("3 of your creators posted about this this week").
- **Research:** checks the watchlist library first and boosts those sources in search. High-priority sources count as trusted for coverage.
- **Briefs:** a "What your watchlist says" section, with credit and links, and people you could mention or tag.
- **Attribution:** content is summarised and cited, never copied into posts.

## Roadmap

### Phase 1: engine + LinkedIn Brief (useful on its own)
- [x] Project skeleton, config, cost tracking
- [x] Engine steps 1–8
- [x] Watchlist v0: `watchlist.yaml` + dashboard page; boosts watchlist domains during research
- [x] Library (SQLite): runs, sources, claims, topics
- [x] Lenses: LinkedIn Brief (Builder + PM) and Analyst Report
- [x] Streamlit: ask → edit plan → live progress → brief/report → export
- [x] CLI + MCP server
- [x] Evals: 15 questions with known facts. Scores fact recall, invented quotes caught, claims corrected, cost/time. Compared against a single-pass baseline (one search + one cited answer). Brief-quality scoring moves to Phase 3.

### Phase 2: weekly habit
- [ ] Niche profile (topics, audiences, trusted/banned sources, your opinions)
- [ ] Watchlist collectors: RSS/blogs, YouTube, GitHub, arXiv, podcasts, LinkedIn creators (Apify)
- [ ] Topic Radar: news, arXiv, GitHub trending, HN, LinkedIn top posts (small Apify budget, ~$1/run max)
- [ ] White-space check and "already covered" check against the library
- [ ] launchd job every Monday; ideas land in the dashboard inbox

### Phase 3: writing
- [ ] Writer in your voice (learned from past posts) with review → edit loops
- [ ] Fact-check my draft
- [ ] Push picked posts to the content calendar

### Phase 4: learning and reuse
- [ ] Performance loop: log post results; Radar learns which topics and angles work
- [ ] More lenses (competitor scan, market map, decision memo)

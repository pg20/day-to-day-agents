"""Research Desk dashboard.

Run:  .venv/bin/streamlit run app.py
"""

from __future__ import annotations

import queue
import threading

import pandas as pd
import streamlit as st

from desk.config import PRESETS, ConfigError
from desk.desk import Desk, Outcome
from desk.engine import Event
from desk.grounding import strip_evidence_mentions
from desk.lenses import AUDIENCES, Brief
from desk.render import STATUS_ICON, brief_markdown, report_markdown
from desk.schemas import ResearchPlan, RunResult, SubQuestion

st.set_page_config(page_title="Research Desk", page_icon="🔎", layout="wide")


@st.cache_resource
def get_desk() -> Desk:
    return Desk()


try:
    desk = get_desk()
except ConfigError as exc:
    st.error(f"Configuration problem: {exc}. Check your .env file (see .env.example).")
    st.stop()

PRESET_HELP = {
    "quick": "1 round · ~3 sources per query · up to $0.40",
    "standard": "2 rounds · ~4 sources per query · up to $1.00",
    "deep": "3 rounds · ~5 sources per query · up to $3.00",
}

# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.title("🔎 Research Desk")
    page = st.radio("Page", ["Research", "Library", "Watchlist"], label_visibility="collapsed")
    st.divider()
    st.caption("Models")
    for role, value in desk.settings.describe().items():
        st.caption(f"**{role}**: `{value}`")
    st.caption("Change these in `.env` (Claude, Gemini or local Ollama).")


# ---------------------------------------------------------- shared views


def plan_to_frame(plan: ResearchPlan) -> pd.DataFrame:
    return pd.DataFrame(
        [{"question": sq.question, "success criterion": sq.success_criterion, "search queries": " | ".join(sq.search_queries)} for sq in plan.sub_questions]
    )


def frame_to_plan(df: pd.DataFrame, original: ResearchPlan) -> ResearchPlan:
    sub_questions = []
    for _, row in df.iterrows():
        question = str(row.get("question") or "").strip()
        if not question:
            continue
        queries = [q.strip() for q in str(row.get("search queries") or "").split("|") if q.strip()]
        sub_questions.append(
            SubQuestion(
                id=f"Q{len(sub_questions) + 1}",
                question=question,
                success_criterion=str(row.get("success criterion") or "Clear answer from 2 independent sources"),
                search_queries=queries or [question],
            )
        )
    return original.model_copy(update={"sub_questions": sub_questions})


def show_run(result: RunResult, briefs: dict[str, Brief]) -> None:
    s = result.stats
    cited_checks = [c for c in result.checks if not c.claim_id.startswith("U")]
    verified = sum(c.verdict == "supported" for c in cited_checks)
    row1, row2 = st.columns(3), st.columns(3)
    row1[0].metric("Sources", len(result.sources))
    row1[1].metric("Quotes kept", s.quotes_kept, help="Quotes found word-for-word on the page")
    row1[2].metric("Quotes rejected", s.quotes_rejected, help="Quotes the model produced that were not on the page")
    row2[0].metric("Claims supported", f"{verified}/{len(cited_checks)}", help="Cited claims the verifier kept as written")
    row2[1].metric("Cost", f"${s.cost_usd:.2f}")
    row2[2].metric("Time", f"{s.seconds:.0f}s")
    st.caption(f"Stopped because: **{s.stop_reason}** · {s.rounds} round(s) · {s.queries} searches · run `{result.run_id}`")

    tab_names = [f"Brief: {AUDIENCES[k].name.split(' (')[0]}" for k in briefs] + ["Report", "Coverage", "Evidence", "Sources", "Claim checks"]
    tabs = st.tabs(tab_names)
    for tab, (key, brief) in zip(tabs, briefs.items()):
        with tab:
            md = brief_markdown(brief, result)
            st.download_button("Download brief (.md)", md, file_name=f"{result.run_id}-brief-{key}.md", key=f"dl-{result.run_id}-{key}")
            st.markdown(md)
    offset = len(briefs)
    with tabs[offset]:
        md = report_markdown(result)
        st.download_button("Download report (.md)", md, file_name=f"{result.run_id}-report.md", key=f"dl-{result.run_id}-report")
        st.markdown(md)
    with tabs[offset + 1]:
        questions = {sq.id: sq.question for sq in result.plan.sub_questions}
        for item in result.coverage:
            st.markdown(f"{STATUS_ICON[item.status]} **{item.sub_question_id}. {questions.get(item.sub_question_id, '')}** — {item.status}, {item.domains} source(s)")
            st.caption(strip_evidence_mentions(item.reason))
    with tabs[offset + 2]:
        st.dataframe(pd.DataFrame([e.model_dump() for e in result.evidence]), width="stretch", hide_index=True)
    with tabs[offset + 3]:
        st.dataframe(
            pd.DataFrame([s.model_dump() for s in result.sources]).sort_values("quality", ascending=False),
            width="stretch",
            hide_index=True,
            column_config={"url": st.column_config.LinkColumn()},
        )
    with tabs[offset + 4]:
        changed = [c for c in result.checks if c.verdict != "supported"]
        st.write(f"{len(result.checks)} claims checked, {len(changed)} corrected or removed.")
        for c in changed:
            st.markdown(f"**{c.verdict}** · ~~{c.original}~~")
            st.markdown(f"→ {c.final or '*(removed)*'}")


def run_with_progress(plan: ResearchPlan, preset: str, audiences: tuple[str, ...]) -> Outcome | None:
    """Run in a worker thread; stream its events into a status box from the script thread."""
    events: queue.Queue[Event] = queue.Queue()
    box: dict = {}

    def work() -> None:
        try:
            box["outcome"] = desk.run(plan, preset=preset, audiences=audiences, on_event=events.put)
        except Exception as exc:  # shown to the user below; the thread must not die silently
            box["error"] = exc

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    with st.status("Researching…", expanded=True) as status:
        while thread.is_alive() or not events.empty():
            try:
                event = events.get(timeout=0.3)
            except queue.Empty:
                continue
            if event.kind == "warn":
                st.warning(event.message)
            elif event.kind in ("round", "coverage", "synthesize", "verify", "brief", "done"):
                st.markdown(f"**{event.kind}** · {event.message}")
            else:
                st.caption(event.message)
        if "error" in box:
            status.update(label="Research failed", state="error")
            st.error(str(box["error"]))
            return None
        status.update(label="Research complete", state="complete", expanded=False)
    return box["outcome"]


# ------------------------------------------------------------------ pages

if page == "Research":
    st.header("Research a topic")
    question = st.text_area("What do you want to research?", placeholder="e.g. When does a multi-agent system beat a single agent with tools?", height=80)
    c1, c2 = st.columns(2)
    preset = c1.selectbox("Depth", list(PRESETS), index=1, format_func=lambda p: f"{p} — {PRESET_HELP[p]}")
    audiences = c2.multiselect("Briefs for", list(AUDIENCES), default=["builder", "pm"], format_func=lambda k: AUDIENCES[k].name)

    if st.button("1 · Make a research plan", type="primary", disabled=not question.strip()):
        related = desk.related(question)
        if related:
            st.info("You researched related topics before:\n\n" + "\n".join(f"- {r.created_at[:10]} — {r.question}" for r in related[:3]))
        with st.spinner("Planning…"):
            try:
                st.session_state.plan = desk.plan(question.strip())
                st.session_state.pop("outcome", None)
            except Exception as exc:
                st.error(str(exc))

    plan: ResearchPlan | None = st.session_state.get("plan")
    if plan:
        st.subheader("2 · Review the plan")
        st.caption("Edit, add or delete rows before anything is spent. Separate search queries with |")
        edited = st.data_editor(plan_to_frame(plan), num_rows="dynamic", width="stretch", key=f"plan-{plan.question}")
        if st.button("3 · Run research", type="primary"):
            final_plan = frame_to_plan(edited, plan)
            if not final_plan.sub_questions:
                st.error("The plan has no sub-questions.")
            else:
                outcome = run_with_progress(final_plan, preset, tuple(audiences))
                if outcome:
                    st.session_state.outcome = outcome

    outcome: Outcome | None = st.session_state.get("outcome")
    if outcome:
        st.divider()
        show_run(outcome.result, outcome.briefs)

elif page == "Library":
    st.header("Library")
    runs = desk.library.list_runs(200)
    if not runs:
        st.info("No research yet. Start on the Research page.")
    else:
        query = st.text_input("Search past research")
        if query:
            runs = desk.library.find_related(query, limit=50)
        labels = {r.run_id: f"{r.created_at[:10]} — {r.question}  (${r.cost_usd or 0:.2f})" for r in runs}
        chosen = st.selectbox("Run", list(labels), format_func=labels.get)
        if chosen:
            result = desk.library.load_run(chosen)
            briefs = {k: b for k in AUDIENCES if (b := desk.library.load_brief(chosen, k))}
            missing = [k for k in AUDIENCES if k not in briefs]
            if missing and st.button(f"Write missing brief(s): {', '.join(AUDIENCES[k].name.split(' (')[0] for k in missing)}"):
                with st.spinner("Writing briefs from the saved research…"):
                    try:
                        briefs.update(desk.write_briefs(chosen, audiences=tuple(missing)).briefs)
                    except Exception as exc:
                        st.error(str(exc))
            show_run(result, briefs)

else:
    st.header("Watchlist")
    st.caption(
        "Sources and creators you trust. **High** priority websites are boosted in research; **banned** ones are never used. "
        "Automatic collection of new posts from each entry arrives in Phase 2."
    )
    wl = desk.watchlist
    with st.form("add", clear_on_submit=True):
        c1, c2, c3, c4 = st.columns([3, 2, 1, 1])
        url = c1.text_input("URL or handle", placeholder="https://simonwillison.net or a YouTube channel / GitHub repo / LinkedIn profile")
        name = c2.text_input("Name (optional)")
        priority = c3.selectbox("Priority", ["high", "normal", "banned"])
        audience = c4.selectbox("Audience", ["both", "builder", "pm"])
        if st.form_submit_button("Add") and url.strip():
            try:
                entry = wl.add(url, name=name, audience=audience, priority=priority)
                wl.save()
                st.success(f"Added {entry.name} as {entry.type}")
                wl = desk.watchlist
            except ValueError as exc:
                st.warning(str(exc))
    if not wl.entries:
        st.info("Nothing on the watchlist yet.")
    for entry in wl.entries:
        c1, c2, c3 = st.columns([6, 2, 1])
        c1.markdown(f"**{entry.name}** · [{entry.url}]({entry.url})")
        c2.caption(f"{entry.type} · {entry.priority} · {entry.audience}")
        if c3.button("Remove", key=f"rm-{entry.url}"):
            wl.remove(entry.url)
            wl.save()
            st.rerun()

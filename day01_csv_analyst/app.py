"""Streamlit UI for the CSV Analyst Agent.  Run:  streamlit run app.py"""

from __future__ import annotations

import hashlib
import io
import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from agent import DEFAULT_MODELS, DEFAULT_PROVIDER, AgentEvent, DataAgent

SAMPLE_CSV = Path(__file__).parent / "sample_data" / "sales.csv"
EXAMPLES = [
    "What was total revenue by region? Which region is top?",
    "Plot monthly revenue for 2025 and tell me which month peaked.",
    "Which product has the highest average revenue per unit in the Online channel?",
]

st.set_page_config(page_title="CSV Analyst Agent", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
    .fix-card {border-left: 4px solid #16a34a; background: rgba(22,163,74,.08);
               padding: .6rem .9rem; border-radius: 6px; margin: .4rem 0;}
    .fail-card {border-left: 4px solid #dc2626; background: rgba(220,38,38,.07);
                padding: .6rem .9rem; border-radius: 6px; margin: .4rem 0;}
    .step-head {font-weight: 600; margin-top: .6rem;}
    .retry-badge {background:#f59e0b; color:#111; border-radius:4px; padding:0 .4rem;
                  font-size:.75rem; font-weight:700; margin-left:.4rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #


def load_csv(raw: bytes) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode this file as CSV.")


with st.sidebar:
    st.header("📊 CSV Analyst Agent")
    st.caption("Day 1 · 30 Agents in 30 Days")
    uploaded = st.file_uploader("Upload a CSV", type=["csv"])
    use_sample = st.toggle("Use messy sample sales data", value=uploaded is None)
    st.divider()
    provider = os.environ.get("AGENT_PROVIDER", DEFAULT_PROVIDER).lower()
    model = os.environ.get("AGENT_MODEL") or DEFAULT_MODELS.get(provider, "?")
    where = "local · Ollama" if provider == "ollama" else "Claude API"
    st.caption(f"Model: `{model}` ({where})")
    if provider == "ollama":
        st.success("🔒 100% local · $0 per question · your data never leaves this machine")
    if provider == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
        st.warning("ANTHROPIC_API_KEY is not set. Export it before asking questions.")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.pop("agent", None)
        st.session_state.pop("chat", None)
        st.rerun()

if uploaded is not None and not use_sample:
    raw, name = uploaded.getvalue(), uploaded.name
elif use_sample and SAMPLE_CSV.exists():
    raw, name = SAMPLE_CSV.read_bytes(), SAMPLE_CSV.name
else:
    st.title("CSV Analyst Agent")
    st.info("Upload a CSV in the sidebar, or turn on the sample data, to start.")
    st.stop()

try:
    df = load_csv(raw)
except Exception as e:  # noqa: BLE001
    st.error(f"Couldn't read {name}: {e}")
    st.stop()

# New file -> new agent + empty chat.
file_key = hashlib.sha1(raw).hexdigest()
if st.session_state.get("file_key") != file_key:
    st.session_state.file_key = file_key
    st.session_state.pop("agent", None)
    st.session_state.chat = []
if "agent" not in st.session_state:
    st.session_state.agent = DataAgent(df)
st.session_state.setdefault("chat", [])

st.title("CSV Analyst Agent")
st.caption(f"**{name}** · {df.shape[0]:,} rows × {df.shape[1]} columns")
with st.expander("Preview data"):
    st.dataframe(df.head(50), use_container_width=True)


# --------------------------------------------------------------------------- #
# Trace rendering
# --------------------------------------------------------------------------- #

TOOL_LABEL = {"get_schema": "🔎 Inspect schema", "run_pandas": "🧮 Run pandas", "create_chart": "📈 Draw chart"}


def render_event(ev: AgentEvent) -> None:
    d = ev.data
    if ev.kind == "tool_call":
        badge = f'<span class="retry-badge">RETRY · attempt {d["attempt"]}</span>' if d.get("is_retry") else ""
        st.markdown(
            f'<div class="step-head">{TOOL_LABEL.get(d["name"], d["name"])}{badge}</div>',
            unsafe_allow_html=True,
        )
        if d.get("reason"):
            st.caption(d["reason"])
        if d.get("code"):
            # wrap_lines: no horizontal scrollbars to trap the trackpad scroll
            st.code(d["code"], language="python", wrap_lines=True)
    elif ev.kind == "tool_error":
        what = "🧾 Answer check failed" if d["name"] == "answer_check" else f'Attempt {d["attempt"]} failed'
        st.markdown(
            f'<div class="fail-card">❌ <b>{what}</b> · <code>{d["error_type"]}</code></div>',
            unsafe_allow_html=True,
        )
        st.code(d["message"], language="text", wrap_lines=True)
    elif ev.kind == "self_correction":
        how = (
            "re-computed the figures, every number now comes from a tool result"
            if d["name"] == "answer_check"
            else f'fixed the code, succeeded on attempt {d["attempts"]}'
        )
        st.markdown(
            f'<div class="fix-card">🔧 <b>Self-corrected</b> · read the <code>{d["fixed_error"]}</code>, {how}</div>',
            unsafe_allow_html=True,
        )
    elif ev.kind == "tool_result":
        if d.get("chart") is not None:
            st.caption(f"✅ Chart drawn: {d['chart'].title}")
        else:
            text = d["content"]
            st.code(text if len(text) < 1500 else text[:1500] + "\n…", language="text", wrap_lines=True)
    elif ev.kind == "error":
        st.error(d["message"])


def render_metrics(m: dict) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tool calls", m["tool_calls"])
    c2.metric("Self-corrections", m["self_corrections"])
    c3.metric("Model turns", m["iterations"])
    c4.metric("Time", f"{m['seconds']:.1f}s")


def render_assistant(entry: dict) -> None:
    with st.expander(
        f"Agent trace · {entry['metrics']['tool_calls']} tool calls · "
        f"{entry['metrics']['self_corrections']} self-corrections",
        expanded=False,
    ):
        for ev in entry["events"]:
            render_event(ev)
    for chart in entry["charts"]:
        st.image(chart.png, caption=chart.title)
    st.markdown(entry["answer"])
    render_metrics(entry["metrics"])


# --------------------------------------------------------------------------- #
# Chat
# --------------------------------------------------------------------------- #

for entry in st.session_state.chat:
    with st.chat_message(entry["role"]):
        if entry["role"] == "user":
            st.markdown(entry["text"])
        else:
            render_assistant(entry)

question = st.chat_input("Ask a question about your data…")
if not st.session_state.chat and not question:
    st.write("Try one:")
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        if col.button(ex, use_container_width=True):
            question = ex

if question:
    st.session_state.chat.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        status = st.status("Thinking…", expanded=True)

        def on_event(ev: AgentEvent) -> None:
            with status:
                render_event(ev)
            if ev.kind == "tool_call":
                status.update(label=f"{TOOL_LABEL.get(ev.data['name'], ev.data['name'])}…")
            elif ev.kind == "tool_error":
                status.update(label=f"Hit a {ev.data['error_type']} - fixing it…")
            elif ev.kind == "self_correction":
                status.update(label="🔧 Self-corrected - continuing…")

        t0 = time.time()
        result = st.session_state.agent.run(question, on_event=on_event)
        seconds = time.time() - t0

        label = "Done"
        if result.self_corrections:
            label += f" · 🔧 fixed {result.self_corrections} error(s) on its own"
        status.update(label=label, state="error" if result.stop_reason in {"api_error", "refusal"} else "complete",
                      expanded=bool(result.self_corrections))

        entry = {
            "role": "assistant",
            "answer": result.answer,
            "events": result.events,
            "charts": result.charts,
            "metrics": {
                "tool_calls": result.tool_calls,
                "self_corrections": result.self_corrections,
                "iterations": result.iterations,
                "seconds": seconds,
            },
        }
        for chart in result.charts:
            st.image(chart.png, caption=chart.title)
        st.markdown(result.answer)
        render_metrics(entry["metrics"])
        st.session_state.chat.append(entry)

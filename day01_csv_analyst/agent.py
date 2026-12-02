"""DataAgent: a CSV analyst built on a hand-written Claude tool-use loop.

Loop: ask Claude -> run the tools it calls -> send results back -> repeat until
it answers. When a tool fails, the error (with a hint) goes back to Claude as an
`is_error` tool_result, Claude fixes its code and retries. Each retry that
succeeds is reported as a "self_correction" event so the UI can show it.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import anthropic
import pandas as pd

from grounding import fmt, numbers_in, ungrounded_numbers
from tools import TOOL_SCHEMAS, Chart, ToolExecutor

# How many times a final answer with unverifiable numbers is sent back before
# it's shown to the user with a warning instead.
MAX_GROUNDING_RETRIES = 2

# Provider: "ollama" (local open-source model, default) or "anthropic" (Claude API).
# Ollama serves an Anthropic-compatible /v1/messages endpoint, so the same SDK
# and the same loop drive both; only the client and a few request fields differ.
DEFAULT_PROVIDER = "ollama"
# gpt-oss-csv = gpt-oss:20b with a 16K context window, built from ./Modelfile.
DEFAULT_MODELS = {"ollama": "gpt-oss-csv", "anthropic": "claude-sonnet-5-5"}
DEFAULT_MODEL = DEFAULT_MODELS[DEFAULT_PROVIDER]
OLLAMA_HOST = "http://localhost:11434"
MAX_TOKENS = 16000

# Models that accept the server-side refusal fallback. On these, a request the
# safety classifier declines is re-run on a fallback model inside the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACK_MODELS = {
    "claude-sonnet-5-5", "claude-opus-5-5", "claude-opus-5", "claude-fable-5-1", "claude-fable-5-2",
}

SYSTEM_PROMPT = """You are a careful data analyst working on a CSV the user uploaded, loaded as a pandas DataFrame `df`.

How to work:
- Call get_schema before writing code, unless you already have it in this conversation.
- Every number in your answer must come from a run_pandas result. Never estimate or do mental math on data.
- Rankings, top/bottom, max/min, differences and percentages must also be computed in code (e.g. .sort_values(ascending=False), .idxmax()), never picked by reading a table. Return grouped results sorted, largest first.
- Real-world CSVs are messy: numbers stored as text with $ or commas, dates as strings, stray spaces, inconsistent capitalisation. Check types and clean in code when needed.
- If a tool returns an error, read the error and the hint, fix the cause, and call the tool again. Do not give up after one failure, and do not repeat the same failing code. After 3 failed attempts at the same step, explain what blocked you.
- Draw a chart with create_chart when the user asks for one, or when a trend or comparison is much clearer as a picture.

Final answer: lead with the direct answer and the exact figures, in a few short sentences or a small markdown table. Format money as $1,234.56 (comma thousands separator). Mention any data cleaning that affected the result (e.g. rows dropped). If you made a chart, refer to it by title."""


@dataclass
class AgentEvent:
    """One step of a run, for the UI. kind is one of:
    tool_call, tool_result, tool_error, self_correction, answer, error."""

    kind: str
    data: dict[str, Any]
    t: float = field(default_factory=time.time)


@dataclass
class AgentResult:
    answer: str
    events: list[AgentEvent]
    charts: list[Chart]
    tool_calls: int
    self_corrections: int
    iterations: int
    stop_reason: str
    usage: dict[str, int]


class DataAgent:
    def __init__(
        self,
        df: pd.DataFrame,
        client: Any = None,
        model: str | None = None,
        max_iterations: int = 12,
        effort: str | None = None,
        provider: str | None = None,
    ):
        self.df = df
        self.provider = (provider or os.environ.get("AGENT_PROVIDER", DEFAULT_PROVIDER)).lower()
        if self.provider not in DEFAULT_MODELS:
            raise ValueError(f"AGENT_PROVIDER must be one of {sorted(DEFAULT_MODELS)}, got {self.provider!r}")
        self.model = model or os.environ.get("AGENT_MODEL") or DEFAULT_MODELS[self.provider]
        self.effort = effort or os.environ.get("AGENT_EFFORT", "medium")
        if client is not None:
            self.client = client
        elif self.provider == "ollama":
            # Ollama ignores the key, but the SDK requires one to be set.
            self.client = anthropic.Anthropic(
                base_url=os.environ.get("OLLAMA_HOST", OLLAMA_HOST), api_key="ollama", timeout=600
            )
        else:
            self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.max_iterations = max_iterations
        self.executor = ToolExecutor(df)
        # Conversation history is kept across run() calls so follow-up questions work.
        self.messages: list[dict[str, Any]] = []
        # Every number a tool has returned (or the user typed): the answer may only use these.
        self._sources: set[float] = set()

    def reset(self) -> None:
        self.messages = []
        self.executor.charts = []
        self._sources = set()

    # ------------------------------------------------------------------ #

    def _call_model(self):
        kwargs = dict(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS,
            messages=self.messages,
        )
        if self.provider == "ollama":
            # Claude-only fields (strict schemas, effort, refusal fallback) are left out.
            kwargs["tools"] = [{k: v for k, v in t.items() if k != "strict"} for t in TOOL_SCHEMAS]
            return self.client.messages.create(**kwargs)
        kwargs["output_config"] = {"effort": self.effort}
        if self.model in FALLBACK_MODELS:
            return self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
        return self.client.messages.create(**kwargs)

    def run(
        self,
        question: str,
        on_event: Callable[[AgentEvent], None] | None = None,
    ) -> AgentResult:
        events: list[AgentEvent] = []
        charts_before = len(self.executor.charts)
        usage = {"input_tokens": 0, "output_tokens": 0}
        tool_calls = 0
        self_corrections = 0
        # Last unresolved error per tool name: a later success on that tool is a self-correction.
        open_errors: dict[str, dict[str, Any]] = {}

        def emit(kind: str, **data: Any) -> None:
            ev = AgentEvent(kind, data)
            events.append(ev)
            if on_event:
                on_event(ev)

        self.messages.append({"role": "user", "content": question})
        self._sources.update(numbers_in(question))
        answer = ""
        stop_reason = "max_iterations"
        iterations = 0
        grounding_retries = 0

        try:
            while iterations < self.max_iterations:
                iterations += 1
                response = self._call_model()
                u = getattr(response, "usage", None)
                if u is not None:
                    usage["input_tokens"] += getattr(u, "input_tokens", 0) or 0
                    usage["output_tokens"] += getattr(u, "output_tokens", 0) or 0

                if response.stop_reason == "refusal":
                    stop_reason = "refusal"
                    answer = "The model declined to answer this request."
                    # Keep history valid for follow-ups: drop this unfinished turn.
                    _rollback_to_valid(self.messages)
                    emit("error", message=answer)
                    break

                # Always append the full content (keeps thinking blocks intact).
                self.messages.append({"role": "assistant", "content": response.content})

                if response.stop_reason == "pause_turn":
                    continue

                tool_uses = [b for b in response.content if b.type == "tool_use"]
                if response.stop_reason == "max_tokens" and not tool_uses:
                    stop_reason = "max_tokens"
                    answer = _text_of(response) + "\n\n_(answer cut off: hit the output token limit)_"
                    emit("answer", text=answer)
                    break
                if not tool_uses:
                    draft = _text_of(response)
                    missing = ungrounded_numbers(draft, self._sources)
                    if missing and grounding_retries < MAX_GROUNDING_RETRIES:
                        # Send the draft back: every figure must come from a tool result.
                        grounding_retries += 1
                        shown = ", ".join(fmt(v) for v in missing[:8])
                        msg = (
                            f"Answer check failed: your answer contains numbers that don't appear in any "
                            f"tool result: {shown}. Every figure must come from a run_pandas result, "
                            "including totals, differences, percentages and rankings. Compute these with "
                            "run_pandas (or remove them), then give the final answer again."
                        )
                        open_errors["answer_check"] = {
                            "attempt": grounding_retries, "error_type": "UngroundedNumbers", "message": msg,
                        }
                        emit("tool_error", id=f"answer-check-{grounding_retries}", name="answer_check",
                             error_type="UngroundedNumbers", message=msg, attempt=grounding_retries)
                        self.messages.append({"role": "user", "content": msg})
                        continue

                    stop_reason = response.stop_reason or "end_turn"
                    answer = draft
                    if missing:  # out of retries: answer, but flag what couldn't be verified
                        answer += (
                            "\n\n⚠️ _Couldn't verify these figures against the computed results: "
                            f"{', '.join(fmt(v) for v in missing[:8])}._"
                        )
                        emit("error", message=f"Unverified numbers in the answer: {', '.join(fmt(v) for v in missing)}")
                    elif "answer_check" in open_errors:
                        prior = open_errors.pop("answer_check")
                        self_corrections += 1
                        emit("self_correction", id="answer-check", name="answer_check",
                             fixed_error=prior["error_type"], fixed_message=prior["message"],
                             attempts=prior["attempt"] + 1)
                    emit("answer", text=answer)
                    break

                results = []
                for block in tool_uses:
                    tool_calls += 1
                    inp = dict(block.input or {})
                    prior_error = open_errors.get(block.name)
                    emit(
                        "tool_call",
                        id=block.id,
                        name=block.name,
                        reason=inp.get("reason", ""),
                        code=inp.get("code"),
                        title=inp.get("title"),
                        is_retry=prior_error is not None,
                        attempt=(prior_error["attempt"] + 1) if prior_error else 1,
                    )
                    out = self.executor.execute(block.name, inp)

                    if out.is_error:
                        attempt = (prior_error["attempt"] + 1) if prior_error else 1
                        open_errors[block.name] = {
                            "attempt": attempt,
                            "error_type": out.error_type,
                            "message": out.content,
                        }
                        emit("tool_error", id=block.id, name=block.name, error_type=out.error_type,
                             message=out.content, attempt=attempt)
                    else:
                        if prior_error is not None:
                            self_corrections += 1
                            emit(
                                "self_correction",
                                id=block.id,
                                name=block.name,
                                fixed_error=prior_error["error_type"],
                                fixed_message=prior_error["message"],
                                attempts=prior_error["attempt"] + 1,
                            )
                            open_errors.pop(block.name, None)
                        emit("tool_result", id=block.id, name=block.name, content=out.content,
                             chart=out.chart)
                        self._sources.update(numbers_in(out.content))

                    results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": out.content,
                            **({"is_error": True} if out.is_error else {}),
                        }
                    )

                # All results for one assistant turn go back in a single user message.
                self.messages.append({"role": "user", "content": results})
            else:
                answer = (
                    f"I stopped after {self.max_iterations} steps without a final answer. "
                    "Try a more specific question."
                )
                emit("error", message=answer)
                # Close the turn so history stays valid for a follow-up question.
                self.messages.append({"role": "assistant", "content": answer})
        except anthropic.APIError as e:
            stop_reason = "api_error"
            answer = f"API error: {e}"
            if self.provider == "ollama" and isinstance(e, anthropic.APIConnectionError):
                answer += " - is Ollama running? Start it with `ollama serve`."
            elif self.provider == "ollama" and isinstance(e, anthropic.NotFoundError):
                fix = (
                    "ollama pull gpt-oss:20b && ollama create gpt-oss-csv -f Modelfile"
                    if self.model == "gpt-oss-csv"
                    else f"ollama pull {self.model}"
                )
                answer += f" - is the model installed? Run `{fix}`."
            emit("error", message=answer)
            _rollback_to_valid(self.messages)

        return AgentResult(
            answer=answer,
            events=events,
            charts=self.executor.charts[charts_before:],
            tool_calls=tool_calls,
            self_corrections=self_corrections,
            iterations=iterations,
            stop_reason=stop_reason,
            usage=usage,
        )


def _text_of(response) -> str:
    return "\n".join(b.text for b in response.content if b.type == "text").strip()


def _rollback_to_valid(messages: list[dict[str, Any]]) -> None:
    """After an API error mid-run, drop trailing turns until history ends on a
    completed assistant answer (or is empty), so the next question starts clean."""
    while messages:
        last = messages[-1]
        if last["role"] == "assistant" and not any(
            getattr(b, "type", None) == "tool_use" for b in (last["content"] if isinstance(last["content"], list) else [])
        ):
            break
        messages.pop()

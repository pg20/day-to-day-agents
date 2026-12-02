"""Agent loop tests with a scripted fake Anthropic client - no network, no API key."""

from types import SimpleNamespace

import pandas as pd
import pytest

import agent as agent_mod
from agent import DataAgent


def text(t):
    return SimpleNamespace(type="text", text=t)


def tool(id_, name, **inp):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input={"reason": "step", **inp})


def resp(*blocks, stop=None):
    if stop is None:
        stop = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
    return SimpleNamespace(
        content=list(blocks), stop_reason=stop, usage=SimpleNamespace(input_tokens=100, output_tokens=20)
    )


class FakeClient:
    """Returns scripted responses in order and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        create = self._create
        self.messages = SimpleNamespace(create=create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))

    def _create(self, **kwargs):
        # Snapshot messages: the agent mutates the list after the call.
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        if not self.responses:
            raise AssertionError("FakeClient ran out of scripted responses")
        return self.responses.pop(0)


@pytest.fixture
def df():
    return pd.DataFrame(
        {"Region": ["North", "South", "North"], "Revenue ($)": ["$100.00", "$50.00", "$25.00"]}
    )


CLEAN = "pd.to_numeric(df['Revenue ($)'].str.replace(r'[$,]', '', regex=True)).groupby(df['Region']).sum()"


def test_simple_tool_then_answer(df):
    client = FakeClient([
        resp(tool("t1", "run_pandas", code=CLEAN)),
        resp(text("North: $125.00, South: $50.00")),
    ])
    a = DataAgent(df, client=client)
    r = a.run("Revenue by region?")

    assert r.answer == "North: $125.00, South: $50.00"
    assert r.tool_calls == 1 and r.self_corrections == 0 and r.iterations == 2
    # The real tool output went back to the model as a tool_result.
    sent = client.calls[1]["messages"][-1]["content"][0]
    assert sent["type"] == "tool_result" and sent["tool_use_id"] == "t1"
    assert "125.0" in sent["content"] and "is_error" not in sent


def test_self_correction_is_detected_and_reported(df):
    client = FakeClient([
        resp(tool("t1", "run_pandas", code="df['Revenue'].sum()")),       # wrong column
        resp(tool("t2", "run_pandas", code="df['Revenue ($)'].astype(float).sum()")),  # still text
        resp(tool("t3", "run_pandas", code=CLEAN)),                        # fixed
        resp(text("North leads with $125.00.")),
    ])
    events = []
    r = DataAgent(df, client=client).run("Top region?", on_event=events.append)

    assert r.self_corrections == 1
    kinds = [e.kind for e in events]
    assert kinds.count("tool_error") == 2
    fix = next(e for e in events if e.kind == "self_correction")
    assert fix.data["attempts"] == 3
    assert fix.data["fixed_error"] == "ValueError"

    # Errors were sent back flagged, with the hint the model needs to fix itself.
    first_err = client.calls[1]["messages"][-1]["content"][0]
    assert first_err["is_error"] is True
    assert "Did you mean 'Revenue ($)'" in first_err["content"]

    # Retries are flagged on the tool_call events for the UI.
    calls = [e for e in events if e.kind == "tool_call"]
    assert [c.data["is_retry"] for c in calls] == [False, True, True]
    assert [c.data["attempt"] for c in calls] == [1, 2, 3]


def test_parallel_tool_calls_return_in_one_message(df):
    client = FakeClient([
        resp(tool("a", "get_schema"), tool("b", "run_pandas", code="len(df)")),
        resp(text("3 rows.")),
    ])
    DataAgent(df, client=client).run("How many rows?")
    results = client.calls[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["a", "b"]


def test_chart_is_returned(df):
    client = FakeClient([
        resp(tool("c1", "create_chart", title="Rev", code=f"({CLEAN}).plot(kind='bar', ax=ax)")),
        resp(text("See chart 'Rev'.")),
    ])
    r = DataAgent(df, client=client).run("Chart it")
    assert len(r.charts) == 1 and r.charts[0].title == "Rev"


def test_max_iterations_stops_the_loop(df):
    client = FakeClient([resp(tool(f"t{i}", "run_pandas", code="len(df)")) for i in range(3)])
    a = DataAgent(df, client=client, max_iterations=3)
    r = a.run("loop forever")
    assert r.stop_reason == "max_iterations" and r.iterations == 3
    assert a.messages[-1]["role"] == "assistant"  # history left valid for a follow-up


def test_refusal_is_handled_and_history_rolled_back(df):
    client = FakeClient([resp(stop="refusal")])
    a = DataAgent(df, client=client)
    r = a.run("something declined")
    assert r.stop_reason == "refusal"
    assert a.messages == []


def test_follow_up_keeps_history(df):
    client = FakeClient([resp(text("First.")), resp(text("Second."))])
    a = DataAgent(df, client=client)
    a.run("q1")
    a.run("q2")
    roles = [m["role"] for m in client.calls[1]["messages"]]
    assert roles == ["user", "assistant", "user"]


def test_request_shape_and_model_from_env(df, monkeypatch):
    monkeypatch.setenv("AGENT_PROVIDER", "anthropic")
    monkeypatch.setenv("AGENT_MODEL", "claude-haiku-5-5")
    client = FakeClient([resp(text("ok"))])
    DataAgent(df, client=client).run("hi")
    call = client.calls[0]
    assert call["model"] == "claude-haiku-5-5"
    assert {t["name"] for t in call["tools"]} == {"get_schema", "run_pandas", "create_chart"}
    assert "fallbacks" not in call  # haiku: plain messages.create, no fallback param
    assert "temperature" not in call


def test_claude_default_model_uses_refusal_fallback(df, monkeypatch):
    monkeypatch.setenv("AGENT_PROVIDER", "anthropic")
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    client = FakeClient([resp(text("ok"))])
    DataAgent(df, client=client).run("hi")
    call = client.calls[0]
    assert call["model"] == "claude-sonnet-5-5"
    assert call["fallbacks"] == "default" and call["betas"] == [agent_mod.FALLBACK_BETA]


def test_ollama_is_default_and_sends_no_claude_only_fields(df, monkeypatch):
    monkeypatch.delenv("AGENT_PROVIDER", raising=False)
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    client = FakeClient([resp(text("ok"))])
    a = DataAgent(df, client=client)
    a.run("hi")
    call = client.calls[0]
    assert a.provider == "ollama" and call["model"] == "gpt-oss-csv"
    assert not {"fallbacks", "betas", "output_config"} & call.keys()
    assert all("strict" not in t for t in call["tools"])


def test_ollama_client_points_at_local_server(df, monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    a = DataAgent(df, provider="ollama")
    assert str(a.client.base_url).startswith("http://localhost:11434")


def test_bad_provider_rejected(df):
    with pytest.raises(ValueError):
        DataAgent(df, client=object(), provider="openai")

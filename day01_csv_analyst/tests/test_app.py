"""Smoke test: the Streamlit app renders with the sample data and a self-correcting run."""

from pathlib import Path
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")


def test_app_renders_sample_data(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("sales.csv" in c.value for c in at.caption)


def test_app_shows_self_correction(monkeypatch):
    import agent

    def tool(id_, code):
        return SimpleNamespace(type="tool_use", id=id_, name="run_pandas", input={"reason": "sum", "code": code})

    scripted = [
        SimpleNamespace(content=[tool("t1", "df['Revenue'].sum()")], stop_reason="tool_use", usage=None),
        SimpleNamespace(content=[tool("t2", "len(df)")], stop_reason="tool_use", usage=None),
        SimpleNamespace(content=[SimpleNamespace(type="text", text="600 rows.")], stop_reason="end_turn", usage=None),
    ]
    create = lambda **kw: scripted.pop(0)  # noqa: E731
    fake = SimpleNamespace(messages=SimpleNamespace(create=create), beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    monkeypatch.setattr(agent.anthropic, "Anthropic", lambda **kw: fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")

    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("How many rows?").run()
    assert not at.exception
    assert any("600 rows." in m.value for m in at.markdown)
    assert any("Self-corrected" in m.value for m in at.markdown)
    assert [m.value for m in at.metric][:2] == ["2", "1"]  # tool calls, self-corrections

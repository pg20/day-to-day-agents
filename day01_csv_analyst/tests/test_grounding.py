from types import SimpleNamespace

import pandas as pd
import pytest

from agent import MAX_GROUNDING_RETRIES, DataAgent
from grounding import numbers_in, ungrounded_numbers

# --------------------------------------------------------------------------- #
# Number matching
# --------------------------------------------------------------------------- #


def test_numbers_in_handles_formats():
    assert numbers_in("North $237,065.25 and 230 303.85") == [237065.25, 230303.85]
    assert numbers_in("about $1.2M or 950k") == [1_200_000, 950_000]
    assert numbers_in("27.5% of ORD-10068") == [27.5]  # IDs glued to letters are skipped


@pytest.mark.parametrize(
    "answer",
    [
        "North: $237,065.25",  # exact
        "North: $237,065",  # rounded to dollars
        "North: $237.1K",  # display rounding
        "Share: 27.66%",  # 0.2766 shown as a percentage
        "Top 3 regions in 2025, Q4",  # trivial numbers are ignored
    ],
)
def test_grounded_variants_pass(answer):
    sources = {237065.25, 0.2766}
    assert ungrounded_numbers(answer, sources) == []


def test_invented_and_mental_maths_numbers_are_flagged():
    sources = {237065.25, 230303.85}
    # the difference was never computed by a tool
    assert ungrounded_numbers("North leads by $6,761.40", sources) == [6761.40]
    assert ungrounded_numbers("North: $240,000", sources) == [240000]


# --------------------------------------------------------------------------- #
# Agent loop
# --------------------------------------------------------------------------- #


def _resp(*blocks, stop=None):
    stop = stop or ("tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn")
    return SimpleNamespace(content=list(blocks), stop_reason=stop, usage=None)


def _text(t):
    return SimpleNamespace(type="text", text=t)


def _tool(code):
    return SimpleNamespace(type="tool_use", id="t1", name="run_pandas", input={"reason": "", "code": code})


class Script:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(list(kw["messages"]))
        return self.responses.pop(0)


@pytest.fixture
def df():
    return pd.DataFrame({"Region": ["North", "South"], "Sales": [125.5, 50.25]})


def test_grounded_answer_passes_first_time(df):
    client = Script([_resp(_tool("df['Sales'].sum()")), _resp(_text("Total sales: 175.75"))])
    r = DataAgent(df, client=client, provider="ollama").run("total?")
    assert r.answer == "Total sales: 175.75" and r.self_corrections == 0
    assert len(client.calls) == 2


def test_made_up_number_is_sent_back_and_fixed(df):
    client = Script([
        _resp(_tool("df['Sales'].sum()")),
        _resp(_text("Total 175.75; North beat South by 75.25.")),  # 75.25 never computed
        _resp(_tool("df['Sales'].max() - df['Sales'].min()")),
        _resp(_text("Total 175.75; North beat South by 75.25.")),
    ])
    events = []
    r = DataAgent(df, client=client, provider="ollama").run("compare", on_event=events.append)

    # the critique went back as a user message naming the number
    critique = client.calls[2][-1]
    assert critique["role"] == "user" and "75.25" in critique["content"]
    err = next(e for e in events if e.kind == "tool_error")
    assert err.data["error_type"] == "UngroundedNumbers" and err.data["name"] == "answer_check"
    fix = next(e for e in events if e.kind == "self_correction")
    assert fix.data["name"] == "answer_check" and r.self_corrections == 1
    assert "⚠️" not in r.answer


def test_after_retries_answer_is_flagged_not_hidden(df):
    bad = _resp(_text("Sales grew 12.5% year on year."))
    client = Script([_resp(_tool("df['Sales'].sum()"))] + [bad] * (MAX_GROUNDING_RETRIES + 1))
    r = DataAgent(df, client=client, provider="ollama").run("growth?")
    assert "12.5" in r.answer and "Couldn't verify" in r.answer
    assert r.self_corrections == 0


def test_numbers_from_the_question_count_as_grounded(df):
    client = Script([_resp(_text("Orders above 100 are rare."))])
    r = DataAgent(df, client=client, provider="ollama").run("Are orders above 100 common?")
    assert "⚠️" not in r.answer and len(client.calls) == 1


def test_sources_carry_over_to_follow_up_questions(df):
    client = Script([
        _resp(_tool("df['Sales'].sum()")), _resp(_text("Total 175.75")),
        _resp(_text("As before, the total is 175.75")),
    ])
    a = DataAgent(df, client=client, provider="ollama")
    a.run("total?")
    r = a.run("remind me?")
    assert "⚠️" not in r.answer

import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import BaseModel

from desk.costs import CostTracker
from desk.llm import ClaudeLLM, LLMError, OllamaLLM


class Answer(BaseModel):
    text: str
    score: int


def ollama_with(responses):
    """OllamaLLM over a mock transport that replays `responses` in order.

    Each response is (status, body): a list of stream chunks (sent as NDJSON) or a dict (plain JSON).
    """
    seen = []
    replies = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        status, body = next(replies)
        if isinstance(body, list):
            return httpx.Response(status, content="".join(json.dumps(c) + "\n" for c in body).encode())
        return httpx.Response(status, json=body)

    costs = CostTracker()
    llm = OllamaLLM("gpt-oss:20b", costs, "http://ollama", 8192, http=httpx.Client(transport=httpx.MockTransport(handler)))
    return llm, seen, costs


def ok(content, **extra):
    """A streamed answer: content split over two chunks, then the final 'done' chunk with token counts."""
    half = len(content) // 2
    return (
        200,
        [
            {"message": {"content": content[:half], "thinking": "hmm"}, "done": False},
            {"message": {"content": content[half:]}, "done": False},
            {"message": {"content": ""}, "done": True, "prompt_eval_count": 100, "eval_count": 20, **extra},
        ],
    )


def test_ollama_streams_and_reassembles_content():
    llm, seen, _ = ollama_with([ok('{"text": "a longer answer", "score": 7}')])
    assert llm.generate(system="s", prompt="p", schema=Answer) == Answer(text="a longer answer", score=7)
    assert seen[0]["stream"] is True


def test_ollama_error_mid_stream_raises():
    llm, _, _ = ollama_with([(200, [{"message": {"content": '{"te'}, "done": False}, {"error": "model runner crashed"}])])
    with pytest.raises(LLMError, match="runner crashed"):
        llm.generate(system="s", prompt="p", schema=Answer)


def test_ollama_stream_ending_early_raises():
    llm, _, _ = ollama_with([(200, [{"message": {"content": '{"text": "h'}, "done": False}])])
    with pytest.raises(LLMError, match="ended before"):
        llm.generate(system="s", prompt="p", schema=Answer)


def test_ollama_returns_validated_model_and_sends_schema():
    llm, seen, costs = ollama_with([ok('{"text": "hi", "score": 3}')])
    out = llm.generate(system="s", prompt="p", schema=Answer)
    assert out == Answer(text="hi", score=3)
    assert seen[0]["format"]["properties"].keys() == {"text", "score"}
    assert seen[0]["options"]["num_ctx"] == 8192
    assert seen[0]["think"] == "medium"  # gpt-oss reasoning level follows our effort
    assert costs.spent == 0 and costs.breakdown()["ollama:gpt-oss:20b"]["input_tokens"] == 100


def test_ollama_low_effort_lowers_gpt_oss_thinking():
    llm, seen, _ = ollama_with([ok('{"text": "hi", "score": 3}')])
    llm.generate(system="s", prompt="p", schema=Answer, effort="low")
    assert seen[0]["think"] == "low"


def test_ollama_retries_once_on_invalid_json():
    llm, seen, _ = ollama_with([ok('{"text": "hi"}'), ok('{"text": "hi", "score": 1}')])
    assert llm.generate(system="s", prompt="p", schema=Answer).score == 1
    assert "invalid" in seen[1]["messages"][-1]["content"]


def test_ollama_missing_model_is_explained():
    llm, _, _ = ollama_with([(404, {"error": "model not found"})])
    with pytest.raises(LLMError, match="ollama pull"):
        llm.generate(system="s", prompt="p", schema=Answer)


def test_ollama_truncation_is_an_error():
    llm, _, _ = ollama_with([ok('{"text": "h', done_reason="length")])
    with pytest.raises(LLMError, match="cut off"):
        llm.generate(system="s", prompt="p", schema=Answer)


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def parse(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def claude_with(response, model="claude-opus-5-5"):
    messages = FakeMessages(response)
    client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    costs = CostTracker()
    return ClaudeLLM(model, costs, client=client), messages, costs


def claude_response(stop_reason="end_turn", parsed=Answer(text="x", score=1)):
    return SimpleNamespace(stop_reason=stop_reason, parsed_output=parsed, usage=SimpleNamespace(input_tokens=1000, output_tokens=500))


def test_claude_parses_tracks_cost_and_enables_fallback():
    llm, messages, costs = claude_with(claude_response())
    assert llm.generate(system="s", prompt="p", schema=Answer, effort="low").text == "x"
    assert messages.kwargs["output_format"] is Answer
    assert messages.kwargs["output_config"] == {"effort": "low"}
    assert messages.kwargs["fallbacks"] == "default"
    assert costs.spent == pytest.approx(1000 * 4 / 1e6 + 500 * 20 / 1e6)


def test_claude_haiku_has_no_fallback():
    llm, messages, _ = claude_with(claude_response(), model="claude-haiku-5-5")
    llm.generate(system="s", prompt="p", schema=Answer)
    assert "fallbacks" not in messages.kwargs


@pytest.mark.parametrize("stop_reason,match", [("refusal", "declined"), ("max_tokens", "cut off")])
def test_claude_bad_stops_raise(stop_reason, match):
    llm, _, _ = claude_with(claude_response(stop_reason=stop_reason))
    with pytest.raises(LLMError, match=match):
        llm.generate(system="s", prompt="p", schema=Answer)

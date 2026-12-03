"""One interface for structured model calls, with Claude and Ollama behind it.

`llm.generate(system=..., prompt=..., schema=SomeModel)` returns a validated
instance of `SomeModel` whichever provider runs it, and records the tokens
on the run's CostTracker.
"""

from __future__ import annotations

import json
import logging
from typing import Protocol, TypeVar

import anthropic
import httpx
from pydantic import BaseModel, ValidationError

from .config import Settings
from .costs import CostTracker

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

Effort = str  # "low" | "medium" | "high"

# Models that accept the server-side refusal fallback ("default" routes by category).
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2"}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    """The model could not produce a valid answer (refusal, truncation, bad JSON)."""


class LLM(Protocol):
    provider: str
    model: str

    def generate(self, *, system: str, prompt: str, schema: type[T], effort: Effort = "medium", max_tokens: int = 16000) -> T: ...


class ClaudeLLM:
    provider = "anthropic"

    def __init__(self, model: str, costs: CostTracker, client: anthropic.Anthropic | None = None):
        self.model = model
        self.costs = costs
        self.client = client or anthropic.Anthropic()

    def generate(self, *, system: str, prompt: str, schema: type[T], effort: Effort = "medium", max_tokens: int = 16000) -> T:
        kwargs: dict = {}
        if self.model in _FALLBACK_MODELS:
            kwargs = {"betas": [_FALLBACK_BETA], "fallbacks": "default"}
        try:
            response = self.client.beta.messages.parse(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_format=schema,
                output_config={"effort": effort},
                **kwargs,
            )
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"Could not reach the Claude API: {exc}") from exc
        except anthropic.AuthenticationError as exc:
            raise LLMError("Claude API key missing or invalid (set ANTHROPIC_API_KEY)") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Claude API error {exc.status_code}: {exc.message}") from exc

        self.costs.add(self.provider, self.model, response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason == "refusal":
            raise LLMError("Claude declined this request")
        if response.stop_reason == "max_tokens":
            raise LLMError(f"Answer cut off at max_tokens={max_tokens}")
        if response.parsed_output is None:
            raise LLMError("Claude returned no structured output")
        return response.parsed_output


class OllamaLLM:
    """Local model through Ollama's /api/chat with JSON-schema constrained output."""

    provider = "ollama"

    def __init__(self, model: str, costs: CostTracker, host: str, num_ctx: int, http: httpx.Client | None = None):
        self.model = model
        self.costs = costs
        self.host = host.rstrip("/")
        self.num_ctx = num_ctx
        # Responses are streamed, so `read` is the longest allowed *silence* (loading the
        # model into memory can take minutes), not a cap on how long an answer may take.
        self.http = http or httpx.Client(timeout=httpx.Timeout(connect=5.0, read=300.0, write=60.0, pool=60.0))

    def generate(self, *, system: str, prompt: str, schema: type[T], effort: Effort = "medium", max_tokens: int = 16000) -> T:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        # Constrained decoding normally yields valid JSON; one retry with the
        # validation error covers the rare schema mismatch.
        for attempt in range(2):
            content = self._chat(messages, schema, max_tokens, effort)
            try:
                return schema.model_validate_json(content)
            except ValidationError as exc:
                if attempt == 1:
                    raise LLMError(f"{self.model} returned JSON that does not match {schema.__name__}: {exc}") from exc
                messages += [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": f"That JSON is invalid: {exc}. Return corrected JSON only."},
                ]
        raise AssertionError("unreachable")

    def _chat(self, messages: list[dict], schema: type[BaseModel], max_tokens: int, effort: Effort) -> str:
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "format": schema.model_json_schema(),
            "options": {"num_ctx": self.num_ctx, "num_predict": max_tokens, "temperature": 0},
        }
        # gpt-oss always reasons before answering; without a level it can spend
        # the whole output budget thinking. Map our effort onto its levels.
        if self.model.startswith("gpt-oss"):
            payload["think"] = effort if effort in ("low", "medium", "high") else "medium"
        content: list[str] = []
        final: dict = {}
        try:
            with self.http.stream("POST", f"{self.host}/api/chat", json=payload) as r:
                if r.status_code != 200:
                    body = r.read().decode(errors="replace")[:300]
                    if r.status_code == 404:
                        raise LLMError(f"Ollama model {self.model!r} not found; run `ollama pull {self.model}`")
                    raise LLMError(f"Ollama error {r.status_code}: {body}")
                for line in r.iter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if "error" in chunk:
                        raise LLMError(f"Ollama error: {chunk['error']}")
                    content.append(chunk.get("message", {}).get("content", ""))
                    if chunk.get("done"):
                        final = chunk
        except httpx.TimeoutException as exc:
            raise LLMError(f"Ollama went silent for over {self.http.timeout.read:.0f}s ({exc}); is the machine asleep or out of memory?") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Could not reach Ollama at {self.host} (is `ollama serve` running?): {exc}") from exc
        except json.JSONDecodeError as exc:
            raise LLMError(f"Ollama sent a malformed stream chunk: {exc}") from exc

        self.costs.add(self.provider, self.model, final.get("prompt_eval_count", 0), final.get("eval_count", 0))
        if not final:
            raise LLMError("Ollama stream ended before the answer was complete")
        if final.get("done_reason") == "length":
            raise LLMError(
                f"{self.model} answer cut off: it hit the {max_tokens}-token output limit or the {self.num_ctx}-token "
                "context (OLLAMA_NUM_CTX). Reasoning models can use the whole limit thinking."
            )
        return "".join(content)


def make_llm(role: str, settings: Settings, costs: CostTracker) -> LLM:
    provider = settings.main_provider if role == "main" else settings.worker_provider
    model = settings.main_model if role == "main" else settings.worker_model
    if provider == "anthropic":
        return ClaudeLLM(model, costs)
    return OllamaLLM(model, costs, settings.ollama_host, settings.ollama_num_ctx)

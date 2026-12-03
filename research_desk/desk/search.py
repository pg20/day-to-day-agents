"""Web search providers. Each returns a list of SearchHit (url + title + snippet).

- gemini:     Gemini with Google Search grounding (GEMINI_API_KEY). Best recall.
- ollama:     Ollama's hosted web search API (OLLAMA_API_KEY, free tier).
- duckduckgo: no key, no account; lowest quality but fully free and local-friendly.

Search only finds pages. Reading and quoting them happens later in the engine,
so every provider is held to the same evidence standard.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from .config import Settings
from .costs import CostTracker, gemini_search_fee

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchHit:
    url: str
    title: str = ""
    snippet: str = ""
    domain: str = ""  # known up front for redirect URLs (Gemini); otherwise taken from the final URL


class SearchError(RuntimeError):
    pass


class SearchProvider(Protocol):
    name: str

    def search(self, query: str, max_results: int) -> list[SearchHit]: ...


class GeminiSearch:
    name = "gemini"

    def __init__(self, model: str, costs: CostTracker):
        from google import genai  # imported lazily: only needed for this provider

        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise SearchError("SEARCH_PROVIDER=gemini needs GEMINI_API_KEY in .env")
        self.client = genai.Client(api_key=key)
        self.model = model
        self.costs = costs

    def search(self, query: str, max_results: int) -> list[SearchHit]:
        from google.genai import types

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=f"Search the web and list the most authoritative, recent sources about: {query}",
                config=types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())]),
            )
        except Exception as exc:  # the genai SDK raises several unrelated error types
            raise SearchError(f"Gemini search failed: {exc}") from exc

        usage = response.usage_metadata
        self.costs.add(
            "gemini",
            self.model,
            (usage.prompt_token_count or 0) if usage else 0,
            ((usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)) if usage else 0,
            extra_usd=gemini_search_fee(),
        )
        hits: list[SearchHit] = []
        seen: set[str] = set()
        for candidate in response.candidates or []:
            metadata = candidate.grounding_metadata
            for chunk in (metadata.grounding_chunks or []) if metadata else []:
                web = chunk.web
                if web and web.uri and web.uri not in seen:
                    seen.add(web.uri)
                    hits.append(SearchHit(url=web.uri, title=web.title or "", domain=(web.domain or web.title or "")))
        return hits[:max_results]


class OllamaWebSearch:
    name = "ollama"
    endpoint = "https://ollama.com/api/web_search"

    def __init__(self, http: httpx.Client | None = None):
        key = os.environ.get("OLLAMA_API_KEY")
        if not key:
            raise SearchError("SEARCH_PROVIDER=ollama needs OLLAMA_API_KEY (free at ollama.com/settings/keys)")
        self.http = http or httpx.Client(timeout=30.0, headers={"Authorization": f"Bearer {key}"})

    def search(self, query: str, max_results: int) -> list[SearchHit]:
        try:
            r = self.http.post(self.endpoint, json={"query": query, "max_results": max_results})
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise SearchError(f"Ollama web search failed: {exc}") from exc
        return [
            SearchHit(url=item["url"], title=item.get("title", ""), snippet=item.get("content", "")[:500])
            for item in r.json().get("results", [])
            if item.get("url")
        ][:max_results]


class DuckDuckGoSearch:
    name = "duckduckgo"
    max_parallel = 1  # parallel queries get rate-limited ("No results found")
    retries = 2
    backoff_s = 2.0

    def search(self, query: str, max_results: int) -> list[SearchHit]:
        from ddgs import DDGS

        for attempt in range(self.retries + 1):
            try:
                results = DDGS().text(query, max_results=max_results)
                break
            except Exception as exc:  # ddgs raises its own exception types per backend
                if attempt == self.retries:
                    raise SearchError(f"DuckDuckGo search failed: {exc}") from exc
                time.sleep(self.backoff_s * (attempt + 1))
        return [
            SearchHit(url=item["href"], title=item.get("title", ""), snippet=item.get("body", ""))
            for item in results
            if item.get("href")
        ]


def make_search(settings: Settings, costs: CostTracker) -> SearchProvider:
    if settings.search_provider == "gemini":
        return GeminiSearch(settings.gemini_model, costs)
    if settings.search_provider == "ollama":
        return OllamaWebSearch()
    return DuckDuckGoSearch()

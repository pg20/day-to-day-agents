"""Settings and research presets.

Every model call goes through one of two roles, each with its own provider:

- main:   planning, coverage checks, synthesis, verification, briefs (needs reasoning)
- worker: quote extraction from fetched pages (high volume, cheap)

Each role can be Claude ("anthropic") or a local model ("ollama"). Search has
its own provider: Gemini grounded search, Ollama web search, or DuckDuckGo
(no key, so `ollama` + `duckduckgo` runs with no cloud LLM at all).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent.parent

LLM_PROVIDERS = ("anthropic", "ollama")
SEARCH_PROVIDERS = ("gemini", "ollama", "duckduckgo")

DEFAULT_MODELS = {
    ("main", "anthropic"): "claude-opus-5-5",
    ("worker", "anthropic"): "claude-haiku-5-5",
    ("main", "ollama"): "gpt-oss:20b",
    ("worker", "ollama"): "gpt-oss:20b",
}


@dataclass(frozen=True)
class Preset:
    """How much work one research run may do."""

    name: str
    max_rounds: int  # search -> read -> coverage-check cycles
    queries_per_question: int  # queries per sub-question per round
    results_per_query: int  # search hits read per query
    max_cost_usd: float  # stop starting new research past `research_share` of this

    # Share of the budget research may use; the rest is kept for synthesis,
    # verification and briefs so a run always finishes with a report.
    research_share: float = 0.6


PRESETS: dict[str, Preset] = {
    "quick": Preset("quick", max_rounds=1, queries_per_question=1, results_per_query=3, max_cost_usd=0.40),
    "standard": Preset("standard", max_rounds=2, queries_per_question=2, results_per_query=4, max_cost_usd=1.00),
    "deep": Preset("deep", max_rounds=3, queries_per_question=3, results_per_query=5, max_cost_usd=3.00),
}


class ConfigError(ValueError):
    """Raised for an invalid or incomplete configuration."""


@dataclass(frozen=True)
class Settings:
    main_provider: str = "anthropic"
    main_model: str = DEFAULT_MODELS[("main", "anthropic")]
    worker_provider: str = "anthropic"
    worker_model: str = DEFAULT_MODELS[("worker", "anthropic")]
    search_provider: str = "gemini"
    gemini_model: str = "gemini-flash-latest"
    ollama_host: str = "http://localhost:11434"
    ollama_num_ctx: int = 16384
    data_dir: Path = PROJECT_DIR / "data"
    watchlist_path: Path = PROJECT_DIR / "watchlist.yaml"
    fetch_timeout_s: float = 15.0
    max_workers: int = 6

    @property
    def page_char_limit(self) -> int:
        """How much of a page the worker reads. Local models get less (small context)."""
        return 10_000 if self.worker_provider == "ollama" else 30_000

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Settings":
        load_dotenv(env_file or PROJECT_DIR / ".env")

        def get(name: str, default: str) -> str:
            return os.environ.get(name, "").strip() or default

        main_provider = get("MAIN_PROVIDER", "anthropic")
        worker_provider = get("WORKER_PROVIDER", main_provider)
        settings = cls(
            main_provider=main_provider,
            main_model=get("MAIN_MODEL", DEFAULT_MODELS.get(("main", main_provider), "")),
            worker_provider=worker_provider,
            worker_model=get("WORKER_MODEL", DEFAULT_MODELS.get(("worker", worker_provider), "")),
            search_provider=get("SEARCH_PROVIDER", "gemini"),
            gemini_model=get("GEMINI_MODEL", "gemini-flash-latest"),
            ollama_host=get("OLLAMA_HOST", "http://localhost:11434"),
            ollama_num_ctx=int(get("OLLAMA_NUM_CTX", "16384")),
            data_dir=Path(get("DESK_DATA_DIR", str(PROJECT_DIR / "data"))),
            watchlist_path=Path(get("DESK_WATCHLIST", str(PROJECT_DIR / "watchlist.yaml"))),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        for role, provider in (("MAIN_PROVIDER", self.main_provider), ("WORKER_PROVIDER", self.worker_provider)):
            if provider not in LLM_PROVIDERS:
                raise ConfigError(f"{role}={provider!r}; expected one of {LLM_PROVIDERS}")
        if self.search_provider not in SEARCH_PROVIDERS:
            raise ConfigError(f"SEARCH_PROVIDER={self.search_provider!r}; expected one of {SEARCH_PROVIDERS}")
        if not self.main_model or not self.worker_model:
            raise ConfigError("MAIN_MODEL and WORKER_MODEL must be set")

    def describe(self) -> dict[str, str]:
        return {
            "main": f"{self.main_provider}:{self.main_model}",
            "worker": f"{self.worker_provider}:{self.worker_model}",
            "search": self.search_provider + (f":{self.gemini_model}" if self.search_provider == "gemini" else ""),
        }

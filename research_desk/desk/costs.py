"""Cost tracking for every paid call in a run.

Prices are USD per 1M tokens. Claude prices are Anthropic's list prices.
Gemini prices and the per-query grounding fee are estimates: set
GEMINI_PRICE_IN / GEMINI_PRICE_OUT / GEMINI_SEARCH_FEE in .env to match your plan.
Local Ollama calls cost nothing.
"""

from __future__ import annotations

import os
import threading
from collections import defaultdict
from dataclasses import dataclass, field

CLAUDE_PRICES = {  # model: (input, output) per 1M tokens
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def price_per_million(provider: str, model: str) -> tuple[float, float]:
    if provider == "ollama":
        return (0.0, 0.0)
    if provider == "gemini":
        return (_env_float("GEMINI_PRICE_IN", 0.50), _env_float("GEMINI_PRICE_OUT", 3.00))
    if provider == "anthropic":
        if model not in CLAUDE_PRICES:
            # Unknown model: charge at the most expensive known rate so the
            # budget errs on the safe side.
            return max(CLAUDE_PRICES.values())
        return CLAUDE_PRICES[model]
    return (0.0, 0.0)


def gemini_search_fee() -> float:
    return _env_float("GEMINI_SEARCH_FEE", 0.014)


@dataclass
class _Line:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0


@dataclass
class CostTracker:
    """Thread-safe running total of tokens and dollars for one run."""

    limit_usd: float = float("inf")
    _lines: dict[str, _Line] = field(default_factory=lambda: defaultdict(_Line))
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, provider: str, model: str, input_tokens: int, output_tokens: int, extra_usd: float = 0.0) -> float:
        p_in, p_out = price_per_million(provider, model)
        usd = input_tokens * p_in / 1e6 + output_tokens * p_out / 1e6 + extra_usd
        with self._lock:
            line = self._lines[f"{provider}:{model}"]
            line.calls += 1
            line.input_tokens += input_tokens
            line.output_tokens += output_tokens
            line.usd += usd
        return usd

    def add_usd(self, label: str, usd: float) -> None:
        """Record a cost already computed elsewhere (e.g. planning done before the run)."""
        with self._lock:
            line = self._lines[label]
            line.calls += 1
            line.usd += usd

    @property
    def spent(self) -> float:
        with self._lock:
            return sum(line.usd for line in self._lines.values())

    def over(self, share: float = 1.0) -> bool:
        """True once spending has reached `share` of the limit."""
        return self.spent >= self.limit_usd * share

    def breakdown(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {
                key: {
                    "calls": line.calls,
                    "input_tokens": line.input_tokens,
                    "output_tokens": line.output_tokens,
                    "usd": round(line.usd, 4),
                }
                for key, line in sorted(self._lines.items())
            }

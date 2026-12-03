"""Source quality scoring: primary sources beat aggregators, fresh beats stale.

The score is a simple, explainable heuristic (0..1) rather than a model call,
so it is free, deterministic and easy to tune.
"""

from __future__ import annotations

from datetime import date, datetime

from .watchlist import Watchlist

PRIMARY_DOMAINS = {
    "arxiv.org", "github.com", "openreview.net", "aclanthology.org", "proceedings.neurips.cc",
    "anthropic.com", "openai.com", "deepmind.google", "ai.google.dev", "ai.meta.com", "mistral.ai",
    "huggingface.co", "pytorch.org", "python.org", "nvidia.com", "microsoft.com", "aws.amazon.com",
    "cloud.google.com", "research.google", "blog.google", "ollama.com", "nature.com", "science.org",
}
PRIMARY_PREFIXES = ("docs.", "developer.", "developers.", "research.", "engineering.", "blog.")
PRIMARY_SUFFIXES = (".gov", ".edu", ".ac.uk")
COMMUNITY_DOMAINS = {
    "news.ycombinator.com", "reddit.com", "medium.com", "substack.com", "dev.to", "stackoverflow.com",
    "towardsdatascience.com", "wikipedia.org", "simonwillison.net", "lilianweng.github.io", "youtube.com",
}
LOW_QUALITY_DOMAINS = {"pinterest.com", "quora.com", "facebook.com", "instagram.com", "tiktok.com", "scribd.com"}

TIER_SCORES = {"watchlist": 0.95, "primary": 0.85, "community": 0.6, "general": 0.5, "low": 0.1}


def _matches(domain: str, domains: set[str]) -> bool:
    return any(domain == d or domain.endswith("." + d) for d in domains)


def tier_of(domain: str, url: str, watchlist: Watchlist | None) -> str:
    if watchlist and (_matches(domain, watchlist.boosted_domains) or any(url.startswith(u) for u in watchlist.boosted_urls())):
        return "watchlist"
    if _matches(domain, LOW_QUALITY_DOMAINS):
        return "low"
    if _matches(domain, PRIMARY_DOMAINS) or domain.startswith(PRIMARY_PREFIXES) or domain.endswith(PRIMARY_SUFFIXES):
        return "primary"
    if _matches(domain, COMMUNITY_DOMAINS) or domain.endswith(".substack.com"):
        return "community"
    return "general"


def _age_days(published: str | None, today: date) -> int | None:
    if not published:
        return None
    try:
        return (today - datetime.fromisoformat(published[:10]).date()).days
    except ValueError:
        return None


def score_source(
    domain: str, url: str, published: str | None, *, time_sensitive: bool, watchlist: Watchlist | None = None, today: date | None = None
) -> tuple[float, str]:
    """Return (score 0..1, tier)."""
    tier = tier_of(domain, url, watchlist)
    score = TIER_SCORES[tier]
    age = _age_days(published, today or date.today())
    if time_sensitive and age is not None:
        if age > 730:
            score -= 0.3
        elif age > 365:
            score -= 0.15
        elif age < 90:
            score += 0.05
    return max(0.0, min(1.0, round(score, 2))), tier


def is_banned(domain: str, watchlist: Watchlist | None) -> bool:
    return bool(watchlist) and _matches(domain, watchlist.banned_domains)

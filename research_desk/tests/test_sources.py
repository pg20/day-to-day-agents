from datetime import date

import pytest

from desk.config import ConfigError, Settings
from desk.costs import CostTracker
from desk.quality import score_source, tier_of
from desk.watchlist import Watchlist, detect_type

TODAY = date(2026, 12, 2)


@pytest.mark.parametrize(
    "domain,tier",
    [("arxiv.org", "primary"), ("docs.python.org", "primary"), ("cs.stanford.edu", "primary"), ("medium.com", "community"),
     ("someone.substack.com", "community"), ("pinterest.com", "low"), ("random-blog.net", "general")],
)
def test_tiers(domain, tier):
    assert tier_of(domain, f"https://{domain}/x", None) == tier


def test_stale_sources_penalised_only_when_time_sensitive():
    fresh, _ = score_source("random.net", "https://random.net", "2026-11-01", time_sensitive=True, today=TODAY)
    stale, _ = score_source("random.net", "https://random.net", "2023-01-01", time_sensitive=True, today=TODAY)
    timeless, _ = score_source("random.net", "https://random.net", "2023-01-01", time_sensitive=False, today=TODAY)
    assert fresh > timeless > stale


@pytest.mark.parametrize(
    "url,kind",
    [("https://www.youtube.com/@aiDotEngineer", "youtube"), ("https://github.com/org/repo", "github"),
     ("https://arxiv.org/a/someone", "arxiv"), ("https://www.linkedin.com/in/someone", "linkedin"),
     ("https://x.com/someone", "x"), ("https://simonwillison.net", "website")],
)
def test_detect_type(url, kind):
    assert detect_type(url) == kind


def test_watchlist_roundtrip_and_duplicates(tmp_path):
    wl = Watchlist(tmp_path / "w.yaml")
    wl.add("simonwillison.net", priority="high")
    wl.add("https://github.com/org/repo", priority="high")
    with pytest.raises(ValueError):
        wl.add("https://simonwillison.net/")
    wl.save()
    loaded = Watchlist(tmp_path / "w.yaml")
    assert [e.url for e in loaded.entries] == ["https://simonwillison.net", "https://github.com/org/repo"]
    # Only website entries boost a whole domain; a repo boosts its own URL prefix.
    assert loaded.boosted_domains == {"simonwillison.net"}
    assert tier_of("github.com", "https://github.com/org/repo/issues/1", loaded) == "watchlist"
    assert tier_of("github.com", "https://github.com/other/repo", loaded) == "primary"
    assert loaded.remove("https://simonwillison.net")


def test_costs_by_provider():
    costs = CostTracker(limit_usd=1.0)
    costs.add("anthropic", "claude-opus-5-5", 1_000_000, 100_000)  # $4 + $2
    costs.add("ollama", "gpt-oss:20b", 5_000_000, 5_000_000)  # free
    assert costs.spent == pytest.approx(6.0)
    assert costs.over(0.6)
    assert costs.breakdown()["ollama:gpt-oss:20b"]["usd"] == 0


def test_unknown_claude_model_priced_conservatively():
    costs = CostTracker()
    costs.add("anthropic", "claude-future-9", 1_000_000, 0)
    assert costs.spent == pytest.approx(4.0)


def test_settings_from_env_local_mode(monkeypatch, tmp_path):
    for key in ("MAIN_MODEL", "WORKER_MODEL", "WORKER_PROVIDER"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MAIN_PROVIDER", "ollama")
    monkeypatch.setenv("SEARCH_PROVIDER", "duckduckgo")
    s = Settings.from_env(env_file=tmp_path / "missing.env")
    assert (s.main_provider, s.main_model, s.worker_provider, s.worker_model) == ("ollama", "gpt-oss:20b", "ollama", "gpt-oss:20b")
    assert s.page_char_limit == 10_000


def test_settings_reject_unknown_provider(monkeypatch, tmp_path):
    monkeypatch.setenv("MAIN_PROVIDER", "openai")
    with pytest.raises(ConfigError):
        Settings.from_env(env_file=tmp_path / "missing.env")

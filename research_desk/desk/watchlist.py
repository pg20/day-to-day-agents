"""Your watchlist: sources and creators you want research to favour.

Phase 1 uses it to boost (or ban) domains during research. Phase 2 adds
collectors that pull new posts from each entry on a schedule.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

from .fetch import domain_of

EntryType = Literal["website", "youtube", "github", "arxiv", "linkedin", "podcast", "x"]
Audience = Literal["builder", "pm", "both"]
Priority = Literal["high", "normal", "banned"]

_PATTERNS: list[tuple[str, EntryType]] = [
    (r"(youtube\.com|youtu\.be)/", "youtube"),
    (r"github\.com/", "github"),
    (r"arxiv\.org/", "arxiv"),
    (r"linkedin\.com/", "linkedin"),
    (r"(twitter\.com|//x\.com)/", "x"),
    (r"(podcasts\.apple\.com|open\.spotify\.com/show|/feed/podcast)", "podcast"),
]

# Types whose content is collected automatically from Phase 2 on. X has no
# reliable cheap access, so it is stored but not collected.
COLLECTABLE: set[str] = {"website", "youtube", "github", "arxiv", "linkedin", "podcast"}


class WatchEntry(BaseModel):
    name: str
    url: str
    type: EntryType = "website"
    audience: Audience = "both"
    priority: Priority = "normal"

    @property
    def domain(self) -> str:
        return domain_of(self.url)


def detect_type(url: str) -> EntryType:
    for pattern, kind in _PATTERNS:
        if re.search(pattern, url, re.IGNORECASE):
            return kind
    return "website"


def normalize_url(url: str) -> str:
    url = url.strip()
    if url.startswith("@"):  # a bare handle has no platform to infer; store it as typed
        return url
    return url if re.match(r"https?://", url) else f"https://{url}"


class Watchlist:
    def __init__(self, path: Path):
        self.path = path
        self.entries: list[WatchEntry] = []
        if path.exists():
            raw = yaml.safe_load(path.read_text()) or {}
            self.entries = [WatchEntry(**item) for item in raw.get("entries", [])]

    def save(self) -> None:
        data = {"entries": [e.model_dump() for e in self.entries]}
        self.path.write_text(
            "# Research Desk watchlist. Edit here or on the dashboard's Watchlist page.\n"
            "# priority: high (trusted, boosted) | normal | banned (never used as a source)\n"
            + yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
        )

    def add(self, url: str, name: str = "", audience: Audience = "both", priority: Priority = "normal") -> WatchEntry:
        url = normalize_url(url)
        if any(e.url.rstrip("/") == url.rstrip("/") for e in self.entries):
            raise ValueError(f"Already on the watchlist: {url}")
        entry = WatchEntry(name=name or domain_of(url) or url, url=url, type=detect_type(url), audience=audience, priority=priority)
        self.entries.append(entry)
        return entry

    def remove(self, url: str) -> bool:
        before = len(self.entries)
        self.entries = [e for e in self.entries if e.url.rstrip("/") != normalize_url(url).rstrip("/")]
        return len(self.entries) < before

    def _domains(self, priority: Priority) -> set[str]:
        # Shared platforms (youtube.com, github.com, linkedin.com...) host everyone,
        # so only website entries boost or ban a whole domain.
        return {e.domain for e in self.entries if e.priority == priority and e.type == "website" and e.domain}

    @property
    def boosted_domains(self) -> set[str]:
        return self._domains("high")

    @property
    def banned_domains(self) -> set[str]:
        return self._domains("banned")

    def boosted_urls(self) -> list[str]:
        """URL prefixes of high-priority non-website entries (a channel, a repo, a profile)."""
        return [e.url.rstrip("/") for e in self.entries if e.priority == "high" and e.type != "website"]

"""Fetch a web page or PDF and extract its readable text."""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx
import trafilatura
from pypdf import PdfReader
from pypdf.errors import PdfReadError

log = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (compatible; ResearchDesk/0.1; personal research tool)"
MAX_HTML_BYTES = 4_000_000
MAX_PDF_BYTES = 20_000_000
MAX_PDF_PAGES = 40  # papers put the findings early; appendices aren't worth the wait
MIN_TEXT_CHARS = 200  # below this the page is a stub, paywall, error page or a scanned PDF


@dataclass(frozen=True)
class Page:
    url: str  # final URL after redirects
    title: str
    text: str
    published: str | None
    domain: str


def domain_of(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host.removeprefix("www.")


def _is_pdf(response: httpx.Response) -> bool:
    content_type = response.headers.get("content-type", "")
    return "pdf" in content_type or (response.content[:5] == b"%PDF-")


def _pdf_date(raw: object) -> str | None:
    """PDF dates look like 'D:20240315120000Z'; return '2024-03-15'."""
    match = re.search(r"(\d{4})(\d{2})(\d{2})", str(raw or ""))
    return f"{match[1]}-{match[2]}-{match[3]}" if match else None


def extract_pdf(data: bytes, url: str) -> tuple[str, str, str | None] | None:
    """Return (title, text, published) for a text PDF, or None if it can't be read."""
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            reader.decrypt("")  # many "encrypted" PDFs only restrict printing
        parts = [page.extract_text() or "" for page in reader.pages[:MAX_PDF_PAGES]]
        meta = reader.metadata
    except (PdfReadError, ValueError, KeyError, TypeError) as exc:
        log.info("pdf unreadable %s: %s", url, exc)
        return None
    # PDF text breaks lines mid-sentence and hyphenates words at line ends; join them back.
    text = "\n".join(parts)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"(?<![.!?:\n])\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text) < MIN_TEXT_CHARS:
        return None  # scanned/image-only PDF
    # Title fallback: the first substantial line of page 1, taken before lines were joined
    # (joining would glue the author list onto it).
    first_lines = (line.strip() for line in (parts[0] if parts else "").splitlines())
    title = (meta.title if meta and meta.title else "") or next((line for line in first_lines if len(line) > 10), url)
    published = _pdf_date(meta.get("/CreationDate")) if meta else None
    return title[:200], text, published


def fetch_page(url: str, timeout: float = 15.0, client: httpx.Client | None = None) -> Page | None:
    """Return the page's main text, or None if it can't be read (logged, never raised)."""
    own_client = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=timeout, headers={"User-Agent": USER_AGENT})
    try:
        r = client.get(url)
    except httpx.HTTPError as exc:
        log.info("fetch failed %s: %s", url, exc)
        return None
    finally:
        if own_client:
            client.close()

    final_url = str(r.url)
    if r.status_code != 200:
        log.info("skip %s: status %s", url, r.status_code)
        return None

    if _is_pdf(r):
        if len(r.content) > MAX_PDF_BYTES:
            log.info("skip %s: pdf of %d bytes", url, len(r.content))
            return None
        extracted = extract_pdf(r.content, final_url)
        if extracted is None:
            return None
        title, text, published = extracted
        return Page(url=final_url, title=title, text=text, published=published, domain=domain_of(final_url))

    content_type = r.headers.get("content-type", "")
    if not any(t in content_type for t in ("html", "text/plain", "xml")) or len(r.content) > MAX_HTML_BYTES:
        log.info("skip %s: type %s, %d bytes", url, content_type, len(r.content))
        return None
    html = r.text
    text = trafilatura.extract(html, url=final_url, include_comments=False, include_tables=True, favor_precision=True)
    if not text or len(text) < MIN_TEXT_CHARS:
        return None
    meta = trafilatura.extract_metadata(html, default_url=final_url)
    return Page(
        url=final_url,
        title=(meta.title if meta and meta.title else "") or final_url,
        text=text,
        published=meta.date if meta and meta.date else None,
        domain=domain_of(final_url),
    )

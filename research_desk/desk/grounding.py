"""Deterministic grounding checks: code, not a model, decides what counts as evidence.

- A quote is kept only if it really appears on the fetched page.
- A stat card is kept only if its number really appears in its quote.
- Report citations are checked against the evidence store and renumbered.
"""

from __future__ import annotations

import re
import unicodedata

_TRANSLATE = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", " ": " "})
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…|\[\.\.\.\])\s*")
EVIDENCE_TAG = re.compile(r"\[(E\d+(?:\s*,\s*E\d+)*)\]")
MIN_QUOTE_CHARS = 20


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE)
    return re.sub(r"\s+", " ", text).strip().lower()


def quote_on_page(quote: str, page_text: str) -> bool:
    """True if the quote (or each '...'-separated part, in order) appears in the page text."""
    page = normalize(page_text)
    parts = [normalize(p) for p in _ELLIPSIS.split(quote) if p.strip()]
    if not parts or sum(len(p) for p in parts) < MIN_QUOTE_CHARS:
        return False
    position = 0
    for part in parts:
        found = page.find(part.strip(" \"'"), position)
        if found < 0:
            return False
        position = found + len(part)
    return True


_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def _numbers(text: str) -> list[str]:
    return [n.replace(",", "") for n in _NUMBER.findall(text)]


def number_in_quote(number: str, quote: str) -> bool:
    """True if every number in the figure appears in the quote.

    Tolerates units and wording ('$2.4M' vs '2.4 million', '11B' vs '11 billion')
    and ranges ('2–3×' needs both 2 and 3). Numbers written as words don't count.
    """
    wanted = _numbers(number)
    return bool(wanted) and set(wanted) <= set(_numbers(quote))


# A "figure" is a claim-like number: a percentage, a multiple, money, a range or a
# quantity with a unit. Plain digits in names ("GPT-4", "Llama 3") are not figures.
_FIGURE = re.compile(
    r"\$\s?\d"
    r"|\d+(?:[.,]\d+)?\s*(?:[–-]|to)\s*\d+(?:[.,]\d+)?"
    r"|\d+(?:[.,]\d+)?\s*(?:%|×|x\b|times\b|percent\b|ms\b|seconds?\b|minutes?\b|hours?\b|tokens?\b"
    r"|[KMB]\b|billion\b|million\b|thousand\b|GB\b|TB\b|GPUs?\b)"
    r"|(?<![\w.-])\d{2,}(?:[.,]\d+)?(?![\w-])",  # a standalone multi-digit number or year ("batch of 64", "in 2023")
    re.IGNORECASE,
)


def has_figure(text: str) -> bool:
    return bool(_FIGURE.search(EVIDENCE_TAG.sub("", text)))


_PSEUDO_TAG = re.compile(r"\s*\[(?!E\d)(?!\d+\])[^\]\n]{1,30}\]")


def strip_pseudo_tags(text: str) -> str:
    """Remove bracketed labels a model invents in place of evidence tags, e.g. '[gaps]', '[citation needed]'."""
    return _PSEUDO_TAG.sub("", text)


_ID_MENTION = re.compile(r"\s*\bE\d+(?:\s*[–-]\s*E\d+)?(?:\s*(?:,|and)\s*E\d+(?:\s*[–-]\s*E\d+)?)*\b")


def strip_evidence_mentions(text: str) -> str:
    """Remove internal evidence ids from prose meant for readers ('papers E1–E3 and E5' -> 'papers')."""
    text = _ID_MENTION.sub("", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return re.sub(r"\s+([.,;:)])", r"\1", text).strip()


def cited_ids(text: str) -> list[str]:
    ids: list[str] = []
    for group in EVIDENCE_TAG.findall(text):
        ids.extend(part.strip() for part in group.split(","))
    return ids


_LIST_MARKER = re.compile(r"^(?:\d+[.)]|[-*+])\s+")


def split_sentences(text: str) -> list[str]:
    """Split markdown prose into sentences, keeping trailing evidence tags attached.

    List markers ("1.", "-") are not part of any sentence, so a numbered list is
    never mistaken for a sentence that is just a number.
    """
    sentences: list[str] = []
    for line in text.splitlines():
        line = _LIST_MARKER.sub("", line.strip())
        if not line:
            continue
        # Split after sentence-ending punctuation (optionally followed by tags) and before a capital/quote/bullet.
        parts = re.split(r"(?<=[.!?])((?:\s*\[E\d+(?:\s*,\s*E\d+)*\])*)\s+(?=[A-Z\"'*(\[-])", line)
        # re.split with a capture group interleaves the captured tags; glue them back.
        merged: list[str] = []
        for i in range(0, len(parts), 2):
            sentence = parts[i] + (parts[i + 1] if i + 1 < len(parts) else "")
            if sentence.strip():
                merged.append(sentence.strip())
        sentences.extend(merged)
    return sentences


def renumber_citations(texts: list[str], evidence_url: dict[str, str]) -> tuple[list[str], list[str]]:
    """Replace [E3, E7] tags with numbered source refs [1][2], one number per URL.

    Returns the rewritten texts and the ordered list of cited URLs. Unknown
    evidence ids are dropped from the tags.
    """
    order: list[str] = []

    def number(url: str) -> int:
        if url not in order:
            order.append(url)
        return order.index(url) + 1

    def replace(match: re.Match) -> str:
        nums: list[int] = []
        for eid in (p.strip() for p in match.group(1).split(",")):
            url = evidence_url.get(eid)
            if url and (n := number(url)) not in nums:
                nums.append(n)
        return "".join(f"[{n}]" for n in sorted(nums))

    return [EVIDENCE_TAG.sub(replace, t) for t in texts], order

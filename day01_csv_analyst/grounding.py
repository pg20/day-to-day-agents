"""Number grounding: every figure in the final answer must come from a tool result.

A model can do mental maths, round wrongly, or simply invent a figure. None of
that raises an error, so the agent can't self-correct it - unless we check the
answer against what the tools actually returned.
"""

from __future__ import annotations

import re

# "237,065.25" / "237 065.25" (narrow no-break space) / "$1.2M" / "27.5%"
_THOUSANDS_SEP = re.compile(r"(?<=\d)[,   ](?=\d{3}(?!\d))")
# Not preceded by a letter, digit, "." or "-": skips IDs (ORD-10068) and date parts (2025-01-02).
_NUMBER = re.compile(r"(?<![\w.\-])(-?\d+(?:\.\d+)?)\s*([kKmMbB](?![a-zA-Z]))?")
_SUFFIX = {"k": 1e3, "m": 1e6, "b": 1e9}


def numbers_in(text: str) -> list[float]:
    """All numbers in text, with thousands separators and k/M/B suffixes resolved."""
    text = _THOUSANDS_SEP.sub("", text)
    out = []
    for num, suffix in _NUMBER.findall(text):
        value = float(num)
        if suffix:
            value *= _SUFFIX[suffix.lower()]
        out.append(value)
    return out


def _matches(answer_value: float, source: float) -> bool:
    """Does a number in the answer correspond to a source number, allowing for
    rounding (to 0-2 decimals), k/M display and percentages (0.275 -> 27.5)?"""
    a = abs(answer_value)
    for s in (abs(source), abs(source) * 100):
        if abs(a - s) < 1e-9:
            return True
        for d in (0, 1, 2):
            if abs(round(s, d) - a) < 1e-9:
                return True
        # display rounding of big numbers: 237065.25 shown as 237.1K -> 237100
        if s >= 1000 and a >= 1000 and abs(a - s) / s <= 0.005:
            return True
    return False


def is_trivial(value: float) -> bool:
    """Small integers (list numbering, "top 3", "Q4") and years aren't worth checking."""
    return value.is_integer() and (abs(value) <= 10 or 1900 <= value <= 2100)


def ungrounded_numbers(answer: str, sources: set[float]) -> list[float]:
    """Numbers in `answer` that don't match anything in `sources`."""
    missing: list[float] = []
    for v in numbers_in(answer):
        if is_trivial(v) or v in missing:
            continue
        if not any(_matches(v, s) for s in sources):
            missing.append(v)
    return missing


def fmt(v: float) -> str:
    return f"{v:,.0f}" if v.is_integer() else f"{v:,.2f}".rstrip("0").rstrip(".")

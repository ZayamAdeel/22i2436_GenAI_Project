"""Deterministic validation. Nothing the model says reaches the user unchecked."""
from __future__ import annotations

import re
from datetime import datetime
from difflib import SequenceMatcher

from dateutil import parser as dateparser

from . import config

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w%./,:-]+")


def normalize(s: str) -> str:
    """Lower-case, unify quotes/dashes, collapse whitespace (PDF line breaks etc.)."""
    s = (s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"')
          .replace("\u201d", '"').replace("\u2013", "-").replace("\u2014", "-")
          .replace("\u00a0", " "))
    return _WS.sub(" ", s).strip().lower()


def quote_match_ratio(quote: str, page_text: str) -> float:
    """1.0 if the quote occurs verbatim (after normalisation), else best fuzzy window ratio."""
    q, p = normalize(quote), normalize(page_text)
    if not q:
        return 0.0
    if q in p:
        return 1.0
    if len(q) > len(p):
        return SequenceMatcher(None, q, p, autojunk=False).ratio()
    step = max(1, len(q) // 8)
    best = 0.0
    for i in range(0, max(1, len(p) - len(q) + 1), step):
        r = SequenceMatcher(None, q, p[i:i + len(q)], autojunk=False).ratio()
        if r > best:
            best = r
            if best >= 0.98:
                break
    return best


def quote_is_verified(quote: str, page_text: str) -> bool:
    """Fuzzy match AND every number in the quote must exist on the page.

    Fuzzy matching alone is unsafe: "90 days" scores ~0.92 against "182 days".
    """
    if quote_match_ratio(quote, page_text) < config.QUOTE_MATCH_MIN:
        return False
    return numbers_in(quote) <= numbers_in(page_text)


_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_WORD_NUMS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
              "seven": "7", "eight": "8", "nine": "9", "ten": "10", "twelve": "12",
              "fifteen": "15", "twenty": "20", "thirty": "30", "sixty": "60", "ninety": "90"}


def numbers_in(text: str) -> set[str]:
    """Numeric tokens (commas stripped, leading zeros stripped, spelled-out numbers mapped)."""
    out = {n.replace(",", "").lstrip("0") or "0" for n in _NUM.findall(text)}
    for w, n in _WORD_NUMS.items():
        if re.search(rf"\b{w}\b", text, re.I):
            out.add(n)
    return out


def unsupported_numbers(generated: str, source: str) -> set[str]:
    """Numbers in model output that do not appear in its source text (hallucination signal)."""
    return numbers_in(generated) - numbers_in(source)


# --- dates -----------------------------------------------------------------------------------
_DATE_TIME_RE = re.compile(
    r"((?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day,?\s+)?"
    r"([A-Z][a-z]+\.?\s+\d{1,2},?\s+\d{4})(?:\s+(?:at\s+)?(\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)|\d{3,4}\s*HRS))?")


def parse_datetime(text: str) -> datetime | None:
    """Parse strings like 'Thursday, December 17, 2026 10:30 AM' or '17-December-2026 1030 HRS'."""
    t = text.strip()
    m = re.search(r"(\d{1,2})[-\s]([A-Za-z]+)[-\s,]+(\d{4})(?:\s*\([A-Za-z]+\))?\s*(\d{3,4})\s*HRS", t, re.I)
    try:
        if m:
            hhmm = m.group(4).zfill(4)
            return dateparser.parse(f"{m.group(1)} {m.group(2)} {m.group(3)} {hhmm[:2]}:{hhmm[2:]}")
        m = _DATE_TIME_RE.search(t)
        if m:
            return dateparser.parse(" ".join(x for x in (m.group(2), m.group(3)) if x))
        return dateparser.parse(t, fuzzy=True)
    except (ValueError, OverflowError):
        return None


def dates_conflict(a: datetime | None, b: datetime | None, tolerance_minutes: int = 0) -> bool:
    if not a or not b:
        return False
    return abs((a - b).total_seconds()) > tolerance_minutes * 60


PLACEHOLDER_RE = re.compile(r"\[\s*(?:enter|insert|select|tick|name|address|specify|mention)[^\]]{0,120}\]", re.I)


def find_placeholders(text: str) -> list[str]:
    """Unfilled template slots such as '[Enter eligibility of bidder]'."""
    return [m.group(0) for m in PLACEHOLDER_RE.finditer(text)]

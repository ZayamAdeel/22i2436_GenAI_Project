"""Locate the standard EPADS sections by their page headings.

EPADS-generated bidding documents use fixed headings, so we can send the model
(or the rule extractors) the *right pages* instead of searching 250 pages blindly.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .parsing import ParsedDoc

# key -> regex that must match a page's first line (whole line, case-insensitive)
HEADINGS: dict[str, str] = {
    "notice": r"(request for bids|procurement notice|invitation to (e-)?bids?)",
    "itb": r"instructions to bidders",
    "bds": r"(bids?|proposals?) data sheet( \(bds\))?",
    "eligibility": r"eligibility criteria",
    "evaluation": r"evaluation criteria",
    "items": r"items/lots",
    "specs": r"(items?/lots? specifications?|services specifications|required services|scope of work)",
    "price": r"price schedule",
    "gcc": r"general conditions of contract",
    "scc": r"special conditions of contract",
    "bid_security_decl": r"(form \d+: )?bid securing declaration",
    "contract_form": r"contract form",
    "integrity": r"integrity pact",
    "performance": r"performance guarantee form",
    "annexure": r"annexure",
    "forms": r"(procurement forms|additional forms and documents)",
}
_COMPILED = {k: re.compile(rf"^{v}\s*:?$", re.I) for k, v in HEADINGS.items()}


@dataclass
class Section:
    key: str
    start: int   # PDF page, inclusive
    end: int     # PDF page, inclusive

    def pages(self) -> range:
        return range(self.start, self.end + 1)


def _first_line(text: str) -> str:
    for ln in text.split("\n"):
        if ln.strip():
            return ln.strip()
    return ""


def find_sections(doc: ParsedDoc, start: int = 1, end: int | None = None) -> dict[str, Section]:
    """Return {key: Section}. A section runs from its heading page to the next heading page.

    `start`/`end` restrict the search to one tender inside a bundled PDF.
    """
    end = end or doc.n_pages
    starts: list[tuple[int, str]] = []
    for p in doc.pages[start - 1:end]:
        fl = _first_line(p.text)
        if not fl or fl.lower().startswith("table of contents"):
            continue
        for key, rx in _COMPILED.items():
            if rx.match(fl):
                starts.append((p.index, key))
                break
    out: dict[str, Section] = {}
    for i, (idx, key) in enumerate(starts):
        sec_end = (starts[i + 1][0] - 1) if i + 1 < len(starts) else end
        if key in out:        # same heading again (e.g. a divider page then content): extend
            out[key].end = max(out[key].end, sec_end)
        else:
            out[key] = Section(key, idx, sec_end)
    return out


def section_text(doc: ParsedDoc, sec: Section | None) -> list[tuple[int, str]]:
    if not sec:
        return []
    return [(i, doc.page(i).text) for i in sec.pages()]


def section_of_page(sections: dict[str, Section], page: int) -> str:
    for s in sections.values():
        if s.start <= page <= s.end:
            return s.key
    return ""


@dataclass
class TenderView:
    """One tender inside a (possibly bundled) D01 PDF: a page range plus its sections."""
    doc: ParsedDoc
    start: int
    end: int
    index: int = 1
    total: int = 1
    sections: dict[str, Section] = None

    def __post_init__(self):
        if self.sections is None:
            self.sections = find_sections(self.doc, self.start, self.end)

    @property
    def pages(self):
        return self.doc.pages[self.start - 1:self.end]

    def sec_pages(self, *keys: str) -> list[tuple[int, str]]:
        out: list[tuple[int, str]] = []
        for k in keys:
            out += section_text(self.doc, self.sections.get(k))
        return out

    @property
    def name(self) -> str:
        base = self.doc.tender_id or self.doc.filename
        return base if self.total == 1 else f"{base}#{self.index}"


_COVER_RE = re.compile(r"standard bidding document", re.I)


def split_tenders(doc: ParsedDoc) -> list[TenderView]:
    """Some D01 files bundle several bidding documents (e.g. T003 has 3, T030 has 2).

    Each one starts with its own 'Standard Bidding Document' cover page.
    """
    starts = [1]
    for p in doc.pages[1:]:
        if _COVER_RE.match(_first_line(p.text)):
            starts.append(p.index)
    views = []
    for i, st in enumerate(starts):
        en = (starts[i + 1] - 1) if i + 1 < len(starts) else doc.n_pages
        views.append(TenderView(doc, st, en, index=i + 1, total=len(starts)))
    return views

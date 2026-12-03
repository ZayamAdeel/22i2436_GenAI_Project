"""Data contracts. Every finding carries its evidence; nothing is shown without it."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

# Status labels required by the proposal's checklist.
CONFIRMED = "confirmed"
MISSING = "missing information"
VERIFY = "needs manual verification"
STATUSES = (CONFIRMED, MISSING, VERIFY)

MANDATORY = "mandatory"
CONDITIONAL = "conditional"
INFORMATIONAL = "informational"
REQ_TYPES = (MANDATORY, CONDITIONAL, INFORMATIONAL)

NOT_FOUND = "Not found in the provided documents"


@dataclass
class Evidence:
    doc: str                    # filename, e.g. T001-D01.pdf
    page: int                   # 1-based PDF page index
    label: Optional[int]        # printed page number (may differ), if detected
    quote: str                  # verbatim passage from that page
    verified: bool = True       # quote found on the cited page (fuzzy)
    ocr: bool = False           # came from OCR text (more error-prone)

    def cite(self) -> str:
        s = f"{self.doc} p.{self.page}"
        if self.label:
            s += f" (printed p.{self.label})"
        return s


@dataclass
class Finding:
    key: str                    # machine key, e.g. "bid_deadline"
    title: str                  # human label
    value: str                  # extracted / plain-language text
    category: str = "brief"     # brief | registration | eligibility | document | submission | financial | risk
    req_type: str = INFORMATIONAL
    status: str = CONFIRMED
    evidence: list[Evidence] = field(default_factory=list)
    source: str = "rule"        # rule | llm
    note: str = ""              # e.g. why it was downgraded
    meta: dict = field(default_factory=dict)   # e.g. {"iso": "2026-12-17T10:30:00"}

    def to_dict(self):
        return asdict(self)


@dataclass
class Flag:
    severity: str               # high | medium | low
    kind: str                   # e.g. conflicting_dates, scanned_pages, placeholder
    message: str
    evidence: list[Evidence] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


@dataclass
class DocInfo:
    filename: str
    code: Optional[str]         # D01 / D02 / D03
    role: str                   # tender_document | advertisement | invoice | duplicate_of_D01 | unknown
    n_pages: int
    used: bool = True           # False => ignored for extraction (e.g. duplicate)
    note: str = ""


@dataclass
class Analysis:
    tender_id: str
    docs: list[DocInfo] = field(default_factory=list)
    brief: list[Finding] = field(default_factory=list)
    requirements: list[Finding] = field(default_factory=list)   # registrations, eligibility, documents, financial
    checklist: list[Finding] = field(default_factory=list)
    flags: list[Flag] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    llm_used: bool = False

    def to_dict(self):
        return asdict(self)

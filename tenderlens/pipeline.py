"""Orchestration: parse -> locate sections -> extract -> cross-check -> flag -> checklist."""
from __future__ import annotations

import copy
import hashlib
import os
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional

from . import config, validate
from .chunking import chunk_tender
from .crossdoc import analyze_invoice, check_advertisement, classify_docs
from .extract import (extract_brief, extract_eligibility, extract_required_documents,
                      find_placeholder_flags, first, make_ev, squash)
from .llm_tasks import refine_findings
from .parsing import PARSER_VERSION, ParsedDoc, page_label_gaps, parse_pdf
from .retrieval import Retriever
from .schemas import (CONFIRMED, CONDITIONAL, INFORMATIONAL, MANDATORY, MISSING, VERIFY, Analysis, DocInfo,
                      Evidence, Finding, Flag)
from .sections import TenderView, split_tenders

KEY_SECTIONS = ("notice", "bds", "eligibility", "evaluation", "items")


@dataclass
class TenderResult:
    view: TenderView
    analysis: Analysis
    _retriever: Optional[Retriever] = field(default=None, repr=False)

    def retriever(self, embedder=None) -> Retriever:
        if self._retriever is None:
            use = embedder if (embedder is not None and config.USE_EMBEDDINGS) else None
            self._retriever = Retriever(chunk_tender(self.view), embedder=use)
        return self._retriever


# --------------------------------------------------------------------------------------------
def load_parsed(path: str, ocr: bool, cache_dir: Optional[str] = None) -> ParsedDoc:
    """Parse a PDF, caching the result (OCR is slow, so never do it twice)."""
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        with open(path, "rb") as fh:
            sha = hashlib.sha256(fh.read()).hexdigest()[:16]
        cp = os.path.join(cache_dir, f"{sha}_{int(ocr)}_v{PARSER_VERSION}.pkl")
        if os.path.exists(cp):
            with open(cp, "rb") as fh:
                doc = pickle.load(fh)
            doc.path, doc.filename = path, os.path.basename(path)
            return doc
    doc = parse_pdf(path, ocr=ocr)
    if cache_dir:
        with open(cp, "wb") as fh:
            pickle.dump(doc, fh)
    return doc


def analyze_files(d01_path: str, d02_path: str | None = None, d03_path: str | None = None, *,
                  llm=None, ocr: bool | None = None, today: datetime | None = None,
                  cache_dir: str | None = None,
                  progress: Optional[Callable[[str], None]] = None) -> list[TenderResult]:
    """Analyse one tender package. Returns one result per tender found in D01 (bundles have several)."""
    say = progress or (lambda m: None)
    ocr = config.OCR_ENABLED if ocr is None else ocr
    say("Reading tender document (D01)...")
    d01 = load_parsed(d01_path, ocr, cache_dir)
    d02 = load_parsed(d02_path, ocr, cache_dir) if d02_path else None
    d03 = load_parsed(d03_path, ocr, cache_dir) if d03_path else None
    infos = classify_docs(d01, d02, d03, d01_path, d02_path)
    ad_ok = d02 is not None and any(i.code == "D02" and i.used for i in infos)
    results = []
    for tv in split_tenders(d01):
        say(f"Analysing {tv.name} (PDF pages {tv.start}-{tv.end})...")
        results.append(analyze_tender(tv, d02 if ad_ok else None, d03, infos, today=today, llm=llm, progress=progress))
    return results


def analyze_tender(tv: TenderView, ad: ParsedDoc | None, inv: ParsedDoc | None, infos: list[DocInfo], *,
                   today: datetime | None = None, llm=None,
                   progress: Optional[Callable[[str], None]] = None) -> TenderResult:
    today = today or datetime.now()
    a = Analysis(tender_id=tv.name, docs=copy.deepcopy(infos))
    brief, flags = extract_brief(tv)
    elig, f2 = extract_eligibility(tv)
    docs_req = extract_required_documents(tv)
    flags += f2

    # supplementary documents
    if ad is not None:
        fa, fla = check_advertisement(tv, ad, brief)
        brief += fa
        flags += fla
    if inv is not None:
        fi, fli = analyze_invoice(tv, inv, brief)
        brief += fi
        flags += fli

    flags += find_placeholder_flags(tv)
    flags += document_health_flags(tv)
    flags += date_flags(tv, brief, today)
    flags += financial_flags(brief)

    reqs = elig + docs_req
    if llm is not None:
        if progress:
            progress("Rewriting clauses in plain language (local model)...")
        reqs = refine_findings(llm, reqs)
        a.llm_used = True
    a.brief, a.requirements, a.flags = brief, reqs, sort_flags(flags)
    a.checklist = build_checklist(tv, brief, reqs)
    a.warnings = list(tv.doc.warnings)
    return TenderResult(tv, a)


# --------------------------------------------------------------------------------------------
# Flags
# --------------------------------------------------------------------------------------------
SEV = {"high": 0, "medium": 1, "low": 2}


def sort_flags(flags: list[Flag]) -> list[Flag]:
    return sorted(flags, key=lambda f: SEV.get(f.severity, 3))


def document_health_flags(tv: TenderView) -> list[Flag]:
    out: list[Flag] = []
    doc = tv.doc
    scans = [p.index for p in tv.pages if p.image_page]
    key_pages = {i for k in KEY_SECTIONS for sec in [tv.sections.get(k)] if sec for i in sec.pages()}
    if scans:
        hit_key = [i for i in scans if i in key_pages]
        shown = ", ".join(map(str, scans[:12])) + (" ..." if len(scans) > 12 else "")
        out.append(Flag("high" if hit_key else "medium", "scanned_pages",
                        f"{len(scans)} page(s) are scanned images with no readable text (PDF p. {shown})."
                        + (" Some are inside key sections (notice / data sheet / eligibility), so requirements "
                           "may be missing from this summary." if hit_key else
                           " These are typically signed forms or annexures; review them manually.")
                        + " Enable OCR (install Tesseract) to read them."))
    ocr_pages = [p.index for p in tv.pages if p.ocr]
    if ocr_pages:
        out.append(Flag("low", "ocr_used", f"{len(ocr_pages)} page(s) were read with OCR and may contain "
                        "recognition errors; items sourced from them are marked 'needs manual verification'."))
    for msg in page_label_gaps(doc, tv.start, tv.end):
        out.append(Flag("medium", "missing_pages", msg + " Check that the document is complete."))
    for key in ("notice", "bds", "eligibility"):
        if key not in tv.sections:
            out.append(Flag("medium", "section_missing", f"The standard '{key}' section could not be located; "
                            "the summary may be incomplete."))
    return out


def date_flags(tv: TenderView, brief: list[Finding], today: datetime) -> list[Flag]:
    out: list[Flag] = []
    by = {f.key: f for f in brief}
    dl = by.get("bid_deadline")
    if dl and dl.status != MISSING and dl.meta.get("iso"):
        dt = datetime.fromisoformat(dl.meta["iso"])
        days = (dt - today).total_seconds() / 86400
        if days < 0:
            out.append(Flag("high", "deadline_passed",
                            f"The submission deadline ({dt:%d %b %Y %H:%M}) has already passed.", dl.evidence))
        elif days <= 3:
            out.append(Flag("high", "deadline_soon",
                            f"Only {days:.1f} day(s) left until the submission deadline ({dt:%d %b %Y %H:%M}).",
                            dl.evidence))
        elif days <= 7:
            out.append(Flag("medium", "deadline_soon",
                            f"{days:.0f} days left until the submission deadline ({dt:%d %b %Y %H:%M}).", dl.evidence))
        # notice vs BDS deadline inside D01
        hit = first(tv, r"on or before\s+([A-Za-z]+day,?\s+[A-Za-z]+\s+\d{1,2},?\s+\d{4}\s+\d{1,2}:\d{2}\s*(?:AM|PM))",
                    tv.sec_pages("notice"))
        if hit:
            ndt = validate.parse_datetime(hit[1].group(1))
            if ndt and ndt != dt:
                out.append(Flag("high", "conflicting_dates",
                                f"The notice says bids are due {ndt:%d %b %Y %H:%M} but the Bid Data Sheet says "
                                f"{dt:%d %b %Y %H:%M}. Ask the agency which is correct.",
                                [make_ev(tv, hit[0], hit[1].group(0)), dl.evidence[0]]))
    op = by.get("bid_opening")
    if dl and op and dl.meta.get("iso") and op.meta.get("iso"):
        if datetime.fromisoformat(op.meta["iso"]) < datetime.fromisoformat(dl.meta["iso"]):
            out.append(Flag("high", "conflicting_dates",
                            "The bid opening time is earlier than the submission deadline, which is inconsistent.",
                            dl.evidence + op.evidence))
    return out


def financial_flags(brief: list[Finding]) -> list[Flag]:
    out: list[Flag] = []
    by = {f.key: f for f in brief}
    amt, form = by.get("bid_security_amount"), by.get("bid_security_form")
    alt = by.get("bid_security_alt")
    if form and form.status == MISSING and form.value == "Left blank in the document":
        out.append(Flag("medium", "blank_field", "The bid security instrument/form is left blank in the Bid Data Sheet.",
                        form.evidence))
    if amt and amt.status == MISSING:
        out.append(Flag("medium", "bid_security_amount",
                        "A bid security is mentioned but its amount could not be found; check the Items/Lots "
                        "table or ask the agency." + (" The notice also allows a Bid Securing Declaration." if alt else ""),
                        []))
    return out


# --------------------------------------------------------------------------------------------
# Checklist
# --------------------------------------------------------------------------------------------
def _item(i: int, title: str, src: Finding, group: str) -> Finding:
    f = copy.deepcopy(src)
    f.key = f"chk_{i}"
    f.title = title
    f.category = group
    return f


def build_checklist(tv: TenderView, brief: list[Finding], reqs: list[Finding]) -> list[Finding]:
    by = {f.key: f for f in brief}
    items: list[Finding] = []

    def add(title, src, group):
        items.append(_item(len(items) + 1, title, src, group))

    # EPADS registration (from the notice)
    hit = first(tv, r"(Bidders\s+are\s+required\s+to\s+get\s+themselves\s+registered\s+on\s+EPADS.{0,30}?Bidding\s+process\.?)",
                tv.sec_pages("notice"))
    if hit:
        f = Finding("epads", "Register on EPADS v2.0", squash(hit[1].group(1)), "registration", MANDATORY, CONFIRMED,
                    [make_ev(tv, hit[0], hit[1].group(1))])
        add("Be registered on EPADS v2.0 to bid", f, "Registration")
    for f in reqs:
        if f.category == "registration":
            add(f"Hold valid registration: {f.value}", f, "Registration")
    for f in reqs:
        if f.key.startswith("elig_"):
            add(f"Meet: {f.value}", f, "Eligibility")
        elif f.key in ("eligibility_none",):
            add("Check for additional eligibility criteria", f, "Eligibility")
    for f in reqs:
        if f.category == "document":
            add(f"Prepare: {f.value}", f, "Documents")
    for key, label in (("bid_security_form", "Arrange bid security ({v})"),
                       ("bid_security_amount", "Bid security amount: {v}"),
                       ("bid_security_payee", "Make bid security payable to: {v}"),
                       ("validity", "Keep your bid valid for {v}")):
        f = by.get(key)
        if f:
            add(label.format(v=f.value) if f.status != MISSING else f"{f.title}: not stated; ask the agency", f, "Bid security & validity")
    for key, label in (("clarification", "Send any clarification questions by {v}"),
                       ("bid_deadline", "Submit your bid by {v}"),
                       ("channel", "{v}")):
        f = by.get(key)
        if f:
            add(label.format(v=f.value) if f.status != MISSING else f"{f.title}: not found", f, "Submission")
    return items


# --------------------------------------------------------------------------------------------
# Plain deterministic summary (no model => cannot hallucinate)
# --------------------------------------------------------------------------------------------
def brief_summary(a: Analysis) -> str:
    by = {f.key: f for f in a.brief}
    def v(k, default="(not stated)"):
        f = by.get(k)
        return f.value if f and f.status != MISSING else default
    parts = [f"{v('agency')} invites bids for \"{v('title')}\" (EPADS ref. {v('reference')}), "
             f"a {v('kind', 'procurement').lower()} procurement using {v('method', 'an unspecified method')}."]
    if by.get("bid_deadline") and by["bid_deadline"].status != MISSING:
        parts.append(f"Bids are due {v('bid_deadline')}" + (f" and will be opened {v('bid_opening')}." if by.get('bid_opening') and by['bid_opening'].status != MISSING else "."))
    if by.get("validity") and by["validity"].status != MISSING:
        parts.append(f"Bids must remain valid for {v('validity')}.")
    regs = [f.value for f in a.requirements if f.category == "registration"]
    if regs:
        parts.append("Required registrations: " + ", ".join(regs) + ".")
    return " ".join(parts)

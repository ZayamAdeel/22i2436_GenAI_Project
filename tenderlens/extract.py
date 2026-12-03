"""Rule-based extraction from EPADS-generated bidding documents.

Dates, reference numbers, fees and the structured tables are extracted deterministically:
exact, cheap, and testable. The language model (see llm_tasks.py) is reserved for
the free-text parts (explaining and classifying eligibility clauses, answering questions).
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

from . import validate
from .schemas import (CONFIRMED, CONDITIONAL, INFORMATIONAL, MANDATORY, MISSING, VERIFY,
                      Evidence, Finding, Flag)
from .sections import TenderView

WS = re.compile(r"\s+")


def squash(s: str) -> str:
    return WS.sub(" ", s).strip()


def make_ev(tv: TenderView, page: int, quote: str) -> Evidence:
    pg = tv.doc.page(page)
    q = squash(quote)
    return Evidence(doc=tv.doc.filename, page=page, label=pg.label, quote=q,
                    verified=validate.quote_is_verified(q, pg.text), ocr=pg.ocr)


def search_pages(tv: TenderView, pattern: str, pages: Iterable[tuple[int, str]] | None = None,
                 flags=re.I | re.S):
    """Yield (page, match) for matches that lie entirely inside one page."""
    rx = re.compile(pattern, flags)
    for idx, text in (pages if pages is not None else [(p.index, p.text) for p in tv.pages]):
        for m in rx.finditer(text):
            yield idx, m


def first(tv, pattern, pages=None, flags=re.I | re.S):
    for hit in search_pages(tv, pattern, pages, flags):
        return hit
    return None


def _finding(tv, key, title, value, page, quote, *, category="brief", req_type=INFORMATIONAL,
             meta=None, note="") -> Finding:
    ev = make_ev(tv, page, quote)
    status = CONFIRMED if ev.verified else VERIFY
    if ev.ocr and status == CONFIRMED:
        status, note = VERIFY, (note + " Read from a scanned page (OCR); verify.").strip()
    return Finding(key=key, title=title, value=squash(value), category=category, req_type=req_type,
                   status=status, evidence=[ev], note=note, meta=meta or {})


def _missing(key, title, why="", category="brief", req_type=INFORMATIONAL) -> Finding:
    return Finding(key=key, title=title, value="Not found in the provided documents",
                   category=category, req_type=req_type, status=MISSING, note=why)


# --------------------------------------------------------------------------------------------
# Brief
# --------------------------------------------------------------------------------------------
def extract_brief(tv: TenderView) -> tuple[list[Finding], list[Flag]]:
    out: list[Finding] = []
    flags: list[Flag] = []
    bds = tv.sec_pages("bds") or [(p.index, p.text) for p in tv.pages]
    notice = tv.sec_pages("notice")
    cover = [(tv.start, tv.doc.page(tv.start).text)]
    allp = [(p.index, p.text) for p in tv.pages]

    def add_first(key, title, pattern, pages, *, group=1, category="brief", req_type=INFORMATIONAL,
                  fmt=None, missing_why="", meta_fn=None):
        hit = first(tv, pattern, pages)
        if not hit:
            out.append(_missing(key, title, missing_why, category, req_type))
            return None
        page, m = hit
        val = m.group(group)
        val = fmt(val) if fmt else val
        if not val.strip():     # label present but the agency left the value empty
            f = _missing(key, title, "The label is present in the document but its value was left blank; "
                         "ask the procuring agency.", category, req_type)
            f.value = "Left blank in the document"
            f.evidence = [make_ev(tv, page, m.group(0))]
            out.append(f)
            return None
        meta = meta_fn(val) if meta_fn else None
        out.append(_finding(tv, key, title, val, page, m.group(0), category=category,
                            req_type=req_type, meta=meta))
        return out[-1]

    # Identity -----------------------------------------------------------------------------
    add_first("agency", "Procuring agency",
              r"Name of Procuring Agency\s*:\s*(.+?)\s*(?:The subject of procurement|Period for|Extension Period)",
              bds, fmt=squash)
    add_first("title", "Subject of procurement",
              r"The subject of procurement is\s*:\s*(.+?)\s*(?:Period for|Extension Period|Expected commencement|BDS Clause)",
              bds, fmt=squash)
    f = add_first("reference", "EPADS reference no.",
                  r"identification number of the Contract\s*:\s*(P\d{5,7})", bds)
    if not f:
        add_first("reference", "EPADS reference no.", r"reference of\s*[\"\u201c\u201d']?(P\d{5,7})", notice or allp)
        if out[-1].status != MISSING:
            out.pop(-2)  # drop the earlier "missing" placeholder
    add_first("kind", "Procurement type", r"\((Goods|Non-Consultancy Services|Consultancy Services|Works)\)",
              cover)
    add_first("method", "Procurement method",
              r"(Single Stage[\s-]+(?:One|Two)\s+Envelope|Two Stage[\s-]+(?:One|Two)\s+Envelope)",
              cover + notice, fmt=squash)
    add_first("technique", "Evaluation technique",
              r"Selection technique adopted will be\s*:\s*((?:Least Cost|Quality)[^\n]*)", bds, fmt=squash)

    # Dates & submission -------------------------------------------------------------------
    f = add_first("bid_deadline", "Bid submission deadline",
                  r"deadline for Bids? submission is\s*:\s*([A-Za-z]+day,?\s+[A-Za-z]+\s+\d{1,2},?\s+\d{4}\s+\d{1,2}:\d{2}\s*(?:AM|PM))",
                  bds, category="submission", req_type=MANDATORY,
                  meta_fn=lambda v: {"iso": (validate.parse_datetime(v).isoformat()
                                             if validate.parse_datetime(v) else None)})
    # opening: the Date/Time block that follows an "Opening" heading, else the last block in BDS
    blocks = list(search_pages(
        tv, r"Date\s*:\s*([A-Za-z]+day,?\s+[A-Za-z]+\s+\d{1,2},?\s+\d{4})\s*Time\s*:\s*(\d{1,2}:\d{2}\s*(?:AM|PM))", bds))
    if blocks:
        page, m = blocks[-1]
        val = f"{m.group(1)} {m.group(2)}"
        dt = validate.parse_datetime(val)
        out.append(_finding(tv, "bid_opening", "Bid opening", val, page, m.group(0), category="submission",
                            meta={"iso": dt.isoformat() if dt else None}))
    else:
        out.append(_missing("bid_opening", "Bid opening", category="submission"))
    add_first("clarification", "Last date to seek clarifications",
              r"Clarification Date\s*:\s*([A-Za-z]+day,?\s+[A-Za-z]+\s+\d{1,2},?\s+\d{4})", bds,
              category="submission")
    add_first("channel", "Submission channel",
              r"((?:Bids?|Proposals?)\s+shall be submitted online on EPADS(?:\s*v?\d+(?:\.\d+)?)?)", bds, category="submission",
              req_type=MANDATORY, fmt=squash)
    add_first("validity", "Bid validity",
              r"(?:Bid(?:s)?(?:/Bid)? Validity period shall be\s*:|Proposals? shall be valid until)\s*(\d+\s*Days?)", bds, category="financial",
              req_type=MANDATORY)
    add_first("delivery", "Expected commencement",
              r"Expected commencement date\s*:\s*([A-Za-z]+day,?\s+[A-Za-z]+\s+\d{1,2},?\s+\d{4})", bds)
    add_first("jv", "JV / consortium allowed",
              r"JV/Consortium or Association Allowed\s*:\s*(Yes|No)", bds)
    add_first("currency", "Bid currency", r"Currency of the Bids shall be\s*:\s*([A-Za-z]{3})", bds,
              category="financial")
    add_first("price_basis", "Price basis", r"The price shall be\s+([A-Za-z ]{3,25}?)\.", bds,
              category="financial")

    # Bid security ---------------------------------------------------------------------------
    f_form = add_first("bid_security_form", "Bid security instrument",
                       r"The Bid Security shall be in the form of\s*:[ \t]*(.*?)\s*(?=BDS Clause|ITB Number|[A-Z]\.\s+[A-Z]|\Z)",
                       bds, category="financial", req_type=MANDATORY, fmt=squash)
    add_first("bid_security_payee", "Bid security payable to",
              r"Instrument of Bid Security shall be in the Name of\s*:[ \t]*(.*?)\s*(?=The Bid Security shall|ITB Number|BDS Clause|\Z)",
              bds, category="financial", fmt=squash)
    out.append(_bid_security_amount(tv))
    decl = first(tv, r"(or all bids must be accompanied by bid securing\s+declaration[^.]*|or Bid Securing Declaration[^.]*)",
                 notice)
    if decl:
        page, m = decl
        out.append(_finding(tv, "bid_security_alt", "Bid securing declaration accepted instead?",
                            "Notice allows a Bid Securing Declaration as an alternative to a bid security",
                            page, m.group(0), category="financial", req_type=CONDITIONAL,
                            note="Check BDS/eligibility to confirm this applies to your lot."))

    # Contact ---------------------------------------------------------------------------------
    add_first("contact", "Procuring agency contact",
              r"(Phone\s*:\s*\+?[\d\- ()]{7,20}.*?Email\s*:\s*\S+@\S+|Email\s*:\s*\S+@\S+)", cover, fmt=squash)

    # Evaluation scoring (only where the document states it) -----------------------------------
    ev_pages = tv.sec_pages("evaluation")
    for key, title, pat in (("tech_marks", "Technical marks available", r"Technical Marks\s+(\d+)"),
                            ("passing_marks", "Technical passing marks", r"Passing Marks\s+(\d+)")):
        hit = first(tv, pat, ev_pages)
        if hit:
            out.append(_finding(tv, key, title, hit[1].group(1), hit[0], hit[1].group(0),
                                category="eligibility", req_type=MANDATORY if key == "passing_marks" else INFORMATIONAL))

    # Flags from the brief ----------------------------------------------------------------------
    cover_text = cover[0][1]
    m = re.search(r"CORRIGENDUM\s*#?\s*(\d+)\s*(CORR-[A-Z0-9-]+)?", cover_text, re.I)
    if m:
        flags.append(Flag("high", "corrigendum",
                          f"This is a corrigendum version (#{m.group(1)}"
                          f"{', ' + m.group(2) if m.group(2) else ''}). The corrigendum may change "
                          "dates or clauses; compare against the original notice before relying on this summary.",
                          [make_ev(tv, tv.start, m.group(0))]))
    return out, flags


def _bid_security_amount(tv: TenderView) -> Finding:
    pages = tv.sec_pages("items", "specs", "bds", "eligibility", "price")
    amounts = []
    for idx, text in pages:
        if not re.search(r"Bid\s*Security", text, re.I):
            continue
        for m in re.finditer(r"(\d[\d,]*(?:\.\d+)?)\s*PKR|(?:PKR|Rs\.?)\s*(\d[\d,]{3,})", text):
            amounts.append((idx, m))
    if not amounts:
        return _missing("bid_security_amount", "Bid security amount",
                        "The BDS says the amount is defined per item/lot elsewhere in the document; "
                        "no amount could be read from it.", "financial", MANDATORY)
    idx, m = amounts[0]
    vals = []
    for _, mm in amounts:
        v = (mm.group(1) or mm.group(2)).replace(",", "")
        if v not in vals:
            vals.append(v)
    shown = ", ".join(f"{int(float(v)):,} PKR" for v in vals[:6])
    if vals == ["0"]:
        shown = "0 PKR (the Items/Lots table sets no bid security amount)"
    elif len(vals) > 1:
        shown += " (per item/lot, see evidence)"
    f = _finding(tv, "bid_security_amount", "Bid security amount", shown,
                 idx, m.group(0), category="financial", req_type=MANDATORY)
    shown_vals = {vals[0]}
    for i2, mm in amounts[1:]:       # every amount listed in the value gets its own evidence
        v = (mm.group(1) or mm.group(2)).replace(",", "")
        if v in shown_vals or len(shown_vals) >= 6:
            continue
        shown_vals.add(v)
        f.evidence.append(make_ev(tv, i2, mm.group(0)))
    return f


# --------------------------------------------------------------------------------------------
# Registrations, eligibility rows, required documents
# --------------------------------------------------------------------------------------------
HEADER_RE = re.compile(r"^Eligibility Criteria\s+Document$", re.I)
ROW_END_RE = re.compile(r"^(.*?)\s*\b(Yes|No)$")


def parse_eligibility(tv: TenderView):
    """Return (registrations, rows). rows: [(text, doc_required, {page: quote_part})]."""
    pages = tv.sec_pages("eligibility")
    regs: list[tuple[str, int]] = []
    rows: list[dict] = []
    mode = "intro"
    cur: list[tuple[int, str]] = []

    def close(doc_flag):
        nonlocal cur
        if not cur:
            return
        by_page: dict[int, list[str]] = {}
        for pg, ln in cur:
            by_page.setdefault(pg, []).append(ln)
        text = squash(" ".join(ln for _, ln in cur))
        if text:
            rows.append({"text": text, "doc": doc_flag, "pages": {p: squash(" ".join(v)) for p, v in by_page.items()}})
        cur = []

    for pg, text in pages:
        for raw in text.split("\n"):
            ln = raw.strip()
            if not ln:
                continue
            low = ln.lower()
            if low == "eligibility criteria" or low.startswith("all active taxpayers") or \
               low.startswith("under the eligibility criteria specified"):
                continue
            if low.startswith("required registration"):
                mode = "regs"
                continue
            if HEADER_RE.match(ln):
                mode = "rows"
                continue
            if mode == "regs":
                regs.append((ln, pg))
                continue
            if mode == "intro":
                mode = "rows"   # no explicit header found; treat remaining lines as rows
            m = ROW_END_RE.match(ln)
            if m:
                if m.group(1):
                    cur.append((pg, m.group(1)))
                close(m.group(2) == "Yes")
            else:
                cur.append((pg, ln))
    if cur:
        close(None)
    return regs, rows


TOPICS = [
    ("blacklisting / litigation", r"black ?listed|blacklist|litigation|debarr?ed"),
    ("origin / country restrictions", r"\b(india|israel)\b"),
    ("manufacturer authorization", r"authori[sz]ation|\bOEM\b|sole agent|exclusive agent"),
    ("tax registration", r"\bNTN\b|\bGST|sales tax|income tax|active taxpayer|\bATL\b|\bFBR\b"),
    ("professional / regulatory registration", r"\bPEC\b|\bDRAP\b|\bSECP\b|\bPRA\b|\bPSQCA\b|registration|licen[sc]e|enlist"),
    ("experience", r"experience|similar (work|project|supply)|previous (supply|work)|past performance|completed"),
    ("financial capacity", r"turnover|annual (sales|revenue)|bank statement|financial|balance sheet|net worth|account maintenance"),
    ("local presence", r"\boffice\b|branch|service cent|support office|workshop|warehouse"),
    ("technical / quality certification", r"\bISO\b|certificat|warranty|after[- ]sales|datasheet|catalog"),
    ("company documents", r"legal name|ownership|CNIC|specimen|company profile|directors?|partners?|proprietor"),
    ("submission rules", r"bid bond|uploaded|stamp|sign|upload|submit|physical"),
]
MANDATORY_RE = re.compile(r"\b(must|shall|required|requires?|at least|minimum|never|not be|no business|will submit|will provide|should have|has to)\b", re.I)
CONDITIONAL_RE = re.compile(r"\b(if applicable|where applicable|as applicable|if any|\(if|in case of|in case the|wherever|unless)\b", re.I)
OPTIONAL_RE = re.compile(r"\b(preferably|optional|may be|desirable|nice to have)\b", re.I)


def classify(text: str) -> tuple[str, str]:
    topic = "general"
    for name, rx in TOPICS:
        if re.search(rx, text, re.I):
            topic = name
            break
    if OPTIONAL_RE.search(text):
        rt = INFORMATIONAL
    elif CONDITIONAL_RE.search(text):
        rt = CONDITIONAL
    elif MANDATORY_RE.search(text) or True:
        rt = MANDATORY        # eligibility criteria are binding unless worded otherwise
    return topic, rt


_SUB_RE = re.compile(r"(?:(?<=\s)|^)(\d{1,2})\s*[.)]\s+(?=[A-Z(])")


def split_numbered(text: str) -> list[str]:
    """Split '1. foo 2. bar 3. baz' into atomic clauses (only if numbered 1,2,3.. in order)."""
    ms = list(_SUB_RE.finditer(text))
    if len(ms) < 2 or [int(m.group(1)) for m in ms][:2] != [1, 2]:
        return [text]
    parts = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        parts.append(text[m.end():end].strip())
    pre = text[:ms[0].start()].strip()
    return ([pre] if len(pre) > 25 else []) + parts


def extract_eligibility(tv: TenderView) -> tuple[list[Finding], list[Flag]]:
    regs, rows = parse_eligibility(tv)
    out: list[Finding] = []
    flags: list[Flag] = []
    if not tv.sections.get("eligibility"):
        return [_missing("eligibility", "Eligibility criteria",
                         "No 'Eligibility Criteria' section was found.", "eligibility", MANDATORY)], flags
    for i, (name, pg) in enumerate(regs, 1):
        out.append(_finding(tv, f"reg_{i}", f"Required registration: {name}", name, pg, name,
                            category="registration", req_type=MANDATORY))
    n = 0
    for row in rows:
        clauses = split_numbered(row["text"])
        page_items = list(row["pages"].items())
        for clause in clauses:
            n += 1
            topic, rt = classify(clause)
            # evidence: the page(s) the row appears on; choose the page whose text contains the clause
            ev = None
            for pg, _ in page_items:
                cand = make_ev(tv, pg, clause)
                if cand.verified:
                    ev = cand
                    break
            if ev is None:   # clause straddles pages: cite the first page with the row's own quote
                pg, part = page_items[0]
                ev = make_ev(tv, pg, part)
            note = ""
            if row["doc"] is True:
                note = "Supporting document must be attached."
            elif row["doc"] is None:
                note = "Row end not found (document column missing); check the original."
            status = CONFIRMED if ev.verified else VERIFY
            if ev.ocr:
                status = VERIFY
                note = (note + " Read via OCR.").strip()
            f = Finding(key=f"elig_{n}", title=f"Eligibility: {topic}", value=clause,
                        category="eligibility", req_type=rt, status=status, evidence=[ev], note=note,
                        meta={"topic": topic, "document_required": row["doc"]})
            ph = validate.find_placeholders(clause)
            if ph:
                f.status = VERIFY
                f.note = (f.note + " Contains an unfilled template placeholder.").strip()
            out.append(f)
    if not rows:
        sec_pages = tv.sec_pages("eligibility")
        scanned = any(tv.doc.page(pg).image_page for pg, _ in sec_pages)
        if scanned:
            out.append(_missing("eligibility_rows", "Eligibility criteria table",
                                "The eligibility section contains scanned pages that were not read.",
                                "eligibility", MANDATORY))
        else:
            pg, text = sec_pages[0]
            out.append(_finding(tv, "eligibility_none", "Additional eligibility criteria",
                                "None stated: the section lists only the required registrations above",
                                pg, "Required Registration", category="eligibility",
                                note="Not the same as 'no requirements': general terms in the Instructions "
                                     "to Bidders and the Bid Data Sheet still apply."))
    return out, flags


_DOC_LIST_RE = re.compile(r"List of documents required along with the bid\s*:?", re.I)


def extract_required_documents(tv: TenderView) -> list[Finding]:
    """The numbered list of documents the BDS says must accompany the bid (if present)."""
    pages = tv.sec_pages("bds")
    lines: list[tuple[int, str]] = []
    on = False
    for pg, text in pages:
        for raw in text.split("\n"):
            ln = raw.strip()
            if not on:
                if _DOC_LIST_RE.search(ln):
                    on = True
                continue
            if re.match(r"^(BDS Clause Number|ITB Number|[A-F]\.\s)", ln):
                on = False
                break
            if ln:
                lines.append((pg, ln))
        if not on and lines:
            break
    items: list[dict] = []
    for pg, ln in lines:
        m = re.match(r"^(\d{1,2})[.)]\s+(.*)", ln)
        if m:
            items.append({"parts": [(pg, m.group(2))]})
        elif items:
            items[-1]["parts"].append((pg, ln))
    out = []
    for i, it in enumerate(items, 1):
        pg0 = it["parts"][0][0]
        quote = squash(" ".join(t for p, t in it["parts"] if p == pg0))
        full = squash(" ".join(t for _, t in it["parts"]))
        topic, rt = classify(full)
        out.append(_finding(tv, f"doc_{i}", "Document to submit with bid", full, pg0, quote,
                            category="document", req_type=MANDATORY, meta={"topic": topic}))
    return out


def find_placeholder_flags(tv: TenderView) -> list[Flag]:
    """Unfilled template slots in the sections a bidder relies on."""
    out: list[Flag] = []
    pages = tv.sec_pages("bds", "eligibility", "notice")
    hits = []
    for pg, text in pages:
        for ph in validate.find_placeholders(text):
            hits.append((pg, ph))
    if hits:
        shown = "; ".join(f"p.{pg}: {ph}" for pg, ph in hits[:4])
        out.append(Flag("medium", "placeholder",
                        f"{len(hits)} unfilled template placeholder(s) in the bid data sheet / eligibility "
                        f"sections (e.g. {shown}). The procuring agency did not specify these items; "
                        "ask for clarification before assuming anything.",
                        [make_ev(tv, hits[0][0], hits[0][1])]))
    return out

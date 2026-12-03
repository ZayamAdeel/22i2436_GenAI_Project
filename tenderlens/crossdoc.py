"""D02 (advertisement) and D03 (PPRA invoice) handling, plus cross-document consistency checks.

D01 is the primary document. D02/D03 are supplementary: they never override D01, they are
used to (a) add facts D01 lacks (invoice addresses, bank details) and (b) detect conflicts.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime

from . import validate
from .extract import make_ev, squash
from .parsing import ParsedDoc
from .schemas import CONFIRMED, INFORMATIONAL, MISSING, VERIFY, DocInfo, Evidence, Finding, Flag
from .sections import TenderView

P_RE = re.compile(r"\bP\d{5,7}\b")


def file_sha(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def classify_docs(d01: ParsedDoc | None, d02: ParsedDoc | None, d03: ParsedDoc | None,
                  d01_path: str | None = None, d02_path: str | None = None) -> list[DocInfo]:
    """Assign roles and flag a D02 that is just a copy of D01 (common in this dataset)."""
    infos: list[DocInfo] = []
    if d01:
        infos.append(DocInfo(d01.filename, "D01", "tender_document", d01.n_pages))
    if d02:
        dup = False
        if d01 and d01_path and d02_path and file_sha(d01_path) == file_sha(d02_path):
            dup = True
        elif d01 and d02.n_pages == d01.n_pages and d02.n_pages > 10 and \
                validate.normalize(d02.full_text[:3000]) == validate.normalize(d01.full_text[:3000]):
            dup = True
        if dup:
            infos.append(DocInfo(d02.filename, "D02", "duplicate_of_D01", d02.n_pages, used=False,
                                 note="Identical to the D01 tender document, so it is not an advertisement. "
                                      "Ignored for extraction; the advertisement deadline cross-check was skipped."))
        else:
            infos.append(DocInfo(d02.filename, "D02", "advertisement", d02.n_pages))
    if d03:
        infos.append(DocInfo(d03.filename, "D03", "invoice", d03.n_pages))
    return infos


# --------------------------------------------------------------------------------------------
# D02: advertisement
# --------------------------------------------------------------------------------------------
_MONTHS = "jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"
AD_DT_PATTERNS = [
    # 07-12-2026 @ 1000 Hrs.   |   07-12-2026 at 11:00 AM   (day-first, Pakistani convention)
    re.compile(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})\s*(?:\(\w+\))?\s*(?:@|at|,|-)?\s*"
               r"(\d{1,2}:\d{2}\s*[AaPp][Mm]|\d{3,4}\s*(?:hrs?|HRS)\.?)", re.I),
    # 17-December-2026 (Thursday) 1030 HRS   |   17 December 2026 at 10:30 AM
    re.compile(r"(\d{1,2})[-\s]((?:%s)[a-z]*)[-\s,]+(\d{4})\s*(?:\(\w+\))?\s*(?:@|at|,|-)?\s*"
               r"(\d{1,2}:\d{2}\s*[AaPp][Mm]|\d{3,4}\s*(?:hrs?|HRS)\.?)" % _MONTHS, re.I),
]


def _to_dt(d: str, mo: str, y: str, tm: str) -> datetime | None:
    tm = tm.strip().lower().rstrip(".")
    if re.fullmatch(r"\d{3,4}\s*hrs?", tm):
        hhmm = re.sub(r"\D", "", tm).zfill(4)
        tm = f"{hhmm[:2]}:{hhmm[2:]}"
    try:
        if mo.isdigit():
            from dateutil import parser as dp
            return dp.parse(f"{int(y)}-{int(mo):02d}-{int(d):02d} {tm}")
        from dateutil import parser as dp
        return dp.parse(f"{d} {mo} {y} {tm}")
    except (ValueError, OverflowError):
        return None


def ad_datetimes(text: str) -> list[tuple[int, datetime, str]]:
    """[(position, datetime, matched_text)] for every date+time in an advertisement."""
    found = []
    for rx in AD_DT_PATTERNS:
        for m in rx.finditer(text):
            dt = _to_dt(*m.groups())
            if dt:
                found.append((m.start(), dt, m.group(0)))
    found.sort()
    return found


def check_advertisement(tv: TenderView, ad: ParsedDoc, brief: list[Finding]) -> tuple[list[Finding], list[Flag]]:
    findings: list[Finding] = []
    flags: list[Flag] = []
    by = {f.key: f for f in brief}
    ref = by.get("reference").value if by.get("reference") and by["reference"].status != MISSING else None
    d_deadline = _iso(by.get("bid_deadline"))
    d_open = _iso(by.get("bid_opening"))

    if all(p.low_text for p in ad.pages):
        flags.append(Flag("low", "ad_unreadable",
                          f"{ad.filename} is an image with no readable text (install Tesseract to enable OCR), "
                          "so the advertisement could not be cross-checked against the tender document."))
        return findings, flags

    for page in ad.pages:
        text = page.text
        segs = []
        if ref and ref in text:
            pos = text.index(ref)
            nxt = [m.start() for m in P_RE.finditer(text) if m.start() > pos + len(ref) and m.group(0) != ref]
            end = min(nxt) if nxt else min(len(text), pos + 700)
            segs.append((text[pos:end], True))
        segs.append((text, False))
        for seg, by_ref in segs:
            cands = ad_datetimes(seg)
            if not cands:
                continue
            cand_dts = [c[1] for c in cands]
            # Anchor on D01: if its deadline appears in the ad, that candidate is the ad's deadline
            # (ads also list pre-bid meetings etc., so "first date = deadline" is unreliable).
            if d_deadline and d_deadline in cand_dts:
                i = cand_dts.index(d_deadline)
                agrees = True
            else:
                i, agrees = 0, False
            ad_dead = cands[i]
            ad_open = cands[i + 1] if i + 1 < len(cands) else None
            quote = squash(ad_dead[2])
            ev = Evidence(ad.filename, page.index, page.label, quote, validate.quote_is_verified(quote, text), page.ocr)
            findings.append(Finding("ad_deadline", "Submission deadline per advertisement (D02)",
                                    ad_dead[1].strftime("%A, %d %B %Y %H:%M"), "submission", INFORMATIONAL,
                                    VERIFY if page.ocr else CONFIRMED, [ev], source="rule",
                                    note=("Matches D01." if agrees else "From the advertisement; D01 is authoritative."),
                                    meta={"iso": ad_dead[1].isoformat(), "matched_by_reference": by_ref,
                                          "agrees_with_d01": agrees}))
            if d_deadline and not agrees:
                sev = "high" if by_ref else "medium"
                flags.append(Flag(sev, "conflicting_dates",
                                  f"Submission deadline differs: D01 says {d_deadline:%d %b %Y %H:%M}, the "
                                  f"advertisement (D02) says {ad_dead[1]:%d %b %Y %H:%M}"
                                  + ("" if by_ref else " (this advertisement may cover other tenders; "
                                     "its reference number was not matched)")
                                  + ". Confirm with the procuring agency; check for a corrigendum.",
                                  [by["bid_deadline"].evidence[0], ev]))
            elif agrees and ad_open and d_open and ad_open[1] != d_open and d_open not in cand_dts:
                flags.append(Flag("medium", "conflicting_dates",
                                  f"Bid opening differs: D01 says {d_open:%d %b %Y %H:%M}, the advertisement "
                                  f"says {ad_open[1]:%d %b %Y %H:%M}.",
                                  [by["bid_opening"].evidence[0]]))
            return findings, flags   # first page/segment with dates decides
    if not ad_datetimes(" ".join(p.text for p in ad.pages)):
        flags.append(Flag("low", "ad_no_dates",
                          f"No submission date/time could be read from {ad.filename}, so it was not "
                          "cross-checked against the tender document."))
    if ref and not any(ref in p.text for p in ad.pages):
        flags.append(Flag("low", "ad_reference",
                          f"The advertisement (D02) does not mention this tender's reference number ({ref}); "
                          "it may cover other tenders.", []))
    return findings, flags


def _iso(f: Finding | None) -> datetime | None:
    if not f or f.status == MISSING:
        return None
    iso = f.meta.get("iso")
    return datetime.fromisoformat(iso) if iso else None


# --------------------------------------------------------------------------------------------
# D03: PPRA invoice
# --------------------------------------------------------------------------------------------
def analyze_invoice(tv: TenderView, inv: ParsedDoc, brief: list[Finding]) -> tuple[list[Finding], list[Flag]]:
    findings: list[Finding] = []
    flags: list[Flag] = []
    text = "\n".join(p.text for p in inv.pages)

    def pg_of(snippet: str) -> int:
        for p in inv.pages:
            if snippet in p.text:
                return p.index
        return 1

    def ev(quote: str) -> Evidence:
        q = squash(quote)
        pg = inv.page(pg_of(quote.split("\n")[0]))
        return Evidence(inv.filename, pg.index, pg.label, q, validate.quote_is_verified(q, pg.text), pg.ocr)

    def add(key, title, value, quote, note="", cat="supplementary"):
        findings.append(Finding(key, title, squash(value), cat, INFORMATIONAL, CONFIRMED, [ev(quote)],
                                note=note))

    # agency block: after "Date: ..." up to "REFERENCE"
    m = re.search(r"Date:\s*[A-Za-z]{3,9}\s+\d{1,2},\s*\d{4}\s*\n(.+?)\nREFERENCE", text, re.S)
    if m:
        add("inv_agency", "Procuring agency address (from invoice)", m.group(1), m.group(1),
            "Taken from the PPRA invoice header; confirm against the tender document.")
    m = re.search(r"Invoice No:\s*(\S+)", text)
    if m:
        add("inv_no", "PPRA invoice number", m.group(1), m.group(0))
    m = re.search(r"Postal Address:\s*\n(.+?)(?:\nPPRA's Bank Details|\Z)", text, re.S)
    if m:
        add("inv_postal", "PPRA postal address (tender-fee correspondence)", m.group(1), m.group(1),
            "This is PPRA's address for the tender-fee invoice, NOT the procuring agency's bid-submission address.")
    m = re.search(r"PPRA's Bank Details:\s*\n(.+?)(?:\n\s*\nPPRA's AGPR|\nPPRA's AGPR|\Z)", text, re.S)
    if m:
        add("inv_bank", "PPRA bank details (tender-fee payment)", m.group(1), m.group(1),
            "Account for paying the PPRA tender fee, NOT for bid security (which goes to the procuring agency).")

    # reference consistency: invoice reference must match D01's P-number
    by = {f.key: f for f in brief}
    ref = by.get("reference")
    inv_refs = set(P_RE.findall(text))
    if ref and ref.status != MISSING and inv_refs and ref.value not in inv_refs:
        flags.append(Flag("high", "invoice_mismatch",
                          f"The invoice (D03) refers to {', '.join(sorted(inv_refs))}, but the tender document "
                          f"is {ref.value}. The invoice may belong to a different tender.",
                          [ref.evidence[0], ev(next(iter(inv_refs)))]))
    return findings, flags

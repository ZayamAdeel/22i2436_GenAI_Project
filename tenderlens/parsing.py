"""PDF parsing: per-page text with PDF page index AND printed page label.

EPADS documents carry a footer such as "Page 31 of 69" that differs from the PDF
page index (cover + table of contents are unnumbered), so we record both.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import pypdfium2 as pdfium

from . import config

PARSER_VERSION = 3   # bump when parsing output changes (invalidates the on-disk cache)
PAGE_LABEL_RE = re.compile(r"Page\s+(\d+)\s+of\s+(\d+)", re.I)
FOOTER_LINE_RE = re.compile(
    r"\n?e-Pak Acquisition and Disposal System \(EPADS\) generated document[^\n]*")
DOC_ID_RE = re.compile(r"(T\d{3})-?(D0[1-3])", re.I)


@dataclass
class Page:
    index: int                     # 1-based PDF page index (what a PDF viewer shows)
    text: str
    label: int | None = None       # printed page number, if a footer was found
    label_total: int | None = None
    ocr: bool = False
    low_text: bool = False         # still (almost) empty after optional OCR
    image_page: bool = False       # low text AND a page-sized image => probably a scan/drawing


@dataclass
class ParsedDoc:
    path: str
    filename: str
    pages: list[Page] = field(default_factory=list)
    tender_id: str | None = None   # e.g. T001
    doc_code: str | None = None    # D01 / D02 / D03
    warnings: list[str] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)

    @property
    def n_pages(self) -> int:
        return len(self.pages)

    def page(self, idx: int) -> Page:
        return self.pages[idx - 1]

    def label_for(self, idx: int) -> str:
        p = self.pages[idx - 1]
        return f"PDF p.{p.index}" + (f" (printed p.{p.label})" if p.label else "")


def clean_page_text(raw: str) -> tuple[str, int | None, int | None]:
    """Normalise line endings, strip the EPADS footer, return (text, label, total)."""
    t = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    # PDFs emit odd glyphs for hyphens at line breaks (U+FFFE, soft hyphen) and stray control characters.
    t = t.replace("\ufffe", "-").replace("\uffff", "-").replace("\u00ad", "-").replace("\ufffd", "")
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", t)
    label = total = None
    # Only the EPADS footer line counts: attached sub-documents carry their own "Page 1 of 4" numbering.
    fm = FOOTER_LINE_RE.search(t)
    if fm:
        m = PAGE_LABEL_RE.search(fm.group(0))
        if m:
            label, total = int(m.group(1)), int(m.group(2))
    t = FOOTER_LINE_RE.sub("", t)
    t = re.sub(r"[ \t]+\n", "\n", t)
    return t.strip(), label, total


def _ocr_page(pdf_page) -> str:
    try:
        import pytesseract  # optional dependency
    except ImportError:
        return ""
    try:
        img = pdf_page.render(scale=config.OCR_DPI / 72).to_pil()
        return pytesseract.image_to_string(img)
    except Exception:  # tesseract binary missing, etc.
        return ""


def _ink_pct(pdf_page) -> float:
    """Percent of dark pixels in the page body (header/footer bands excluded).

    Blank and section-divider pages score < 0.5; scanned forms score >= ~1.
    Used only on pages that have no text layer, so the cost is small.
    """
    import numpy as np
    img = pdf_page.render(scale=0.6).to_pil().convert("L")
    a = np.asarray(img)
    h = a.shape[0]
    a = a[int(h * 0.05):int(h * 0.93)]
    return float((a < 140).mean()) * 100.0


def parse_pdf(path: str, ocr: bool | None = None) -> ParsedDoc:
    ocr = config.OCR_ENABLED if ocr is None else ocr
    fn = os.path.basename(path)
    m = DOC_ID_RE.search(fn)
    doc = ParsedDoc(path=path, filename=fn,
                    tender_id=m.group(1).upper() if m else None,
                    doc_code=m.group(2).upper() if m else None)
    pdf = pdfium.PdfDocument(path)
    n_ocr = 0
    for i in range(len(pdf)):
        pg = pdf[i]
        text, label, total = clean_page_text(pg.get_textpage().get_text_range())
        low = len(text) < config.LOW_TEXT_CHARS
        scan = used_ocr = False
        if low:
            scan = _ink_pct(pg) >= config.SCAN_INK_PCT       # real content, no text layer
            if scan and ocr:
                o = _ocr_page(pg)
                if len(o.strip()) >= config.LOW_TEXT_CHARS:
                    text, l2, t2 = clean_page_text(o)
                    label, total = label or l2, total or t2
                    used_ocr, scan, low = True, False, False
                    n_ocr += 1
        doc.pages.append(Page(index=i + 1, text=text, label=label, label_total=total,
                              ocr=used_ocr, low_text=low, image_page=scan))
    pdf.close()
    if n_ocr:
        doc.warnings.append(f"{n_ocr} scanned page(s) were read with OCR; OCR text can contain "
                            "errors, so verify against the original.")
    scans = [p.index for p in doc.pages if p.image_page]
    if scans:
        shown = ", ".join(map(str, scans[:10])) + (" ..." if len(scans) > 10 else "")
        doc.warnings.append(f"{len(scans)} page(s) are scanned images with no readable text "
                            f"(PDF p. {shown}). Their content was NOT analysed; check them manually"
                            " (install Tesseract to enable OCR).")
    return doc


def page_label_gaps(doc: ParsedDoc, start: int = 1, end: int | None = None) -> list[str]:
    """Detect broken printed page numbering (possible missing pages) from the EPADS footers.

    `start`/`end` restrict the check to one tender inside a bundled PDF. Pages without an EPADS
    footer (appended attachments) are ignored.
    """
    pages = doc.pages[start - 1:end]
    labels = [(p.index, p.label) for p in pages if p.label]
    msgs: list[str] = []
    if not labels:
        return msgs
    totals = {p.label_total for p in pages if p.label_total}
    outliers: set[int] = set()
    if len(totals) > 1:
        from collections import Counter
        main = Counter(p.label_total for p in pages if p.label_total).most_common(1)[0][0]
        odd = [p for p in pages if p.label_total and p.label_total != main]
        outliers = {p.index for p in odd}
        shown = "; ".join(f"PDF p.{p.index} says 'Page {p.label} of {p.label_total}'" for p in odd[:4])
        msgs.append(f"The document is numbered out of {main} pages, but {shown}. "
                    "These look like pages from a different document.")
    for (i1, l1), (i2, l2) in zip(labels, labels[1:]):
        if i1 in outliers or i2 in outliers:
            continue          # already reported as foreign pages
        if l2 - l1 != i2 - i1:
            msgs.append(f"Printed page numbers go from {l1} (PDF p.{i1}) to {l2} (PDF p.{i2}); "
                        f"expected {l1 + (i2 - i1)}.")
    if totals and len(totals) == 1:
        t = next(iter(totals))
        last = labels[-1][1]
        if last < t:
            msgs.append(f"Footer says {t} pages but the last numbered page is {last}; the file may be truncated.")
    return msgs

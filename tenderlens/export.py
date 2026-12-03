"""Exports: checklist (CSV/XLSX), brief (Markdown), full analysis (JSON)."""
from __future__ import annotations

import csv
import io
import json

from .pipeline import TenderResult, brief_summary
from .schemas import Analysis, Finding

CHECK_COLS = ["#", "Group", "Item", "Type", "Status", "Source (page)", "Source quote", "Note", "Done", "My notes"]


def _row(i: int, f: Finding, done: str = "", notes: str = "") -> list:
    ev = f.evidence[0] if f.evidence else None
    return [i, f.category, f.title,
            f.req_type, f.status, ev.cite() if ev else "", ev.quote if ev else "", f.note, done, notes]


def checklist_rows(a: Analysis, edits: dict | None = None) -> list[list]:
    """edits: {checklist key: {"Done": bool, "My notes": str}} captured from the UI."""
    edits = edits or {}
    rows = []
    for i, f in enumerate(a.checklist, 1):
        e = edits.get(f.key, {})
        rows.append(_row(i, f, "yes" if e.get("Done") else "", e.get("My notes", "")))
    return rows


def checklist_csv(a: Analysis, edits: dict | None = None) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(CHECK_COLS)
    w.writerows(checklist_rows(a, edits))
    return buf.getvalue()


def brief_markdown(a: Analysis) -> str:
    L = [f"# Tender brief: {a.tender_id}", "", brief_summary(a), ""]
    L.append("> TenderLens is an assistant for document understanding. It is not legal advice and does not decide "
             "eligibility. Verify every item against the original tender before bidding.")
    L += ["", "## Key facts", ""]
    for f in a.brief:
        ev = f.evidence[0].cite() if f.evidence else "n/a"
        L.append(f"- **{f.title}:** {f.value}  \n  _{f.status}; source: {ev}_" + (f"  \n  {f.note}" if f.note else ""))
    L += ["", "## Risks and ambiguities", ""]
    L += [f"- **[{x.severity}] {x.kind}:** {x.message}" for x in a.flags] or ["- None detected."]
    L += ["", "## Documents analysed", ""]
    L += [f"- {d.filename}: {d.role}" + (f" ({d.note})" if d.note else "") for d in a.docs]
    return "\n".join(L)


def analysis_json(a: Analysis) -> str:
    return json.dumps(a.to_dict(), indent=2, ensure_ascii=False, default=str)


def checklist_xlsx_bytes(a: Analysis, edits: dict | None = None) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = "Checklist"
    ws.append(CHECK_COLS)
    for r in checklist_rows(a, edits):
        ws.append(r)
    fills = {"confirmed": "E2F0D9", "missing information": "FCE4D6", "needs manual verification": "FFF2CC"}
    for c in ws[1]:
        c.font = Font(bold=True)
    for row in ws.iter_rows(min_row=2):
        row[4].fill = PatternFill("solid", fgColor=fills.get(row[4].value, "FFFFFF"))
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for col, w in zip("ABCDEFGHIJ", (5, 20, 60, 13, 24, 30, 70, 40, 7, 30)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"
    ws2 = wb.create_sheet("Key facts")
    ws2.append(["Field", "Value", "Status", "Source (page)", "Source quote", "Note"])
    for f in a.brief:
        ev = f.evidence[0] if f.evidence else None
        ws2.append([f.title, f.value, f.status, ev.cite() if ev else "", ev.quote if ev else "", f.note])
    ws3 = wb.create_sheet("Risks")
    ws3.append(["Severity", "Type", "Message", "Evidence"])
    for x in a.flags:
        ws3.append([x.severity, x.kind, x.message, "; ".join(e.cite() for e in x.evidence)])
    for ws_ in (ws2, ws3):
        for c in ws_[1]:
            c.font = Font(bold=True)
        for row in ws_.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        for col, w in zip("ABCDEF", (28, 50, 22, 32, 60, 40)):
            ws_.column_dimensions[col].width = w
    bio = io.BytesIO()
    wb.save(bio)
    return bio.getvalue()

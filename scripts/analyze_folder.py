#!/usr/bin/env python3
"""Analyse every tender in a folder laid out like:  Tenders/<Category>/<Txxx>/<Txxx>-D01.pdf (+ D02, D03).

Usage:  python scripts/analyze_folder.py Tenders --out outputs [--ocr] [--llm]
Writes per-tender JSON / XLSX / Markdown plus a one-row-per-tender summary.csv.
"""
import argparse
import csv
import glob
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tenderlens import export, pipeline  # noqa: E402
from tenderlens.llm import OllamaLLM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--ocr", action="store_true", help="OCR scanned pages (needs Tesseract; slow)")
    ap.add_argument("--llm", action="store_true", help="plain-language rewrite via local Ollama model")
    ap.add_argument("--today", help="override today's date, YYYY-MM-DD (for reproducible runs)")
    a = ap.parse_args()
    today = datetime.fromisoformat(a.today) if a.today else None
    llm = None
    if a.llm:
        llm = OllamaLLM()
        ok, msg = llm.status()
        print(msg)
        if not ok:
            sys.exit(1)
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(a.out, ".cache")
    rows = []
    for d01 in sorted(glob.glob(os.path.join(a.folder, "**", "*-D01.pdf"), recursive=True)):
        base = d01[:-len("D01.pdf")]
        d02, d03 = base + "D02.pdf", base + "D03.pdf"
        d02 = d02 if os.path.exists(d02) else None
        d03 = d03 if os.path.exists(d03) else None
        try:
            results = pipeline.analyze_files(d01, d02, d03, llm=llm, ocr=a.ocr, today=today, cache_dir=cache)
        except Exception as e:  # keep going; report at the end
            print(f"FAILED {d01}: {e}")
            rows.append({"tender": os.path.basename(d01), "error": str(e)})
            continue
        for r in results:
            an = r.analysis
            name = an.tender_id.replace("#", "_")
            with open(os.path.join(a.out, f"{name}.json"), "w") as fh:
                fh.write(export.analysis_json(an))
            with open(os.path.join(a.out, f"{name}.md"), "w") as fh:
                fh.write(export.brief_markdown(an))
            with open(os.path.join(a.out, f"{name}_checklist.xlsx"), "wb") as fh:
                fh.write(export.checklist_xlsx_bytes(an))
            by = {f.key: f for f in an.brief}
            rows.append({
                "tender": an.tender_id,
                "reference": by["reference"].value if "reference" in by else "",
                "deadline": by["bid_deadline"].value if "bid_deadline" in by else "",
                "checklist_items": len(an.checklist),
                "missing": sum(f.status == "missing information" for f in an.brief + an.requirements),
                "needs_verification": sum(f.status == "needs manual verification" for f in an.brief + an.requirements),
                "flags_high": sum(f.severity == "high" for f in an.flags),
                "flags_medium": sum(f.severity == "medium" for f in an.flags),
                "d02": next((d.role for d in an.docs if d.code == "D02"), ""),
                "error": "",
            })
            print(f"{an.tender_id}: {len(an.checklist)} checklist items, {len(an.flags)} flags")
    if rows:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        with open(os.path.join(a.out, "summary.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print("Wrote", os.path.join(a.out, "summary.csv"))


if __name__ == "__main__":
    main()

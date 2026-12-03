#!/usr/bin/env python3
"""Pre-draft candidate annotations FROM THE SYSTEM'S OWN OUTPUT so a human can correct them faster.

IMPORTANT: these drafts are not ground truth. Scoring the system against its own unreviewed output
measures nothing. Open each file, check every value against the PDF, fix/add/delete, then set
"verified": true. run_eval.py refuses to score drafts with verified=false.
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tenderlens import pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder"); ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "annotations"))
    ap.add_argument("--only", nargs="*", help="tender ids, e.g. T001 T012 T025")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for d01 in sorted(glob.glob(os.path.join(a.folder, "**", "*-D01.pdf"), recursive=True)):
        tid = os.path.basename(d01)[:4]
        if a.only and tid not in a.only:
            continue
        for r in pipeline.analyze_files(d01, ocr=False):
            an = r.analysis
            by = {f.key: f for f in an.brief}
            fields = {k: ("" if by[k].status == "missing information" else (by[k].meta.get("iso") or by[k].value))
                      for k in ("reference", "agency", "bid_deadline", "bid_opening", "validity", "bid_security_amount",
                                "bid_security_form", "clarification", "jv", "currency") if k in by}
            doc = {"_instructions": "DRAFT. Verify every value against the PDF, correct it, add anything missed "
                                    "(especially clauses the system did not find), then set verified=true.",
                   "tender": an.tender_id, "verified": False, "annotator": "",
                   "fields": fields,
                   "registrations": [f.value for f in an.requirements if f.category == "registration"],
                   "eligibility": [f.meta.get("original") or f.value for f in an.requirements if f.key.startswith("elig_")],
                   "required_documents": [f.value for f in an.requirements if f.category == "document"],
                   "qa": [{"question": "What is the bid validity period?", "answerable": True,
                           "answer_contains": fields.get("validity", ""), "page": by["validity"].evidence[0].page
                           if "validity" in by and by["validity"].evidence else None},
                          {"question": "What is the penalty if the supplier is bankrupt in 1990?", "answerable": False}]}
            p = os.path.join(a.out, an.tender_id.replace("#", "_") + ".json")
            json.dump(doc, open(p, "w"), indent=2, ensure_ascii=False)
            print("drafted", p)


if __name__ == "__main__":
    main()

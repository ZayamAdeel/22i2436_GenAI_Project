#!/usr/bin/env python3
"""Score TenderLens against verified annotations.

  python eval/run_eval.py Tenders [--llm] [--ocr] [--allow-unverified]
Annotation files: eval/annotations/<tender>.json (see draft_annotations.py for the format).
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from tenderlens import pipeline  # noqa: E402
from tenderlens.llm import OllamaLLM  # noqa: E402
import metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--annotations", default=os.path.join(os.path.dirname(__file__), "annotations"))
    ap.add_argument("--llm", action="store_true"); ap.add_argument("--ocr", action="store_true")
    ap.add_argument("--allow-unverified", action="store_true", help="smoke-test only; numbers are NOT meaningful")
    ap.add_argument("--time-study", help="CSV of the user time study to summarise")
    a = ap.parse_args()
    llm = None
    if a.llm:
        llm = OllamaLLM(); ok, msg = llm.status(); print(msg)
        if not ok: sys.exit(1)
    paths = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(a.folder, "**", "*.pdf"), recursive=True)}
    agg = {"registrations": metrics.PRF(), "eligibility": metrics.PRF(), "required_documents": metrics.PRF()}
    field_ok = {}; cov = []; g_ok = g_tot = 0; qa_tot = {}
    used = 0
    for f in sorted(glob.glob(os.path.join(a.annotations, "*.json"))):
        gold = json.load(open(f))
        if not gold.get("verified") and not a.allow_unverified:
            print(f"SKIP {os.path.basename(f)}: not verified"); continue
        tid = gold["tender"]; base = tid.split("#")[0].split("_")[0]
        idx = int(tid.split("#")[1]) - 1 if "#" in tid else 0
        results = pipeline.analyze_files(paths[base + "-D01"], paths.get(base + "-D02"), paths.get(base + "-D03"),
                                         llm=llm, ocr=a.ocr, cache_dir=os.path.join(a.annotations, "..", ".cache"))
        r = results[idx]; an = r.analysis; used += 1
        ev = metrics.evaluate_extraction(an, gold)
        for k, v in ev["fields"].items(): field_ok.setdefault(k, []).append(v)
        for k, v in ev["prf"].items():
            agg[k].tp += v.tp; agg[k].n_pred += v.n_pred; agg[k].n_gold += v.n_gold
        if "checklist_coverage" in ev: cov.append(ev["checklist_coverage"])
        s, t = metrics.grounding_rate(an); g_ok += s; g_tot += t
        if gold.get("qa"):
            q = metrics.evaluate_qa(gold["qa"], r.view, r.retriever(llm), llm)
            for k, v in q.items():
                if k != "details": qa_tot[k] = qa_tot.get(k, 0) + v
            for d in q["details"]: print("   QA", tid, d)
    if not used:
        print("No verified annotations scored."); return
    print(f"\n=== Results over {used} tender(s) ===")
    for k, v in agg.items(): print(f"{k:20} {v.row()}")
    print("scalar field accuracy:", {k: f"{sum(v)}/{len(v)}" for k, v in field_ok.items()})
    if cov: print(f"checklist coverage of gold requirements: {sum(cov)/len(cov):.0%}")
    if g_tot: print(f"evidence-grounding rate: {g_ok}/{g_tot} = {g_ok/g_tot:.1%}")
    if qa_tot:
        print(f"QA answer correctness: {qa_tot['correct']}/{qa_tot['n']}; "
              f"abstained correctly on unanswerable: {qa_tot['unans_abstained']}/{qa_tot['unans_n']}; "
              f"citation page correct: {qa_tot['cite_ok']}/{qa_tot['cite_n']}; retrieval hit@k: {qa_tot['hit_at_k']}/{qa_tot['ans_n']}")
    if a.time_study: print("\nTime study:\n" + metrics.time_study_summary(a.time_study))


if __name__ == "__main__":
    main()

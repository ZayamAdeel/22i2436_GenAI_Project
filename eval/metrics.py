"""Evaluation metrics for TenderLens. Gold labels must be human-verified (see README, 'Evaluation')."""
from __future__ import annotations

import csv
import re
import statistics
from dataclasses import dataclass

from tenderlens import validate
from tenderlens.retrieval import tokenize
from tenderlens.schemas import Analysis, Finding

SCALAR_FIELDS = ["reference", "agency", "bid_deadline", "bid_opening", "validity", "bid_security_amount",
                 "bid_security_form", "clarification", "jv", "currency"]


def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def sim(a: str, b: str) -> float:
    """Token overlap similarity (max of Jaccard and containment), tolerant to rewording."""
    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    return max(inter / len(ta | tb), inter / min(len(ta), len(tb)) * 0.9)


def match_sets(pred: list[str], gold: list[str], thr: float = 0.6) -> tuple[int, int, int]:
    """Greedy one-to-one matching. Returns (true_pos, n_pred, n_gold)."""
    used, tp = set(), 0
    for g in gold:
        best, bi = 0.0, None
        for i, p in enumerate(pred):
            if i in used:
                continue
            s = sim(p, g)
            if s > best:
                best, bi = s, i
        if bi is not None and best >= thr:
            used.add(bi)
            tp += 1
    return tp, len(pred), len(gold)


@dataclass
class PRF:
    tp: int = 0
    n_pred: int = 0
    n_gold: int = 0

    def add(self, t):
        self.tp += t[0]; self.n_pred += t[1]; self.n_gold += t[2]

    @property
    def precision(self): return self.tp / self.n_pred if self.n_pred else 0.0
    @property
    def recall(self): return self.tp / self.n_gold if self.n_gold else 0.0
    @property
    def f1(self):
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def row(self):
        return f"P={self.precision:.2f} R={self.recall:.2f} F1={self.f1:.2f} (tp={self.tp}, pred={self.n_pred}, gold={self.n_gold})"


def scalar_equal(key: str, pred: Finding | None, gold) -> bool:
    if gold in (None, ""):                      # gold says "not stated": a correct system reports missing
        return pred is None or pred.status == "missing information"
    if pred is None or pred.status == "missing information":
        return False
    if key in ("bid_deadline", "bid_opening"):
        return (pred.meta.get("iso") or "")[:16] == str(gold)[:16]
    if key == "bid_security_amount":
        return re.sub(r"\D", "", str(gold)) in re.sub(r"\D", "", pred.value)
    return _norm(gold) in _norm(pred.value) or _norm(pred.value) in _norm(gold)


def evaluate_extraction(a: Analysis, gold: dict) -> dict:
    by = {f.key: f for f in a.brief}
    res = {"fields": {}, "prf": {}}
    for k in SCALAR_FIELDS:
        if k in gold.get("fields", {}):
            res["fields"][k] = scalar_equal(k, by.get(k), gold["fields"][k])
    regs = [f.value for f in a.requirements if f.category == "registration"]
    elig = [f.meta.get("original") or f.value for f in a.requirements if f.key.startswith("elig_")]
    docs = [f.meta.get("original") or f.value for f in a.requirements if f.category == "document"]
    for name, pred in (("registrations", regs), ("eligibility", elig), ("required_documents", docs)):
        if name in gold:
            thr = 0.8 if name == "registrations" else 0.55
            prf = PRF(); prf.add(match_sets(pred, gold[name], thr)); res["prf"][name] = prf
    # checklist coverage of gold mandatory requirements
    mand = gold.get("registrations", []) + gold.get("eligibility", []) + gold.get("required_documents", [])
    if mand:
        items = [c.meta.get("original") or c.value for c in a.checklist]
        tp, _, ng = match_sets(items, mand, 0.5)
        res["checklist_coverage"] = tp / ng
    return res


def grounding_rate(a: Analysis) -> tuple[int, int]:
    """(supported, total): findings with a verified quote whose numbers all occur in that quote."""
    ok = tot = 0
    for f in a.brief + a.requirements + a.checklist:
        if f.status == "missing information" or not f.evidence:
            continue
        tot += 1
        src = f.meta.get("original") or f.value
        quotes = " ".join(e.quote for e in f.evidence) + " " + f.title
        verified = all(e.verified for e in f.evidence)
        # dates are re-formatted ("1030 HRS" -> "10:30"), so for those only the verified quote is required
        if verified and (f.meta.get("iso") or validate.numbers_in(src) <= validate.numbers_in(quotes)):
            ok += 1
    return ok, tot


def evaluate_qa(qa_items: list[dict], tv, retriever, llm=None) -> dict:
    from tenderlens.llm_tasks import answer_question
    out = {"n": 0, "correct": 0, "ans_n": 0, "ans_correct": 0, "unans_n": 0, "unans_abstained": 0,
           "cite_n": 0, "cite_ok": 0, "hit_at_k": 0, "details": []}
    for q in qa_items:
        res = answer_question(q["question"], tv, retriever, llm)
        pages = {e.page for e in res.evidence}
        hit = q.get("page") in {h.chunk.page for h in res.retrieved} if q.get("page") else None
        out["n"] += 1
        if q.get("answerable", True):
            out["ans_n"] += 1
            if hit:
                out["hit_at_k"] += 1
            if res.status == "answered":
                right = _norm(q.get("answer_contains", "")) in _norm(res.answer)
                out["ans_correct"] += right
                out["correct"] += right
                if q.get("page"):
                    out["cite_n"] += 1
                    out["cite_ok"] += q["page"] in pages
            out["details"].append((q["question"], res.status, res.answer[:80]))
        else:
            out["unans_n"] += 1
            ab = res.status == "not_found"
            out["unans_abstained"] += ab
            out["correct"] += ab
            out["details"].append((q["question"], res.status, "(expected: not found)"))
    return out


def time_study_summary(path: str) -> str:
    """CSV columns: participant,tender,condition(manual|assisted),seconds,correct_items,total_items,usefulness_1_5"""
    rows = list(csv.DictReader(open(path)))
    lines = []
    for cond in ("manual", "assisted"):
        sel = [r for r in rows if r["condition"].strip().lower() == cond and r["seconds"]]
        if sel:
            t = [float(r["seconds"]) for r in sel]
            acc = [int(r["correct_items"]) / int(r["total_items"]) for r in sel if r.get("total_items")]
            lines.append(f"{cond:9} n={len(sel)} mean time={statistics.mean(t)/60:.1f} min"
                         + (f", mean accuracy={statistics.mean(acc):.0%}" if acc else ""))
    use = [float(r["usefulness_1_5"]) for r in rows if r.get("usefulness_1_5")]
    if use:
        lines.append(f"usefulness (1-5): mean {statistics.mean(use):.2f} over {len(use)} ratings")
    return "\n".join(lines) or "no complete rows"

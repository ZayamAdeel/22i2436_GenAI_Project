"""The two things the language model does, each followed by deterministic validation.

1. plain_language(): rewrite an eligibility clause in plain English (numbers must not change).
2. answer_question(): answer from retrieved passages, with verbatim quotes that are checked
   against the cited page. Unsupported answers are replaced by "Not found in the provided documents".
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, Optional

from . import config, validate
from .extract import make_ev, squash
from .llm import LLM, LLMError
from .retrieval import Hit, Retriever, should_abstain
from .schemas import (CONFIRMED, CONDITIONAL, INFORMATIONAL, MANDATORY, NOT_FOUND, REQ_TYPES, VERIFY,
                      Evidence, Finding)
from .sections import TenderView

QA_BOOST = {"bds": 1.12, "eligibility": 1.12, "notice": 1.05}

# --------------------------------------------------------------------------------------------
# 1. Plain-language rewrite of eligibility clauses
# --------------------------------------------------------------------------------------------
REWRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "plain_language": {"type": "string"},
        "type": {"type": "string", "enum": list(REQ_TYPES)},
    },
    "required": ["plain_language", "type"],
}
REWRITE_SYSTEM = (
    "You help small-business owners understand public tender documents. "
    "Rewrite the tender clause in simple English, in at most 40 words. "
    "Use ONLY information in the clause: never add numbers, names, amounts, dates or conditions. "
    "Set type to 'mandatory' if the bidder must meet it, 'conditional' if it applies only in some cases "
    "(e.g. 'if applicable'), or 'informational' if it is only a preference or a note. "
    "Reply with JSON only."
)


def plain_language(llm: LLM, f: Finding) -> Finding:
    """Return a refined copy of an eligibility/document finding, or the original if validation fails."""
    clause = f.meta.get("original") or f.value
    try:
        out = llm.generate_json(REWRITE_SYSTEM, f"Clause:\n{clause}", REWRITE_SCHEMA, max_tokens=200)
    except LLMError as e:
        g = copy.deepcopy(f)
        g.note = (g.note + f" (Plain-language rewrite unavailable: {e})").strip()
        return g
    text = squash(str(out.get("plain_language", "")))
    rtype = out.get("type")
    bad = validate.unsupported_numbers(text, clause)
    g = copy.deepcopy(f)
    if not text or len(text.split()) > 80 or rtype not in REQ_TYPES:
        g.note = (g.note + " Model output was malformed; showing original wording.").strip()
        return g
    if bad:
        g.status = VERIFY
        g.note = (g.note + f" Model rewrite introduced numbers not in the clause ({', '.join(sorted(bad))}); "
                  "showing original wording.").strip()
        return g
    g.meta["original"] = clause
    g.value = text
    g.source = "llm"
    # Only trust the model to *downgrade* strictness when the clause clearly says so.
    if rtype != g.req_type and not (g.req_type == MANDATORY and rtype == INFORMATIONAL):
        g.req_type = rtype
    return g


def refine_findings(llm: LLM, findings: list[Finding], progress: Optional[Callable[[int, int], None]] = None) -> list[Finding]:
    out = []
    for i, f in enumerate(findings):
        out.append(plain_language(llm, f) if f.category in ("eligibility", "document") and f.status != "missing information" else f)
        if progress:
            progress(i + 1, len(findings))
    return out


# --------------------------------------------------------------------------------------------
# 2. Question answering with citations
# --------------------------------------------------------------------------------------------
QA_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {"type": "object",
                      "properties": {"passage": {"type": "integer"}, "quote": {"type": "string"}},
                      "required": ["passage", "quote"]},
        },
    },
    "required": ["answerable", "answer", "citations"],
}
QA_SYSTEM = (
    "You answer questions about a public-sector tender using ONLY the numbered passages provided. "
    "If the passages do not contain the answer, set answerable to false and leave answer empty; never guess "
    "and never use outside knowledge. When answerable, give a short answer (max 3 sentences) and cite the "
    "passage number(s) with a quote copied EXACTLY, word for word, from that passage (max 30 words). "
    "Reply with JSON only."
)


@dataclass
class QAResult:
    question: str
    answer: str
    status: str                      # answered | not_found | passages_only
    evidence: list[Evidence] = field(default_factory=list)
    retrieved: list[Hit] = field(default_factory=list)
    reason: str = ""

    @property
    def answered(self) -> bool:
        return self.status == "answered"


def _not_found(q, reason, hits) -> QAResult:
    return QAResult(q, NOT_FOUND, "not_found", [], hits, reason)


def answer_question(question: str, tv: TenderView, retriever: Retriever, llm: Optional[LLM] = None,
                    k: int = config.TOP_K) -> QAResult:
    hits = retriever.search(question, k=k, section_boost=QA_BOOST)
    abstain, why = should_abstain(hits)
    if abstain:
        return _not_found(question, why, hits)
    if llm is None:     # retrieval-only mode: show the evidence, make no claim
        return QAResult(question, "Showing the most relevant passages (no language model connected).",
                        "passages_only", [make_ev(tv, h.chunk.page, h.chunk.text) for h in hits[:3]], hits)
    passages = "\n\n".join(f"[{i}] (PDF p.{h.chunk.page}, {h.chunk.section or 'document'})\n{h.chunk.text}"
                           for i, h in enumerate(hits, 1))
    try:
        out = llm.generate_json(QA_SYSTEM, f"Passages:\n{passages}\n\nQuestion: {question}", QA_SCHEMA, max_tokens=400)
    except LLMError as e:
        return QAResult(question, "The language model could not be reached; showing relevant passages instead.",
                        "passages_only", [make_ev(tv, h.chunk.page, h.chunk.text) for h in hits[:3]], hits, str(e))
    if not out.get("answerable") or not squash(str(out.get("answer", ""))):
        return _not_found(question, "The model found no answer in the retrieved passages.", hits)

    # ---- validation: every citation must be a verbatim quote from the cited passage's page -----------
    ev: list[Evidence] = []
    seen_pages: set[tuple[int, str]] = set()
    for c in out.get("citations") or []:
        quote = squash(str(c.get("quote", "")))
        if len(quote) < 8:
            continue
        # Try the page the model named first, then every other retrieved page: small models often
        # mislabel the passage number while quoting correctly. Attribute to where the text really is.
        order = []
        try:
            idx = int(c.get("passage"))
            if 1 <= idx <= len(hits):
                order.append(hits[idx - 1].chunk.page)
        except (TypeError, ValueError):
            pass
        order += [h.chunk.page for h in hits if h.chunk.page not in order]
        for pg in order:
            if validate.quote_is_verified(quote, tv.doc.page(pg).text):
                if (pg, quote) not in seen_pages:
                    seen_pages.add((pg, quote))
                    ev.append(make_ev(tv, pg, quote))
                break
    if not ev:
        return _not_found(question, "The model's answer could not be verified against the cited passages, "
                          "so it was withheld.", hits)
    answer = squash(str(out["answer"]))
    source_text = " ".join(e.quote for e in ev) + " " + question
    bad = validate.unsupported_numbers(answer, source_text)
    if bad:
        return _not_found(question, f"The model's answer contained figures not found in its cited quotes "
                          f"({', '.join(sorted(bad))}), so it was withheld.", hits)
    return QAResult(question, answer, "answered", ev, hits)

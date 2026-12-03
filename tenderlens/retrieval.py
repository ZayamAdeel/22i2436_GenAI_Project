"""Hybrid retrieval: BM25 (exact tender terms like 'bid security', 'NTN') + optional embeddings.

Also decides when to ABSTAIN: if no passage covers enough of the question's keywords (and no
passage is semantically close), the caller must answer "Not found in the provided documents".
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from . import config
from .chunking import Chunk

STOP = set("""a an the of to in on for and or is are be was were been by with as at from that this these those it its
into than then there their they them which who whom what when where how why does do did has have had can could should
would shall will may might must not no yes any all each per if
please tell me us you your about""".split())
_TOK = re.compile(r"[a-z0-9][a-z0-9\-/\.]*[a-z0-9]|[a-z0-9]")
SYN = {   # tender vocabulary: map variants to one token
    "blacklisted": "blacklist", "blacklisting": "blacklist", "debarred": "blacklist", "debarment": "blacklist",
    "ntn": "ntn", "gst": "gst", "gstn": "gst",
    "penalty": "damage", "penalties": "damage", "late": "delay", "delayed": "delay", "delays": "delay",
    "earnest": "security", "deposit": "security", "guarantee": "security",
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
    "nine": "9", "ten": "10", "01": "1", "02": "2", "03": "3", "04": "4", "05": "5",
}
# Generic words that say nothing about WHICH clause is meant; ignored when judging relevance.
SOFT = {"required", "require", "requir", "need", "needed", "necessary", "minimum", "must", "mandatory",
        "compulsory", "allowed", "list", "specified", "stated"}


def stem(w: str) -> str:
    for suf in ("ations", "ation", "ings", "ing", "ies", "ied", "es", "ed", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf in ("ies", "ied") else "")
    return w


def tokenize(text: str) -> list[str]:
    toks = []
    for t in _TOK.findall(text.lower().replace("_", " ")):
        t = t.strip(".-/")
        if not t or t in STOP:
            continue
        t = SYN.get(t, t)
        toks.append(stem(t))
    return toks


def content_terms(query: str) -> set[str]:
    return {t for t in tokenize(query) if t not in SOFT and stem(t) not in SOFT}


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.tf = [Counter(d) for d in docs]
        self.dl = [len(d) for d in docs]
        self.avg = (sum(self.dl) / len(docs)) if docs else 0.0
        df = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def score(self, q: list[str]) -> list[float]:
        out = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for t in set(q):
                f = tf.get(t, 0)
                if f:
                    s += self.idf.get(t, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl[i] / (self.avg or 1)))
            out.append(s)
        return out


@dataclass
class Hit:
    chunk: Chunk
    score: float        # fused rank score (for ordering)
    coverage: float     # fraction of query keywords present in the chunk (0-1)
    bm25: float
    cosine: float | None = None


def _cos(a, b) -> float:
    num = sum(x * y for x, y in zip(a, b))
    da = math.sqrt(sum(x * x for x in a)); db = math.sqrt(sum(y * y for y in b))
    return num / (da * db) if da and db else 0.0


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder=None, chunk_vecs=None):
        self.chunks = chunks
        self.tok = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25(self.tok)
        self.embedder = embedder
        self.vecs = chunk_vecs
        if embedder is not None and chunk_vecs is None:
            self.vecs = embedder.embed([c.text for c in chunks])

    def search(self, query: str, k: int = config.TOP_K, section_boost: dict[str, float] | None = None,
               max_per_page: int = 2) -> list[Hit]:
        q = tokenize(query)
        if not q or not self.chunks:
            return []
        bm = self.bm25.score(q)
        qset = content_terms(query) or set(q)
        cov = [len(qset & set(t)) / len(qset) for t in self.tok]
        cos = [None] * len(self.chunks)
        if self.embedder is not None and self.vecs is not None:
            try:
                qv = self.embedder.embed([query])[0]
                cos = [_cos(qv, v) for v in self.vecs]
            except Exception:      # embedding service down: degrade to keyword-only
                pass
        # reciprocal-rank fusion of the BM25 and cosine rankings
        def ranks(vals):
            order = sorted(range(len(vals)), key=lambda i: -vals[i])
            r = [0] * len(vals)
            for pos, i in enumerate(order):
                r[i] = pos
            return r
        rb = ranks(bm)
        rc = ranks([c if c is not None else 0 for c in cos]) if cos[0] is not None else None
        fused = []
        for i in range(len(self.chunks)):
            s = 1 / (60 + rb[i]) + (1 / (60 + rc[i]) if rc else 0)
            if section_boost:
                s *= section_boost.get(self.chunks[i].section, 1.0)
            fused.append(s + 0.004 * cov[i])     # keyword coverage breaks near-ties in rank fusion
        top, per_page = [], Counter()
        for i in sorted(range(len(fused)), key=lambda i: -fused[i]):
            if not (bm[i] > 0 or (cos[i] or 0) > 0):
                continue
            pg = self.chunks[i].page
            if per_page[pg] >= max_per_page:      # keep the evidence diverse across pages
                continue
            per_page[pg] += 1
            top.append(i)
            if len(top) >= k:
                break
        return [Hit(self.chunks[i], fused[i], cov[i], bm[i], cos[i]) for i in top]


def should_abstain(hits: list[Hit]) -> tuple[bool, str]:
    """Abstain unless some retrieved passage covers the question's keywords or is semantically close."""
    if not hits:
        return True, "No passage in the documents shares any keywords with the question."
    best_cov = max(h.coverage for h in hits)
    best_cos = max((h.cosine or 0.0) for h in hits)
    if best_cov >= config.MIN_QUERY_COVERAGE or best_cos >= config.MIN_COSINE:
        return False, ""
    return True, (f"The closest passage contains only {best_cov:.0%} of the question's keywords "
                  "and is not semantically close enough to answer it.")

"""Chunking: overlapping windows that never cross a page, so every chunk maps to one page."""
from __future__ import annotations

from dataclasses import dataclass

from . import config
from .sections import TenderView, section_of_page


@dataclass
class Chunk:
    id: int
    doc: str
    page: int
    label: int | None
    section: str
    text: str
    ocr: bool = False


def split_text(text: str, size: int = config.CHUNK_CHARS, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Split on line boundaries into windows of ~size chars with ~overlap chars carried over."""
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if not lines:
        return []
    chunks, cur, cur_len = [], [], 0
    for ln in lines:
        while len(ln) > size:                      # very long single line: hard split
            if cur:
                chunks.append("\n".join(cur)); cur, cur_len = [], 0
            chunks.append(ln[:size]); ln = ln[size - overlap:]
        if cur_len + len(ln) + 1 > size and cur:
            chunks.append("\n".join(cur))
            tail, tl = [], 0
            for prev in reversed(cur):             # carry the last ~overlap chars forward
                if tl + len(prev) > overlap:
                    break
                tail.insert(0, prev); tl += len(prev) + 1
            cur, cur_len = tail, tl
        cur.append(ln); cur_len += len(ln) + 1
    if cur:
        chunks.append("\n".join(cur))
    # drop a trailing chunk that is wholly contained in the previous one
    if len(chunks) > 1 and chunks[-1] in chunks[-2]:
        chunks.pop()
    return chunks


def chunk_tender(tv: TenderView) -> list[Chunk]:
    out: list[Chunk] = []
    for p in tv.pages:
        sec = section_of_page(tv.sections, p.index)
        for piece in split_text(p.text):
            out.append(Chunk(len(out), tv.doc.filename, p.index, p.label, sec, piece, p.ocr))
    return out

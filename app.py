"""TenderLens: Streamlit UI.   Run:  streamlit run app.py"""
import json
import os
import tempfile

import streamlit as st

from tenderlens import config, export, pipeline
from tenderlens.llm import OllamaLLM
from tenderlens.llm_tasks import answer_question
from tenderlens.schemas import NOT_FOUND

st.set_page_config(page_title="TenderLens", page_icon="🔎", layout="wide")

ICON = {"confirmed": "✅ confirmed", "missing information": "❓ missing information",
        "needs manual verification": "⚠️ needs manual verification"}
SEV_FN = {"high": st.error, "medium": st.warning, "low": st.info}


def save_upload(up, folder):
    path = os.path.join(folder, up.name)
    with open(path, "wb") as fh:
        fh.write(up.getbuffer())
    return path


def cite(ev):
    return ev.cite() if ev else ""


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("TenderLens")
    st.caption("Tender understanding and bid-readiness assistant")
    d01 = st.file_uploader("Tender document (D01), required", type="pdf")
    d02 = st.file_uploader("Advertisement (D02), optional", type="pdf")
    d03 = st.file_uploader("Invoice (D03), optional", type="pdf")
    st.divider()
    use_ocr = st.checkbox("Read scanned pages with OCR (slow; needs Tesseract)", value=False)
    use_llm = st.checkbox("Use local model (Ollama)", value=False,
                          help="Plain-language rewrites of clauses and the Ask tab. Everything else works without it.")
    model = st.text_input("Ollama model", config.OLLAMA_MODEL, disabled=not use_llm)
    use_emb = st.checkbox("Semantic search (embeddings)", value=config.USE_EMBEDDINGS, disabled=not use_llm)
    llm = None
    if use_llm:
        llm = OllamaLLM(model=model)
        ok, msg = llm.status()
        (st.success if ok else st.error)(msg)
        if not ok:
            llm = None
    go = st.button("Analyse", type="primary", disabled=d01 is None, use_container_width=True)

st.warning("TenderLens helps you read tender documents. It is not legal advice, does not submit bids and does not "
           "decide whether you are eligible. Check every item against the original tender before you bid.")

if go and d01 is not None:
    tmp = tempfile.mkdtemp(prefix="tenderlens_")
    p1 = save_upload(d01, tmp)
    p2 = save_upload(d02, tmp) if d02 else None
    p3 = save_upload(d03, tmp) if d03 else None
    status = st.status("Analysing...", expanded=True)
    try:
        st.session_state["results"] = pipeline.analyze_files(
            p1, p2, p3, llm=llm, ocr=use_ocr, cache_dir=os.path.join(tmp, "..", "tenderlens_cache"),
            progress=lambda m: status.write(m))
        st.session_state["edits"] = {}
        st.session_state["llm"] = llm
        st.session_state["embed"] = llm if (llm and use_emb) else None
        status.update(label="Done", state="complete")
    except Exception as e:     # show, don't crash
        status.update(label="Analysis failed", state="error")
        st.exception(e)

results = st.session_state.get("results")
if not results:
    st.info("Upload a tender document in the sidebar and press **Analyse**.")
    st.stop()

if len(results) > 1:
    st.info(f"This file bundles {len(results)} separate tenders. Each is analysed on its own.")
    pick = st.selectbox("Tender", range(len(results)), format_func=lambda i: results[i].analysis.tender_id)
else:
    pick = 0
res = results[pick]
a = res.analysis
doc = res.view.doc
edits = st.session_state.setdefault("edits", {})

st.subheader(a.tender_id)
st.write(pipeline.brief_summary(a))
n_high = sum(f.severity == "high" for f in a.flags)
c1, c2, c3 = st.columns(3)
c1.metric("Checklist items", len(a.checklist))
c2.metric("Need manual verification / missing",
          sum(f.status != "confirmed" for f in a.checklist))
c3.metric("High-severity risks", n_high)

tab_brief, tab_check, tab_risk, tab_ask, tab_docs, tab_export = st.tabs(
    ["Brief", "Checklist", "Risks", "Ask", "Documents & pages", "Export"])

with tab_brief:
    rows = [{"Field": f.title, "Value": f.value, "Status": ICON[f.status],
             "Source": cite(f.evidence[0] if f.evidence else None), "Note": f.note} for f in a.brief]
    st.dataframe(rows, use_container_width=True, hide_index=True)

with tab_check:
    st.caption("Tick items off as you prepare them. Status shows how well the tender document supports each item.")
    rows = []
    for f in a.checklist:
        e = edits.get(f.key, {})
        rows.append({"key": f.key, "Done": e.get("Done", False), "Group": f.category, "Item": f.title,
                     "Type": f.req_type, "Status": ICON[f.status],
                     "Source": cite(f.evidence[0] if f.evidence else None),
                     "Quote": f.evidence[0].quote if f.evidence else "", "My notes": e.get("My notes", "")})
    edited = st.data_editor(rows, hide_index=True, use_container_width=True,
                            disabled=["key", "Group", "Item", "Type", "Status", "Source", "Quote"],
                            column_config={"key": None}, key=f"chk_{a.tender_id}")
    for r in edited:
        edits[r["key"]] = {"Done": r["Done"], "My notes": r["My notes"]}
    if a.llm_used:
        st.caption("Some clause wording was rewritten by the local model; the original text is kept in the quote column.")

with tab_risk:
    if not a.flags:
        st.success("No risks or ambiguities detected by the automatic checks. That does not mean there are none.")
    for fl in a.flags:
        SEV_FN[fl.severity](f"**{fl.kind.replace('_', ' ')}**: {fl.message}"
                            + (("\n\nSources: " + "; ".join(e.cite() for e in fl.evidence)) if fl.evidence else ""))

with tab_ask:
    st.caption("Answers come only from the uploaded documents and always cite a page. If the document does not "
               f"say, the answer is: “{NOT_FOUND}”.")
    q = st.text_input("Ask about this tender", placeholder="Is a minimum of five years' experience required?")
    if q:
        with st.spinner("Searching the document..."):
            retr = res.retriever(st.session_state.get("embed"))
            ans = answer_question(q, res.view, retr, st.session_state.get("llm"))
        if ans.answered:
            st.success(ans.answer)
        elif ans.status == "passages_only":
            st.info(ans.answer)
        else:
            st.error(NOT_FOUND)
            if ans.reason:
                st.caption(ans.reason)
        for ev in ans.evidence:
            st.markdown(f"**{ev.cite()}**")
            st.markdown("> " + ev.quote.replace("\n", " "))
        with st.expander("Passages that were searched"):
            for h in ans.retrieved:
                st.markdown(f"PDF p.{h.chunk.page} · {h.chunk.section or 'document'} · keyword coverage {h.coverage:.0%}")
                st.text(h.chunk.text)

with tab_docs:
    st.dataframe([{"File": d.filename, "Type": d.code, "Role": d.role, "Pages": d.n_pages,
                   "Used": d.used, "Note": d.note} for d in a.docs], hide_index=True, use_container_width=True)
    for w in a.warnings:
        st.warning(w)
    st.markdown("**Inspect a page** (to verify a citation against the extracted text)")
    pg = st.number_input("PDF page", min_value=res.view.start, max_value=res.view.end, value=res.view.start)
    p = doc.page(int(pg))
    st.caption(f"{doc.label_for(int(pg))}" + (" · read with OCR" if p.ocr else "") + (" · scanned image, no text" if p.image_page else ""))
    st.text(p.text or "(no text on this page)")

with tab_export:
    st.download_button("Checklist (Excel)", export.checklist_xlsx_bytes(a, edits),
                       file_name=f"{a.tender_id}_checklist.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.download_button("Checklist (CSV)", export.checklist_csv(a, edits), file_name=f"{a.tender_id}_checklist.csv")
    st.download_button("Tender brief (Markdown)", export.brief_markdown(a), file_name=f"{a.tender_id}_brief.md")
    st.download_button("Full analysis (JSON)", export.analysis_json(a), file_name=f"{a.tender_id}.json")

# TenderLens

A web assistant that helps small suppliers understand public-sector tender documents (EPADS format) before
deciding to bid. It extracts the key facts, eligibility conditions and deadlines, builds an editable
bid-readiness checklist, answers questions, and **links every finding to the page it came from**.
It is a reading aid, not legal advice, not a bid-submission service, and it never decides eligibility.

## Quick start (8 GB RAM laptop)

```bash
pip install -r requirements.txt

# local model, sized for 8 GB RAM (about 2 GB + 0.3 GB)
ollama pull qwen2.5:3b-instruct
ollama pull nomic-embed-text

streamlit run app.py
```

Everything except the plain-language rewrite and the *Ask* tab works **without** Ollama.
Change the model with `OLLAMA_MODEL=...` (e.g. `qwen2.5:7b-instruct` if you get more RAM).
Other settings are in `tenderlens/config.py` (context size defaults to 4096 to stay inside 8 GB).

**Scanned pages (optional).** About a third of the sample tenders contain scanned pages (mostly the Services
tenders). To read them install the Tesseract program (Windows: UB-Mannheim installer; macOS: `brew install tesseract`;
Linux: `apt install tesseract-ocr`) and tick the OCR box. OCR is slow (several seconds per page) and results are
cached on disk. Items read via OCR are always marked *needs manual verification*.

## Batch run and tests

```bash
python scripts/analyze_folder.py Tenders --out outputs          # all tenders -> JSON, XLSX, Markdown, summary.csv
python scripts/analyze_folder.py Tenders --out outputs --llm    # + local-model rewrite
python -m unittest discover -s tests -v                         # 28 tests, no PDFs or network needed
```

## How it works

1. **Parse** (`parsing.py`): per-page text with PDF page *and* the printed "Page N of M" label. Blank/divider pages
   are told apart from genuinely scanned pages by measuring ink coverage.
2. **Split bundles** (`sections.py`): some D01 files contain several bidding documents (T003 has 3, T030 has 2).
   Each is analysed separately.
3. **Locate sections** by their standard EPADS headings (Notice, Bid Data Sheet, Eligibility, Evaluation, Items/Lots).
4. **Extract** (`extract.py`): dates, reference numbers, fees, bid security, registrations, the eligibility table and
   the required-documents list are extracted with deterministic rules. Blank or unfilled template fields are
   reported as such (“Left blank in the document”), never guessed.
5. **Cross-check** (`crossdoc.py`): D02 (advertisement) and D03 (PPRA invoice) never override D01. They add facts and
   raise flags (deadline mismatch, invoice for a different tender, ad is just a copy of D01...).
6. **Language model** (`llm_tasks.py`), only for (a) plain-language rewriting of clauses and (b) answering questions
   from retrieved passages, via Ollama structured output (JSON schema).
7. **Validate** (`validate.py`): quotes must be found on the cited page (fuzzy match **and** every number in the quote
   must appear on that page); numbers in a rewrite or answer must exist in its source; otherwise the model output is
   withheld or downgraded. Questions with no relevant passage never reach the model:
   *“Not found in the provided documents”*.

Status labels: **confirmed** (verified quote on the page), **missing information** (not stated / left blank),
**needs manual verification** (OCR source, unfilled placeholder, or unverifiable model output).

## Known limitations (read these)

* Eligibility clauses are classified (topic, mandatory/conditional) by keyword rules; the model's rewrite is only
  trusted to soften strictness. Treat the type label as a hint.
* Bid-security **amounts** are read from the Items/Lots table text, which is laid out inconsistently; multi-lot
  tenders list several amounts (each with its own evidence). Check against the table.
* D02 advertisements vary widely (newspaper clippings, tables, images). Date cross-checks are heuristic and phrased
  as “possible mismatch”. Image-only ads are only read with OCR.
* Tables spanning pages, handwriting and complex scans are not understood.
* The Ask tab quality depends on the model; a 3B model is weaker than a 7B+. The validators protect against
  fabricated quotes and numbers, but not against a correct quote being misread.
* Not tested here: live Ollama calls, embeddings quality, and the Streamlit UI at runtime (they were developed
  without network access; the model layer is covered by a mock in the tests).

## Evaluation (`eval/`)

```bash
python eval/draft_annotations.py Tenders --only T001 T012 T021   # candidate annotations to CORRECT
# open each eval/annotations/*.json, verify against the PDF, fix, add missed clauses, set "verified": true
python eval/run_eval.py Tenders [--llm] [--ocr] --time-study eval/time_study.csv
```

Reports precision/recall/F1 (registrations, eligibility clauses, required documents), scalar-field accuracy,
evidence-grounding rate, checklist coverage of gold requirements, Q&A correctness, abstention on unanswerable
questions, citation-page accuracy and retrieval hit@k, plus a manual-vs-assisted time summary.

**Draft annotations are generated from the system's own output, so scoring against them is circular.**
`run_eval.py` refuses to score any file with `"verified": false`. Suggested split: develop on ~20 tenders, annotate
~10 held-out ones (spread across the three categories, include a scanned Services tender, a bundle such as T003,
a corrigendum such as T012 and a duplicate-D02 case). Add questions the document does *not* answer, so abstention
is measured. The time study needs real people: fill `eval/time_study_template.csv`.

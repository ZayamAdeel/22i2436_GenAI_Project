"""Unit tests. Run:  python -m unittest discover -s tests -v   (no PDFs, Ollama or network needed)."""
import os
import sys
import unittest
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tenderlens import validate                                   # noqa: E402
from tenderlens.chunking import chunk_tender, split_text           # noqa: E402
from tenderlens.crossdoc import ad_datetimes                       # noqa: E402
from tenderlens.extract import (classify, extract_brief, extract_eligibility,   # noqa: E402
                                extract_required_documents, split_numbered)
from tenderlens.llm import MockLLM                                 # noqa: E402
from tenderlens.llm_tasks import answer_question, plain_language   # noqa: E402
from tenderlens.parsing import Page, ParsedDoc, clean_page_text, page_label_gaps   # noqa: E402
from tenderlens.pipeline import analyze_tender, build_checklist    # noqa: E402
from tenderlens.retrieval import Retriever, should_abstain, tokenize   # noqa: E402
from tenderlens.schemas import NOT_FOUND                           # noqa: E402
from tenderlens.sections import find_sections, split_tenders       # noqa: E402

FOOT = "\ne-Pak Acquisition and Disposal System (EPADS) generated document | © 2026 Page {n} of {t}"

PAGES = [
    "Standard Bidding Document\nSingle Stage-One Envelope\n(Goods)\nPhone: +92-300-111-2222, Email: a@b.gov.pk",
    "Table of Contents\nEligibility Criteria 5",
    "REQUEST FOR BIDS\nBidders are required to get\nthemselves registered on EPADS v2.0 to participate in Bidding process.\n"
    "Bids must be submitted on or before Monday, December 14, 2026 10:00 AM",
    "Bids Data Sheet (BDS)\nName of Procuring Agency: Test Agency\n(TA)\nThe subject of procurement is: SUPPLY OF WIDGETS\n"
    "Name and identification number of the Contract: P123456\n"
    "Bids/Bid Validity period shall be: 90 Days\nInstrument of Bid Security shall be in the Name of :\n"
    "The Bid Security shall be in the form of:\nITB Number 18.2\n"
    "The address is [ Insert the address for bid security submission]\n"
    "The deadline for Bids submission is: Monday, December 14, 2026 10:00 AM\n"
    "Date: Monday, December 14, 2026\nTime : 10:30 AM\n"
    "List of documents required along with the bid:\n1. Company Profile\n2. NTN Certificate\nBDS Clause Number 6",
    "Eligibility Criteria\nAll Active Taxpayers shall be eligible to participate in the procurement process, unless "
    "expressly excluded or otherwise restricted\nunder the Eligibility Criteria specified by the Procuring Agency.\n"
    "Required Registration\nFBR (NTN)\nPEC\nEligibility Criteria Document\n"
    "1. Must have 5 years experience 2. Office in Islamabad Yes\n"
    "Never been black listed. No",
    "Evaluation Criteria\nLeast Cost Based Selection (LCBS)",
]


def make_doc():
    pages = []
    for i, t in enumerate(PAGES, 1):
        text, label, total = clean_page_text(t + FOOT.format(n=i, t=len(PAGES)))
        pages.append(Page(i, text, label, total))
    return ParsedDoc("x/T999-D01.pdf", "T999-D01.pdf", pages, "T999", "D01")


class ParsingTests(unittest.TestCase):
    def test_footer_label_extracted_and_removed(self):
        text, label, total = clean_page_text("Hello" + FOOT.format(n=31, t=69))
        self.assertEqual((text, label, total), ("Hello", 31, 69))

    def test_control_chars_stripped(self):
        text, *_ = clean_page_text("E\ufffeStamp\x00 ok\x0b")
        self.assertEqual(text, "E-Stamp ok")

    def test_label_gap_detection(self):
        d = make_doc()
        self.assertEqual(page_label_gaps(d), [])
        d.pages[3].label = 9
        self.assertTrue(page_label_gaps(d))


class ValidationTests(unittest.TestCase):
    def test_fuzzy_quote_cannot_change_numbers(self):
        page = "The Bid Validity period shall be: 182 Days."
        self.assertTrue(validate.quote_is_verified("bid validity period shall be: 182 days", page))
        self.assertFalse(validate.quote_is_verified("bid validity period shall be: 90 days", page))

    def test_dates(self):
        self.assertEqual(validate.parse_datetime("Thursday, December 17, 2026 10:30 AM"), datetime(2026, 12, 17, 10, 30))
        self.assertEqual(validate.parse_datetime("17-December-2026 (Thursday) 1100 HRS"), datetime(2026, 12, 17, 11, 0))

    def test_unsupported_numbers(self):
        self.assertEqual(validate.unsupported_numbers("needs 7 years", "at least five (5) years"), {"7"})
        self.assertEqual(validate.unsupported_numbers("five years", "5 years"), {"5"} - {"5"})

    def test_placeholders(self):
        self.assertEqual(len(validate.find_placeholders("a [Enter x] b [ Insert the address ]")), 2)


class SectionAndExtractionTests(unittest.TestCase):
    def setUp(self):
        self.doc = make_doc()
        self.tv = split_tenders(self.doc)[0]

    def test_sections(self):
        s = find_sections(self.doc)
        self.assertEqual((s["bds"].start, s["eligibility"].start), (4, 5))
        self.assertNotIn("table", s)

    def test_bundle_split(self):
        d = make_doc()
        d.pages.append(Page(7, "Standard Bidding Document\nsecond tender"))
        self.assertEqual(len(split_tenders(d)), 2)

    def test_brief_fields_with_evidence(self):
        brief, _ = extract_brief(self.tv)
        by = {f.key: f for f in brief}
        self.assertEqual(by["reference"].value, "P123456")
        self.assertEqual(by["agency"].value, "Test Agency (TA)")
        self.assertEqual(by["validity"].value, "90 Days")
        self.assertEqual(by["bid_deadline"].meta["iso"], "2026-12-14T10:00:00")
        self.assertEqual(by["bid_deadline"].evidence[0].page, 4)
        self.assertTrue(all(f.evidence[0].verified for f in brief if f.evidence))

    def test_blank_fields_reported_not_invented(self):
        brief, _ = extract_brief(self.tv)
        by = {f.key: f for f in brief}
        self.assertEqual(by["bid_security_form"].status, "missing information")
        self.assertEqual(by["bid_security_form"].value, "Left blank in the document")
        self.assertEqual(by["bid_security_amount"].status, "missing information")

    def test_eligibility_rows_and_splitting(self):
        elig, _ = extract_eligibility(self.tv)
        regs = [f.value for f in elig if f.category == "registration"]
        clauses = [f for f in elig if f.key.startswith("elig_")]
        self.assertEqual(regs, ["FBR (NTN)", "PEC"])
        self.assertEqual(len(clauses), 3)
        self.assertTrue(clauses[0].meta["document_required"])
        self.assertFalse(clauses[2].meta["document_required"])

    def test_required_documents(self):
        docs = extract_required_documents(self.tv)
        self.assertEqual([d.value for d in docs], ["Company Profile", "NTN Certificate"])

    def test_split_and_classify(self):
        self.assertEqual(len(split_numbered("1. Alpha thing 2. Beta thing 3. Gamma")), 3)
        self.assertEqual(len(split_numbered("Single clause without numbering")), 1)
        self.assertEqual(classify("Valid PEC licence, if applicable")[1], "conditional")
        self.assertEqual(classify("Never been black listed")[0], "blacklisting / litigation")

    def test_pipeline_flags_and_checklist(self):
        r = analyze_tender(self.tv, None, None, [], today=datetime(2026, 12, 13, 12, 0))
        kinds = {f.kind for f in r.analysis.flags}
        self.assertIn("placeholder", kinds)
        self.assertIn("deadline_soon", kinds)
        self.assertTrue(any("EPADS" in c.title for c in r.analysis.checklist))
        for c in r.analysis.checklist:
            self.assertIn(c.status, ("confirmed", "missing information", "needs manual verification"))

    def test_deadline_passed(self):
        r = analyze_tender(self.tv, None, None, [], today=datetime(2027, 1, 1))
        self.assertIn("deadline_passed", {f.kind for f in r.analysis.flags})


class AdTests(unittest.TestCase):
    def test_ad_date_formats(self):
        t = "P1 07-12-2026\n@ 1000 Hrs.\n07-12-2026 @ 1030 Hrs. and 17-December-2026 (Thursday) 1030 HRS"
        dts = [d for _, d, _ in ad_datetimes(t)]
        self.assertIn(datetime(2026, 12, 7, 10, 0), dts)
        self.assertIn(datetime(2026, 12, 17, 10, 30), dts)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.tv = split_tenders(make_doc())[0]
        self.r = Retriever(chunk_tender(self.tv))

    def test_chunks_stay_on_one_page(self):
        for c in chunk_tender(self.tv):
            self.assertIn(c.text.split("\n")[0], self.tv.doc.page(c.page).text)

    def test_split_text_overlap_and_size(self):
        text = "\n".join(f"line number {i} " + "x" * 60 for i in range(40))
        parts = split_text(text, 400, 100)
        self.assertTrue(all(len(p) <= 420 for p in parts))
        self.assertGreater(len(parts), 3)

    def test_finds_relevant_and_abstains(self):
        hits = self.r.search("What is the bid validity period?")
        self.assertFalse(should_abstain(hits)[0])
        self.assertEqual(hits[0].chunk.page, 4)
        self.assertTrue(should_abstain(self.r.search("Who won the cricket world cup?"))[0])

    def test_synonyms(self):
        self.assertEqual(tokenize("penalty for late delivery"), tokenize("damage for delay delivery"))


class LLMTaskTests(unittest.TestCase):
    def setUp(self):
        self.tv = split_tenders(make_doc())[0]
        self.r = Retriever(chunk_tender(self.tv))
        self.q = "What is the bid validity period?"

    def _ask(self, out):
        return answer_question(self.q, self.tv, self.r, MockLLM(lambda s, u, sc: out))

    def test_grounded_answer_accepted(self):
        res = self._ask({"answerable": True, "answer": "Bids stay valid for 90 days.",
                         "citations": [{"passage": 9, "quote": "Bid Validity period shall be: 90 Days"}]})
        self.assertTrue(res.answered)
        self.assertEqual(res.evidence[0].page, 4)

    def test_fabricated_quote_withheld(self):
        res = self._ask({"answerable": True, "answer": "120 days.",
                         "citations": [{"passage": 1, "quote": "Bid Validity period shall be: 120 Days"}]})
        self.assertEqual((res.status, res.answer), ("not_found", NOT_FOUND))

    def test_number_not_in_quote_withheld(self):
        res = self._ask({"answerable": True, "answer": "Valid for 120 days.",
                         "citations": [{"passage": 1, "quote": "Bid Validity period shall be: 90 Days"}]})
        self.assertEqual(res.status, "not_found")

    def test_model_declines(self):
        self.assertEqual(self._ask({"answerable": False, "answer": "", "citations": []}).status, "not_found")

    def test_offtopic_never_calls_model(self):
        m = MockLLM(lambda s, u, sc: {"answerable": True, "answer": "x", "citations": []})
        res = answer_question("Who won the cricket world cup?", self.tv, self.r, m)
        self.assertEqual(res.status, "not_found")
        self.assertEqual(m.calls, [])

    def test_no_llm_returns_passages_only(self):
        self.assertEqual(answer_question(self.q, self.tv, self.r, None).status, "passages_only")

    def test_rewrite_rejects_invented_numbers(self):
        elig, _ = extract_eligibility(self.tv)
        f = next(f for f in elig if f.key == "elig_1")
        bad = plain_language(MockLLM(lambda s, u, sc: {"plain_language": "You need 10 years experience.", "type": "mandatory"}), f)
        self.assertEqual(bad.value, f.value)
        self.assertEqual(bad.status, "needs manual verification")
        good = plain_language(MockLLM(lambda s, u, sc: {"plain_language": "You need 5 years of experience.", "type": "mandatory"}), f)
        self.assertEqual(good.source, "llm")
        self.assertEqual(good.meta["original"], f.value)


if __name__ == "__main__":
    unittest.main()

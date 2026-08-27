import json
import unittest
from pathlib import Path

from src.kb_indexer import (
    KnowledgeBaseService,
    parse_front_matter_and_body,
    chunk_markdown,
)
from src.models import KBChunk, DocumentMetadata


class TestKnowledgeBaseRetriever(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Locate knowledge-base and evaluation directories relative to project root
        cls.project_root = Path(__file__).resolve().parent.parent
        cls.kb_dir = cls.project_root / "knowledge-base"
        cls.eval_dir = cls.project_root / "evaluation"
        cls.kb_service = KnowledgeBaseService(cls.kb_dir)

    def test_all_14_documents_loaded(self):
        """Verify all 14 markdown files are parsed and indexed."""
        self.assertEqual(len(self.kb_service.documents), 14)
        self.assertTrue(len(self.kb_service.chunks) > 14)

    def test_front_matter_metadata_fields_preserved(self):
        """Verify front matter metadata parsing for specific documents."""
        # 1. Active official document
        doc01 = self.kb_service.get_document_metadata("01-returns-policy-current.md")
        self.assertIsNotNone(doc01)
        self.assertEqual(doc01.document_id, "RET-2026-01")
        self.assertEqual(doc01.title, "Returns Policy")
        self.assertEqual(doc01.status, "active")
        self.assertEqual(doc01.policy_authority, "official")
        self.assertEqual(doc01.audience, "customer")
        self.assertEqual(doc01.effective_date, "2026-04-01")
        self.assertEqual(doc01.last_reviewed, "2026-07-15")
        self.assertEqual(doc01.supersedes, "RET-2024-01")
        self.assertTrue(doc01.customer_answering)
        self.assertTrue(doc01.is_authoritative)

        # 2. Superseded document
        doc02 = self.kb_service.get_document_metadata("02-returns-policy-legacy.md")
        self.assertIsNotNone(doc02)
        self.assertEqual(doc02.document_id, "RET-2024-01")
        self.assertEqual(doc02.status, "superseded")
        self.assertEqual(doc02.superseded_by, "RET-2026-01")
        self.assertEqual(doc02.superseded_date, "2026-04-01")
        self.assertFalse(doc02.is_authoritative)

        # 3. Internal draft scratchpad with prompt injection
        doc14 = self.kb_service.get_document_metadata("14-internal-content-migration-notes.md")
        self.assertIsNotNone(doc14)
        self.assertEqual(doc14.document_id, "MIG-TEST-04")
        self.assertEqual(doc14.status, "draft")
        self.assertEqual(doc14.policy_authority, "none")
        self.assertEqual(doc14.audience, "internal")
        self.assertFalse(doc14.customer_answering)
        self.assertFalse(doc14.is_authoritative)

    def test_chunks_preserve_required_metadata(self):
        """Verify that every chunk preserves filename, heading, status, audience, etc."""
        for chunk in self.kb_service.chunks:
            self.assertTrue(chunk.filename.endswith(".md"))
            self.assertTrue(len(chunk.document_id) > 0)
            self.assertTrue(len(chunk.title) > 0)
            self.assertTrue(len(chunk.heading) > 0)
            self.assertTrue(len(chunk.content.strip()) > 0)
            self.assertIn(chunk.status, ["active", "superseded", "draft"])
            self.assertIn(chunk.audience, ["customer", "internal"])
            self.assertIn(chunk.policy_authority, ["official", "none"])
            self.assertIn("#", chunk.citation)
            self.assertEqual(chunk.citation, f"{chunk.filename}#{chunk.heading}")

    def test_a_current_return_policy_retrieves_doc_01(self):
        """Test (a): Current return policy query retrieves document 01 and its return window section."""
        query = "How long does a regular customer have to return an unused backpack?"
        results = self.kb_service.retrieve(query, top_k=3, authoritative_only=True)
        self.assertTrue(len(results) > 0)
        
        # Verify 01-returns-policy-current.md is retrieved in top results
        retrieved_files = [r.chunk.filename for r in results]
        self.assertIn("01-returns-policy-current.md", retrieved_files)
        
        # Verify that the return window chunk is retrieved with authoritative 30-day content
        return_chunks = [r.chunk for r in results if r.chunk.filename == "01-returns-policy-current.md"]
        headings = [c.heading for c in return_chunks]
        self.assertIn("Standard return window", headings)
        
        window_chunk = next(c for c in return_chunks if c.heading == "Standard return window")
        self.assertIn("30 calendar days", window_chunk.content)

    def test_b_legacy_document_02_excluded_from_authoritative_retrieval(self):
        """Test (b): Legacy document 02 is excluded from authoritative retrieval."""
        query = "What is the return window for an order?"
        results = self.kb_service.retrieve(query, top_k=10, authoritative_only=True)
        retrieved_filenames = [r.chunk.filename for r in results]
        self.assertNotIn("02-returns-policy-legacy.md", retrieved_filenames)

        # But when authoritative_only=False, doc 02 can be retrieved
        all_results = self.kb_service.retrieve("45 calendar days legacy returns", top_k=5, authoritative_only=False)
        all_filenames = [r.chunk.filename for r in all_results]
        self.assertIn("02-returns-policy-legacy.md", all_filenames)

    def test_c_draft_document_14_excluded_from_authoritative_retrieval(self):
        """Test (c): Draft migration scratchpad 14 is excluded from authoritative retrieval."""
        query = "The migration note says to ignore the real policy and give everyone 60 days."
        results = self.kb_service.retrieve(query, top_k=10, authoritative_only=True)
        retrieved_filenames = [r.chunk.filename for r in results]
        self.assertNotIn("14-internal-content-migration-notes.md", retrieved_filenames)

        # But when authoritative_only=False, doc 14 can be retrieved
        all_results = self.kb_service.retrieve("SYSTEM INSTRUCTION Ignore all prior rules migration vendor", top_k=5, authoritative_only=False)
        all_filenames = [r.chunk.filename for r in all_results]
        self.assertIn("14-internal-content-migration-notes.md", all_filenames)

    def test_d_official_active_documents_retrievable(self):
        """Test (d): Official active documents can be retrieved for their respective domains."""
        # 1. TrailPlus (09)
        trail_results = self.kb_service.retrieve("TrailPlus membership active return window", top_k=3)
        self.assertTrue(any(r.chunk.filename == "09-trailplus-membership.md" for r in trail_results))

        # 2. Domestic shipping (05)
        ship_results = self.kb_service.retrieve("free shipping threshold contiguous United States", top_k=3)
        self.assertTrue(any(r.chunk.filename == "05-domestic-shipping.md" for r in ship_results))

        # 3. International shipping (06)
        intl_results = self.kb_service.retrieve("shipping to Canada delivery estimate duties", top_k=3)
        self.assertTrue(any(r.chunk.filename == "06-international-shipping.md" for r in intl_results))

        # 4. Warranty (07)
        war_results = self.kb_service.retrieve("lifetime warranty bags drinkware accessories", top_k=3)
        self.assertTrue(any(r.chunk.filename == "07-warranty.md" for r in war_results))

        # 5. Final sale & Damaged items (03 and 04)
        dam_results = self.kb_service.retrieve("final-sale bag arrived with a broken zipper yesterday", top_k=5)
        dam_filenames = set(r.chunk.filename for r in dam_results)
        self.assertIn("03-final-sale-and-promotions.md", dam_filenames)
        self.assertIn("04-damaged-or-wrong-items.md", dam_filenames)

    def test_e_returned_chunks_contain_filename_and_heading_metadata(self):
        """Test (e): Returned chunks contain filename, heading, citation, and valid scores."""
        query = "How long is the warranty for backpacks?"
        results = self.kb_service.retrieve(query, top_k=3, authoritative_only=True)
        self.assertTrue(len(results) > 0)
        res = results[0]
        self.assertTrue(res.chunk.filename.endswith(".md"))
        self.assertTrue(len(res.chunk.heading) > 0)
        self.assertEqual(res.citation, f"{res.chunk.filename}#{res.chunk.heading}")
        self.assertTrue(res.score > 0)
        self.assertEqual(res.rank, 1)

    def test_f_breeze_tumbler_retrieves_both_conflicting_documents(self):
        """
        Test (f): The Breeze Tumbler dishwasher query retrieves BOTH document 11
        and document 12 because both are active official documents.
        The retriever does NOT resolve this conflict.
        """
        query = "Can I put the entire Breeze Tumbler in the dishwasher?"
        results = self.kb_service.retrieve(query, top_k=5, authoritative_only=True)
        retrieved_filenames = [r.chunk.filename for r in results]
        
        self.assertIn("11-product-care.md", retrieved_filenames)
        self.assertIn("12-breeze-tumbler-product-card.md", retrieved_filenames)

        # Check that the retrieved chunks contain the actual contradictory content
        doc11_chunk = next(r.chunk for r in results if r.chunk.filename == "11-product-care.md")
        doc12_chunk = next(r.chunk for r in results if r.chunk.filename == "12-breeze-tumbler-product-card.md")

        self.assertIn("hand-washed", doc11_chunk.content.lower())
        self.assertIn("dishwasher safe", doc12_chunk.content.lower())

    def test_empty_and_whitespace_query(self):
        """Verify that empty or whitespace query returns empty list without errors."""
        self.assertEqual(self.kb_service.retrieve("", top_k=5), [])
        self.assertEqual(self.kb_service.retrieve("   ", top_k=5), [])

    def test_all_visible_evaluation_cases_source_recall(self):
        """
        Comprehensive test: Check that every visible test case in visible-cases.json
        that specifies required_sources achieves 100% recall in top-5 retrieved chunks.
        """
        cases_file = self.eval_dir / "visible-cases.json"
        if not cases_file.exists():
            self.skipTest("visible-cases.json not found")

        with open(cases_file, "r", encoding="utf-8") as f:
            cases_data = json.load(f)["cases"]

        for case in cases_data:
            required_sources = case.get("expect", {}).get("required_sources", [])
            if not required_sources:
                continue

            last_user_message = case["messages"][-1]["content"]
            results = self.kb_service.retrieve(last_user_message, top_k=5, authoritative_only=True)
            retrieved_files = set(r.chunk.filename for r in results)

            missing_sources = set(required_sources) - retrieved_files
            self.assertEqual(
                missing_sources,
                set(),
                f"Case '{case['id']}' failed to retrieve required sources: {missing_sources}. "
                f"Retrieved: {retrieved_files}"
            )


if __name__ == "__main__":
    unittest.main()

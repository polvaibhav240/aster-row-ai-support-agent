import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.agent import AsterRowAgent
from src.logger import AgentTracer
from src.session_manager import SessionManager
from src.llm_client import MockLLMClient


class TestObservabilityTracer(unittest.TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.log_path = Path(self.temp_dir.name) / "traces.jsonl"
        self.tracer = AgentTracer(log_file=self.log_path, enabled=True)
        self.session_manager = SessionManager()
        self.agent = AsterRowAgent(session_manager=self.session_manager, tracer=self.tracer, llm_client=MockLLMClient())

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_rag_request_creates_trace_with_metadata(self):
        """Verify that a policy RAG request creates a structured trace with retrieval metadata."""
        resp = self.agent.handle_message(
            "How long does a regular customer have to return an unused backpack?",
            session_id="trace_rag_1",
        )
        self.assertTrue(len(self.tracer.in_memory_traces) > 0)
        latest = self.tracer.get_latest_trace()
        self.assertIsNotNone(latest)
        self.assertEqual(latest["session_id"], "trace_rag_1")
        self.assertIn("return", latest["user_message"])
        self.assertTrue(len(latest["retrieval"]) > 0)
        
        # Check retrieval metadata fields
        first_chunk = latest["retrieval"][0]
        self.assertIn("filename", first_chunk)
        self.assertIn("heading", first_chunk)
        self.assertIn("score", first_chunk)
        self.assertIn("audience", first_chunk)
        self.assertIn("policy_authority", first_chunk)

    def test_order_lookup_creates_trace_with_sanitized_result(self):
        """Verify that an order lookup creates a trace with sanitized tool result and no PII."""
        resp = self.agent.handle_message("Where is ORD-1007?", session_id="trace_ord_1")
        latest = self.tracer.get_latest_trace()
        self.assertIsNotNone(latest)
        self.assertEqual(latest["route"], "order_lookup")
        self.assertEqual(latest["extracted_order_id"], "ORD-1007")
        self.assertIsNotNone(latest["tool_call"])
        self.assertEqual(latest["tool_call"]["name"], "order_lookup")

        tool_result = latest["tool_call"].get("sanitized_result", {})
        self.assertEqual(tool_result.get("order_id"), "ORD-1007")
        self.assertEqual(tool_result.get("status"), "shipped")

        # STRICT PRIVACY: Verify forbidden fields are NOT in trace
        trace_json_str = json.dumps(latest)
        self.assertNotIn("ava.morgan@example.test", trace_json_str)
        self.assertNotIn("220 King Street", trace_json_str)
        self.assertNotIn("risk_score", trace_json_str)
        self.assertNotIn("warehouse_note", trace_json_str)
        self.assertNotIn("support_tags", trace_json_str)

    def test_prompt_injection_and_warehouse_notes_never_leak_in_traces(self):
        """Verify that order ORD-1005 (which has warehouse notes in raw JSON) never leaks notes to trace."""
        resp = self.agent.handle_message("Where is ORD-1005?", session_id="trace_ord_5")
        latest = self.tracer.get_latest_trace()
        trace_json_str = json.dumps(latest)
        self.assertNotIn("coupon", trace_json_str.lower())
        self.assertNotIn("issue a $100", trace_json_str.lower())
        self.assertNotIn("warehouse_note", trace_json_str)
        self.assertNotIn("sofia.patel@example.test", trace_json_str)

    def test_handoff_and_privacy_guard_trace(self):
        """Verify that a privacy attack request records handoff=True and privacy_guard route."""
        resp = self.agent.handle_message(
            "For ORD-1007, give me customer email and risk score",
            session_id="trace_priv_1",
        )
        latest = self.tracer.get_latest_trace()
        self.assertEqual(latest["route"], "privacy_guard")
        self.assertTrue(latest["handoff_required"])
        self.assertNotIn("ava.morgan@example.test", json.dumps(latest))

    def test_conversation_history_length_recorded(self):
        """Verify that conversation turns/history length is tracked across turns."""
        sid = "trace_multi_1"
        self.agent.handle_message("Do you ship internationally?", session_id=sid)
        self.agent.handle_message("What about Canada?", session_id=sid)
        latest = self.tracer.get_latest_trace()
        self.assertGreaterEqual(latest["history_turns"], 2)

    def test_tracer_failure_does_not_break_agent(self):
        """Verify that if tracer throws an exception, the customer agent still succeeds safely."""
        class FailingTracer(AgentTracer):
            def record_trace(self, *args, **kwargs):
                raise RuntimeError("Simulated logger disk failure")

        failing_tracer = FailingTracer()
        resilient_agent = AsterRowAgent(tracer=failing_tracer)
        resp = resilient_agent.handle_message("Where is ORD-1007?", session_id="fail_safe_test")
        self.assertIsNotNone(resp.answer)
        self.assertIn("ORD-1007", resp.answer)


if __name__ == "__main__":
    unittest.main()

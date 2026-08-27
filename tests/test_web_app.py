import unittest
import json
import threading
import urllib.request
import urllib.parse
from http.server import HTTPServer

from web_app import create_server


class TestSupportWebApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Start test web server on a test port
        cls.port = 8765
        cls.server = create_server(host="127.0.0.1", port=cls.port, force_mock=True)
        cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.server_thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_get_index_html(self):
        """Verify GET / serves the HTML customer support interface."""
        req = urllib.request.Request(f"{self.base_url}/")
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/html", resp.headers.get("Content-Type", ""))
            content = resp.read().decode("utf-8")
            self.assertIn("Aster & Row Support", content)
            self.assertIn("Quick Start", content) or self.assertIn("quick-start-box", content)

    def test_get_health_endpoint(self):
        """Verify GET /api/health returns valid status."""
        req = urllib.request.Request(f"{self.base_url}/api/health")
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data.get("status"), "ok")
            self.assertIn("app", data)

    def test_post_chat_policy_question(self):
        """Verify POST /api/chat handles policy queries and returns citations."""
        payload = json.dumps({
            "message": "How long does a regular customer have to return an unused backpack?",
            "session_id": "test_web_policy",
            "use_mock": True
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertIn("30 calendar days", data.get("answer", "").lower())
            self.assertTrue(len(data.get("citations", [])) > 0)
            self.assertFalse(data.get("handoff_required", True))

    def test_post_chat_order_lookup(self):
        """Verify POST /api/chat performs order lookups."""
        payload = json.dumps({
            "message": "Where is order ORD-1007 and when is it arriving?",
            "session_id": "test_web_order",
            "use_mock": True
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertIn("ORD-1007", data.get("answer", ""))
            self.assertIn("shipped", data.get("answer", "").lower())
            self.assertEqual(data.get("tool_used"), "order_lookup")

    def test_post_chat_conflict_handoff(self):
        """Verify POST /api/chat flags handoff on source contradictions."""
        payload = json.dumps({
            "message": "Can I put the whole Breeze Tumbler in the dishwasher?",
            "session_id": "test_web_conflict",
            "use_mock": True
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data.get("handoff_required", False))
            self.assertIn("11-product-care.md#Breeze Tumbler", data.get("citations", []))
            self.assertIn("12-breeze-tumbler-product-card.md#Cleaning", data.get("citations", []))

    def test_post_session_reset(self):
        """Verify POST /api/reset clears conversation memory."""
        session_id = "test_web_reset_session"
        # Turn 1: Lookup order
        payload1 = json.dumps({
            "message": "Where is ORD-1007?",
            "session_id": session_id,
            "use_mock": True
        }).encode("utf-8")
        req1 = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload1,
            headers={"Content-Type": "application/json"}
        )
        urllib.request.urlopen(req1)

        # Reset session
        payload_reset = json.dumps({"session_id": session_id}).encode("utf-8")
        req_reset = urllib.request.Request(
            f"{self.base_url}/api/reset",
            data=payload_reset,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req_reset) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data.get("status"), "cleared")


if __name__ == "__main__":
    unittest.main()

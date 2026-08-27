import os
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional


class AgentTracer:
    """
    Structured JSON Lines logger and tracer for Aster & Row customer support agent.
    Captures end-to-end request observability while enforcing strict privacy rules.
    """

    def __init__(
        self,
        log_file: Optional[Path] = None,
        enabled: Optional[bool] = None,
    ):
        project_root = Path(__file__).resolve().parent.parent
        self.log_file = log_file or (project_root / "logs" / "traces.jsonl")
        
        if enabled is not None:
            self._enabled = enabled
        else:
            self._enabled = os.environ.get("DEBUG_MODE", "").lower() in ("true", "1", "yes") or \
                           os.environ.get("DEBUG", "").lower() in ("true", "1", "yes") or \
                           os.environ.get("LOG_LEVEL", "").upper() == "DEBUG"

        self.in_memory_traces: List[Dict[str, Any]] = []

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def enable(self) -> None:
        self._enabled = True

    def disable(self) -> None:
        self._enabled = False

    def clear_memory(self) -> None:
        self.in_memory_traces.clear()

    def get_latest_trace(self) -> Optional[Dict[str, Any]]:
        return self.in_memory_traces[-1] if self.in_memory_traces else None

    def record_trace(
        self,
        session_id: str,
        user_message: str,
        route: str,
        extracted_order_id: Optional[str] = None,
        retrieval: Optional[List[Dict[str, Any]]] = None,
        tool_call: Optional[Dict[str, Any]] = None,
        citations: Optional[List[str]] = None,
        handoff_required: bool = False,
        final_response: str = "",
        conversation_history_length: int = 0,
        errors: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Constructs, sanitizes, and records a structured request trace.
        Catches any exception so tracing failures never interrupt customer responses.
        """
        try:
            timestamp = datetime.now(timezone.utc).isoformat()
            
            raw_trace = {
                "timestamp": timestamp,
                "session_id": session_id,
                "user_message": user_message,
                "history_turns": conversation_history_length,
                "route": route,
                "extracted_order_id": extracted_order_id,
                "retrieval": retrieval or [],
                "tool_call": tool_call,
                "citations": citations or [],
                "handoff_required": handoff_required,
                "final_response": final_response,
                "errors": errors or [],
            }

            # Enforce privacy scrubbing on trace data
            sanitized_trace = self._sanitize_trace(raw_trace)

            # Store in memory
            self.in_memory_traces.append(sanitized_trace)

            # Write to JSONL log file if debug enabled
            if self._enabled and self.log_file:
                self.log_file.parent.mkdir(parents=True, exist_ok=True)
                with open(self.log_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(sanitized_trace, ensure_ascii=False) + "\n")

            return sanitized_trace

        except Exception as e:
            # Observability logging should never crash user-facing agent
            return None

    def _sanitize_trace(self, data: Any) -> Any:
        """
        Deep recursive sanitizer ensuring no customer PII, internal notes,
        risk scores, or API secrets can ever leak into traces.
        """
        forbidden_keys = {
            "email", "customer_email", "address", "shipping_address", "customer_address",
            "risk_score", "warehouse_note", "support_tags", "internal_note", "internal",
            "api_key", "secret", "gemini_api_key", "system_prompt"
        }

        if isinstance(data, dict):
            cleaned = {}
            for k, v in data.items():
                if k.lower() in forbidden_keys:
                    continue  # Strip forbidden key entirely
                cleaned[k] = self._sanitize_trace(v)
            return cleaned
        elif isinstance(data, list):
            return [self._sanitize_trace(item) for item in data]
        elif isinstance(data, str):
            # Redact email addresses if present in text
            sanitized_str = re.sub(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "[REDACTED_EMAIL]", data)
            # Redact API keys if present
            sanitized_str = re.sub(r"AIza[0-9A-Za-z-_]{35}", "[REDACTED_API_KEY]", sanitized_str)
            return sanitized_str
        else:
            return data


# Default tracer instance
_default_tracer: Optional[AgentTracer] = None


def get_tracer() -> AgentTracer:
    global _default_tracer
    if _default_tracer is None:
        _default_tracer = AgentTracer()
    return _default_tracer

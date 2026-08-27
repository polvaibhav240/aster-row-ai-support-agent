from dataclasses import dataclass, field
from typing import Dict, List, Optional
from src.models import ChatMessage


@dataclass
class SessionState:
    session_id: str
    messages: List[ChatMessage] = field(default_factory=list)
    active_order_id: Optional[str] = None
    last_topic: Optional[str] = None


class SessionManager:
    """
    Manages in-memory multi-turn conversation sessions.
    Maintains a sliding window to avoid carrying stale details indefinitely.
    """

    def __init__(self, max_history_messages: int = 8):
        self.max_history_messages = max_history_messages
        self._sessions: Dict[str, SessionState] = {}

    def get_or_create_session(self, session_id: str) -> SessionState:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionState(session_id=session_id)
        return self._sessions[session_id]

    def add_user_message(self, session_id: str, content: str) -> None:
        session = self.get_or_create_session(session_id)
        session.messages.append(ChatMessage(role="user", content=content))
        # Keep within max window
        if len(session.messages) > self.max_history_messages:
            session.messages = session.messages[-self.max_history_messages:]

    def add_assistant_message(self, session_id: str, content: str) -> None:
        session = self.get_or_create_session(session_id)
        session.messages.append(ChatMessage(role="assistant", content=content))
        if len(session.messages) > self.max_history_messages:
            session.messages = session.messages[-self.max_history_messages:]

    def get_history(self, session_id: str) -> List[ChatMessage]:
        session = self.get_or_create_session(session_id)
        return list(session.messages)

    def get_active_order_id(self, session_id: str) -> Optional[str]:
        session = self.get_or_create_session(session_id)
        return session.active_order_id

    def set_active_order_id(self, session_id: str, order_id: Optional[str]) -> None:
        session = self.get_or_create_session(session_id)
        session.active_order_id = order_id

    def clear_session(self, session_id: str) -> None:
        if session_id in self._sessions:
            del self._sessions[session_id]

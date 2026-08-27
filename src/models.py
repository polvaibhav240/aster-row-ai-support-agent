from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List


@dataclass
class DocumentMetadata:
    """Represents front matter metadata parsed from a knowledge base document."""
    document_id: str
    title: str
    status: str
    effective_date: Optional[str] = None
    last_reviewed: Optional[str] = None
    audience: str = "customer"
    policy_authority: str = "official"
    supersedes: Optional[str] = None
    superseded_by: Optional[str] = None
    superseded_date: Optional[str] = None
    customer_answering: bool = True
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_authoritative(self) -> bool:
        """
        Check if document is authoritative for customer answers.
        Must be:
          - status == 'active'
          - policy_authority == 'official'
          - customer_answering is True
        """
        return (
            self.status.lower() == "active"
            and self.policy_authority.lower() == "official"
            and self.customer_answering is not False
        )


@dataclass
class KBChunk:
    """Represents an indexed section chunk from a knowledge base document."""
    chunk_id: str
    filename: str
    document_id: str
    title: str
    heading: str
    content: str
    status: str
    audience: str
    policy_authority: str
    customer_answering: bool = True
    effective_date: Optional[str] = None
    last_reviewed: Optional[str] = None
    supersedes: Optional[str] = None
    superseded_by: Optional[str] = None
    superseded_date: Optional[str] = None

    @property
    def citation(self) -> str:
        """Formatted citation source string: filename#heading"""
        return f"{self.filename}#{self.heading}"

    @property
    def searchable_text(self) -> str:
        """Text used for keyword/BM25 indexing combining title, heading, and body."""
        return f"{self.title}\n{self.heading}\n{self.content}"

    @property
    def is_authoritative(self) -> bool:
        """Returns True if this chunk comes from an authoritative document."""
        return (
            self.status.lower() == "active"
            and self.policy_authority.lower() == "official"
            and self.customer_answering is not False
        )


@dataclass
class RetrievalResult:
    """Result of a knowledge base retrieval query."""
    chunk: KBChunk
    score: float
    rank: int

    @property
    def citation(self) -> str:
        return self.chunk.citation


@dataclass
class OrderItem:
    """Represents a customer-safe item in an order."""
    name: str
    quantity: int
    final_sale: bool
    sku: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "quantity": self.quantity,
            "final_sale": self.final_sale,
            "sku": self.sku,
        }


@dataclass
class SanitizedOrder:
    """
    Represents an order with all PII and internal fields stripped.
    Applies status rules (e.g. suppressed carrier/ETA for cancelled/returned orders).
    """
    order_id: str
    membership_tier: str
    items: List[OrderItem]
    placed_at: str
    status: str
    status_updated_at: str
    shipped_at: Optional[str] = None
    delivered_at: Optional[str] = None
    carrier: Optional[str] = None
    tracking_number: Optional[str] = None
    estimated_delivery: Optional[str] = None
    customer_safe_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "order_id": self.order_id,
            "membership_tier": self.membership_tier,
            "items": [item.to_dict() for item in self.items],
            "placed_at": self.placed_at,
            "status": self.status,
            "status_updated_at": self.status_updated_at,
            "shipped_at": self.shipped_at,
            "delivered_at": self.delivered_at,
            "carrier": self.carrier,
            "tracking_number": self.tracking_number,
            "estimated_delivery": self.estimated_delivery,
            "customer_safe_message": self.customer_safe_message,
        }


@dataclass
class OrderLookupResponse:
    """Structured response from the order lookup tool."""
    success: bool
    order: Optional[SanitizedOrder] = None
    error: Optional[str] = None
    message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "order": self.order.to_dict() if self.order else None,
            "error": self.error,
            "message": self.message,
        }


@dataclass
class ChatMessage:
    """Single turn message in conversation history."""
    role: str  # 'user' or 'assistant'
    content: str


@dataclass
class AgentResponse:
    """Structured output returned by the Aster & Row support agent."""
    answer: str
    citations: List[str] = field(default_factory=list)
    handoff_required: bool = False
    tool_used: Optional[str] = None
    retrieved_sources: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "citations": self.citations,
            "handoff_required": self.handoff_required,
            "tool_used": self.tool_used,
            "retrieved_sources": self.retrieved_sources,
            "error": self.error,
        }

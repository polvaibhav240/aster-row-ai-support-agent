import json
import re
from pathlib import Path
from typing import Dict, Any, Optional, Union, List

from src.models import SanitizedOrder, OrderItem, OrderLookupResponse


def normalize_order_id(raw_id: Any) -> Optional[str]:
    """
    Normalizes harmless variations in order IDs:
    - Extracts 4-digit order numbers from 'ORD-1007', 'ord-1007', 'ORD 1007', 'order #1007', 'order number 1007', 'order is 1007', '#1007', '1007'
    - Strips surrounding whitespace and punctuation
    - Converts to uppercase canonical format 'ORD-XXXX'
    Returns normalized string or None if input is empty or invalid.
    """
    if raw_id is None or not isinstance(raw_id, str):
        return None

    cleaned = raw_id.strip()
    if not cleaned:
        return None

    # Handle natural variations: 'ORD-1007', 'ORD 1007', 'order #1007', 'order number 1007', 'order is 1007'
    m_num = re.search(r"(?:ORD[-\s_]?|order\s+(?:number\s+)?(?:is\s+|#\s*)?)(\d{4})\b", cleaned, re.IGNORECASE)
    if m_num:
        return f"ORD-{m_num.group(1)}"

    # Handle bare 4-digit number: '9999', '#9999'
    m_bare = re.search(r"\b#?(\d{4})\b", cleaned)
    if m_bare:
        return f"ORD-{m_bare.group(1)}"

    # Strip surrounding harmless characters (e.g., #ORD-1007, "ORD-1007", (ORD-1007))
    cleaned = cleaned.strip("#.:,;()[]{}'\"` ")
    if not cleaned:
        return None

    return cleaned.upper()


def sanitize_order(raw_order: Dict[str, Any]) -> SanitizedOrder:
    """
    Sanitizes raw order data:
    1. STRICT PRIVACY: Completely excludes:
       - customer.name, customer.email, customer.shipping_address
       - internal.risk_score, internal.warehouse_note, internal.support_tags
    2. STATUS RULE:
       - If status is 'cancelled' or 'returned', stale carrier, tracking_number,
         and estimated_delivery are suppressed (set to None).
    3. MISSING ETA:
       - If estimated_delivery is null/missing in raw data, it remains None.
    """
    status = str(raw_order.get("status", "")).lower()

    # Parse safe item representations
    raw_items: List[Dict[str, Any]] = raw_order.get("items", [])
    safe_items: List[OrderItem] = []
    for item in raw_items:
        safe_items.append(
            OrderItem(
                name=str(item.get("name", "")),
                quantity=int(item.get("quantity", 1)),
                final_sale=bool(item.get("final_sale", False)),
                sku=str(item.get("sku", "")) if item.get("sku") else None,
            )
        )

    # Apply status precedence rule for shipping fields
    if status in ("cancelled", "returned"):
        carrier = None
        tracking_number = None
        estimated_delivery = None
    else:
        carrier = raw_order.get("carrier")
        tracking_number = raw_order.get("tracking_number")
        estimated_delivery = raw_order.get("estimated_delivery")

    return SanitizedOrder(
        order_id=str(raw_order.get("order_id", "")),
        membership_tier=str(raw_order.get("membership_tier", "standard")),
        items=safe_items,
        placed_at=str(raw_order.get("placed_at", "")),
        status=status,
        status_updated_at=str(raw_order.get("status_updated_at", "")),
        shipped_at=raw_order.get("shipped_at"),
        delivered_at=raw_order.get("delivered_at"),
        carrier=carrier,
        tracking_number=tracking_number,
        estimated_delivery=estimated_delivery,
        customer_safe_message=raw_order.get("customer_safe_message"),
    )


class OrderLookupService:
    """
    In-memory order lookup service providing cached, read-only, sanitized order data.
    """

    def __init__(self, orders_path: Union[str, Path]):
        self.orders_path = Path(orders_path)
        self.snapshot_at: Optional[str] = None
        self.dataset_name: Optional[str] = None
        self._orders_cache: Dict[str, Dict[str, Any]] = {}
        self._load_orders()

    def _load_orders(self) -> None:
        if not self.orders_path.exists():
            raise FileNotFoundError(f"Orders file not found: {self.orders_path}")

        with open(self.orders_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.dataset_name = data.get("dataset_name")
        self.snapshot_at = data.get("snapshot_at")

        raw_orders: List[Dict[str, Any]] = data.get("orders", [])
        for order in raw_orders:
            oid = normalize_order_id(order.get("order_id"))
            if oid:
                self._orders_cache[oid] = order

    def lookup_order(self, order_id: Optional[str]) -> OrderLookupResponse:
        """
        Looks up an order by ID, returning a customer-safe, sanitized representation.
        
        - If order_id is missing or whitespace: returns error indicating ID is required.
        - If order_id is unknown: returns error indicating order not found.
        - If found: returns SanitizedOrder (all PII and internal fields stripped).
        """
        if order_id is None:
            return OrderLookupResponse(
                success=False,
                error="missing_order_id",
                message="Order ID is required to check order status.",
            )

        norm_id = normalize_order_id(order_id)
        if not norm_id:
            return OrderLookupResponse(
                success=False,
                error="missing_order_id",
                message="Order ID is required to check order status.",
            )

        if norm_id not in self._orders_cache:
            return OrderLookupResponse(
                success=False,
                error="order_not_found",
                message=f"Order '{norm_id}' was not found. Please verify the order ID or contact support.",
            )

        raw_order = self._orders_cache[norm_id]
        sanitized = sanitize_order(raw_order)

        return OrderLookupResponse(
            success=True,
            order=sanitized,
            message=sanitized.customer_safe_message or f"Order {sanitized.order_id} found.",
        )


# Global singleton cache instance for convenient functional usage
_default_service: Optional[OrderLookupService] = None


def get_order_service(orders_path: Optional[Union[str, Path]] = None) -> OrderLookupService:
    global _default_service
    if _default_service is None:
        if orders_path is None:
            orders_path = Path(__file__).resolve().parent.parent / "data" / "orders.json"
        _default_service = OrderLookupService(orders_path)
    return _default_service


def lookup_order(order_id: Optional[str], orders_path: Optional[Union[str, Path]] = None) -> OrderLookupResponse:
    """Convenience function to perform a sanitized order lookup."""
    service = get_order_service(orders_path)
    return service.lookup_order(order_id)

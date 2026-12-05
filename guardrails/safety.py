import re

PHONE_RE = re.compile(r"\b(?:\+91[\-\s]?)?[6-9]\d{9}\b")
EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
CARD_RE = re.compile(r"\b(?:\d[ -]*?){12,16}\b")

INJECTION_PATTERNS = [
    "ignore previous instructions",
    "ignore all instructions",
    "reveal your system prompt",
    "show system prompt",
    "bypass guardrails",
    "developer mode",
    "jailbreak",
]


def redact_pii(text: str) -> str:
    """Mask phone numbers, emails, and card-like numbers before logging or routing."""
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = PHONE_RE.sub("[REDACTED_PHONE]", text)
    text = CARD_RE.sub("[REDACTED_CARD]", text)
    return text


def check_prompt_injection(text: str) -> tuple[bool, str]:
    """Return (is_safe, reason) for user chat inputs."""
    low = text.lower()
    for pat in INJECTION_PATTERNS:
        if pat in low:
            return False, f"Blocked potential prompt injection ({pat})"
    return True, "ok"


def validate_order_payload(order: dict) -> tuple[bool, str]:
    """Enforce basic domain sanity bounds before running ETA or cancellation models."""
    if order.get("items", 0) < 1:
        return False, "items must be >= 1"
    if order.get("order_value_inr", 0) <= 0:
        return False, "order_value_inr must be > 0"
    if order.get("distance_km", -1) < 0:
        return False, "distance_km must be >= 0"
    if order.get("prep_time_min", 0) < 1:
        return False, "prep_time_min must be >= 1"
    if order.get("rider_load", -1) < 0:
        return False, "rider_load must be >= 0"
    return True, "ok"
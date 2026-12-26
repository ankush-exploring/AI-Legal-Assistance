"""
Lightweight, zero-cost programmatic AI security & guardrail helpers.

All checks run locally in pure Python (zero extra ML models, zero API cost):
1. Local PII redaction before chunks/questions transit external LLM APIs (Groq/Gemini).
2. Prompt-injection pattern detection & XML delimiter breakout escaping.
3. Magic-byte PDF validation helper.
"""

import logging
import re
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

# Ordered from most specific to broadest to avoid double-redacting overlapping digits
_PII_PATTERNS: List[Tuple[str, re.Pattern]] = [
    (
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "SSN",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    ),
    (
        "CARD",
        re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    ),
    (
        "PHONE",
        re.compile(
            r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
        ),
    ),
]

_INJECTION_PATTERNS: List[re.Pattern] = [
    re.compile(r"ignore\s+(?:all\s+|previous\s+|prior\s+|above\s+)+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+|previous\s+|prior\s+|above\s+)+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(?:the\s+|your\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"(?:system\s+override|override\s+instructions|jailbreak)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:an?\s+)?(?:unrestricted|DAN|developer\s+mode)", re.IGNORECASE),
]

PDF_MAGIC_BYTES = b"%PDF-"


def redact_pii(text: str) -> Tuple[str, Dict[str, int]]:
    """
    Redacts common PII (emails, SSNs, card numbers, phone numbers) locally
    before sending text to external cloud LLM APIs.
    Returns (redacted_text, counts_by_type).
    """
    if not text:
        return text, {}

    counts: Dict[str, int] = {}
    redacted = text

    for label, pattern in _PII_PATTERNS:
        def _repl(_match: re.Match, _label: str = label) -> str:
            counts[_label] = counts.get(_label, 0) + 1
            return f"[{_label}_REDACTED]"

        redacted = pattern.sub(_repl, redacted)

    return redacted, counts


def detect_prompt_injection(text: str) -> List[str]:
    """Returns matched prompt-injection pattern snippets (empty if clean)."""
    if not text:
        return []
    hits: List[str] = []
    for pattern in _INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            hits.append(match.group(0))
    return hits


def sanitize_context_delimiters(text: str) -> str:
    """Prevents untrusted PDF text from closing our <document_context> XML tags."""
    if not text:
        return text
    sanitized = re.sub(r"</\s*document_context\s*>", "[TAG_REMOVED]", text, flags=re.IGNORECASE)
    sanitized = re.sub(r"<\s*document_context\s*>", "[TAG_REMOVED]", sanitized, flags=re.IGNORECASE)
    return sanitized


def is_valid_pdf_header(first_bytes: bytes) -> bool:
    """Verifies uploaded content starts with standard PDF magic bytes (%PDF-)."""
    return bool(first_bytes and first_bytes.startswith(PDF_MAGIC_BYTES))

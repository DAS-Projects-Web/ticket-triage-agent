"""Mask personal data before a ticket reaches the model or any log.

Covers emails, phone numbers and full card numbers. The last 4 digits of a card ("card ending 4417")
are left alone: support teams use them to find a payment, and they can't be used to charge a card.
"""
import re

PATTERNS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}\b")),
]


def redact(text):
    """Return (redacted_text, {"EMAIL": 1, ...}) with each match replaced by [EMAIL] etc."""
    found = {}
    for label, pattern in PATTERNS:
        text, n = pattern.subn(f"[{label}]", text)
        if n:
            found[label] = found.get(label, 0) + n
    return text, found

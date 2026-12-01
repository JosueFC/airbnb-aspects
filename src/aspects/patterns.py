"""Regex patterns for auto-generated Airbnb reviews (cancellations).

Every pattern here is a starting point and must be verified against the top-frequent-strings
table in ``docs/eda_<city>.md`` before use. Replace or extend this list by hand after
looking at the data.
"""

from __future__ import annotations

import re

# TODO-verify: all patterns below are unverified guesses at Airbnb's automated posting text.
CANCELLATION_PATTERNS: list[str] = [
    # English
    # TODO-verify
    r"(?i)\bthe (host|reservation) (was )?(canceled|cancelled)\b.*\bbefore arrival\b",
    r"(?i)\bthis is an automated posting\b",  # TODO-verify
    # Spanish
    r"(?i)\bel anfitri[oó]n cancel[oó] (esta|la) reserva(ci[oó]n)?\b",  # TODO-verify
    r"(?i)\besta es una publicaci[oó]n autom[aá]tica\b",  # TODO-verify
    r"(?i)\bla reserva(ci[oó]n)? fue cancelada\b",  # TODO-verify
]


def compile_patterns(patterns: list[str] | None = None) -> list[re.Pattern[str]]:
    """Compile the patterns (defaults to CANCELLATION_PATTERNS)."""
    return [re.compile(p) for p in (CANCELLATION_PATTERNS if patterns is None else patterns)]


def is_cancellation(text: str, compiled: list[re.Pattern[str]] | None = None) -> bool:
    """True if any cancellation pattern matches the text."""
    return any(p.search(text) for p in (compiled or compile_patterns()))

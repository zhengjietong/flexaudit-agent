"""Numeric guard: the anti-hallucination layer.

The report draft (template or LLM-written) may only contain numbers
that match a computed fact, within rounding tolerance. Any other
number is treated as a hallucination: the draft is rejected, the
rejection is written to the trace, and a verified template report is
emitted instead.
"""
from __future__ import annotations

import re

# Standalone numbers only: digits glued to letters (CO2, v2) are not claims.
_NUMBER = re.compile(r"(?<![A-Za-z0-9])-?\d[\d,]*\.?\d*(?![A-Za-z])")


def extract_numbers(text: str) -> list[float]:
    out = []
    for tok in _NUMBER.findall(text):
        try:
            out.append(float(tok.replace(",", "")))
        except ValueError:
            continue
    return out


def verify_numbers(text: str, facts: dict[str, float],
                   allowlist: set[float] | None = None) -> dict:
    """Check every number in ``text`` against computed ``facts``.

    A number passes if it matches some fact value within a tolerance
    that covers the rounding used when formatting (0.6% relative, or
    0.51 absolute for small values), or if it is allowlisted
    (e.g. the count of hours, percentages like 80% that restate a
    parameter already present in facts).
    """
    allow = allowlist or set()
    fact_values = [v for v in facts.values() if v is not None]
    checked, rejected = [], []
    for num in extract_numbers(text):
        if num in allow:
            checked.append(num)
            continue
        ok = any(abs(num - fv) <= max(0.51, abs(fv) * 0.006)
                 for fv in fact_values)
        (checked if ok else rejected).append(num)
    return {"passed": not rejected, "checked": checked, "rejected": rejected}

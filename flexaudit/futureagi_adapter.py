"""Optional Future AGI integration (evaluate / observe).

Per the official docs (docs.futureagi.com/docs/sdk, checked
2026-12-28): the Python Agent Learning Kit
(``pip install agent-learning-kit==0.3.8``) provides local evaluators
via ``fi.alk.evals.evaluate`` that need no API key, e.g.
``evaluate("contains", output=..., keyword=...)`` returning an object
with ``.passed``. Hosted Observe tracing additionally uses
``FI_API_KEY`` / ``FI_SECRET_KEY`` and an OTLP endpoint
(``FI_OTLP_ENDPOINT=https://api.futureagi.com/tracer/v1/traces``).

This adapter is strictly optional: if the kit is not installed, the
local guard + eval suite still run and the skip is recorded in the
trace. No account is created and no key is required to run FlexAudit.
"""
from __future__ import annotations

import os


def futureagi_eval(report_text: str, keyword: str) -> dict:
    """Run a Future AGI local 'contains' evaluation if available."""
    try:
        from fi.alk import evals  # type: ignore
    except Exception as exc:
        return {"status": "skipped",
                "reason": f"agent-learning-kit not installed ({type(exc).__name__})",
                "hint": "pip install agent-learning-kit==0.3.8"}
    try:
        result = evals.evaluate("contains", output=report_text, keyword=keyword)
        return {"status": "ran", "evaluator": "contains",
                "keyword": keyword, "passed": bool(result.passed)}
    except Exception as exc:
        return {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}


def observe_configured() -> bool:
    """True when hosted Observe export credentials are present."""
    return bool(os.environ.get("FI_API_KEY")
                and os.environ.get("FI_SECRET_KEY"))

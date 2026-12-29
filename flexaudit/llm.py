"""Optional LLM drafting layer (free-quota models only).

The LLM never computes anything. It receives the already-computed
facts and may only rephrase them; the numeric guard then verifies
every number in its draft before anything is shown. With no key
configured, a deterministic template produces the report and the
pipeline runs fully offline at zero cost.

Configuration is environment-only; no key is ever read from or
written to the repository:

    FLEXAUDIT_LLM_BASE_URL   OpenAI-compatible endpoint of your
                             free-quota provider (e.g. Tencent
                             Hunyuan or Google Gemini free tier)
    FLEXAUDIT_LLM_API_KEY    key for that endpoint
    FLEXAUDIT_LLM_MODEL      model name on that endpoint
"""
from __future__ import annotations

import json
import os
import urllib.request


def llm_configured() -> bool:
    return bool(os.environ.get("FLEXAUDIT_LLM_BASE_URL")
                and os.environ.get("FLEXAUDIT_LLM_API_KEY")
                and os.environ.get("FLEXAUDIT_LLM_MODEL"))


def draft_with_llm(facts: dict, timeout: float = 30.0) -> str:
    """Ask the configured model to phrase the facts. Raises on failure;
    the caller falls back to the template."""
    base = os.environ["FLEXAUDIT_LLM_BASE_URL"].rstrip("/")
    prompt = (
        "Write a short audit report (under 200 words) using ONLY the "
        "numbers in this JSON. Do not introduce any other number, do "
        "not round differently, do not invent causes.\n"
        + json.dumps(facts, ensure_ascii=False)
    )
    body = json.dumps({
        "model": os.environ["FLEXAUDIT_LLM_MODEL"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(
        base + "/chat/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + os.environ["FLEXAUDIT_LLM_API_KEY"]})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    return data["choices"][0]["message"]["content"]

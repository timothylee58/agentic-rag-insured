"""LLM-as-judge metrics in the style of RAGAS, without the extra dependency.

Assessment requirement: "explain test case build to assure quality" (answer quality, beyond retrieval).

faithfulness: share of the answer's claims that the cited context supports (catches hallucination).
relevancy: how directly the answer addresses the question, scaled to 0..1 (catches evasive or off-target answers).
"""
from __future__ import annotations

import json
import re

FAITHFULNESS = """Split the answer into individual factual claims. For each claim, decide whether the context supports it.
Return JSON {"claims": <number of claims>, "supported": <number supported by the context>}."""

RELEVANCY = """Rate how directly the answer addresses the question, ignoring whether it is true.
5 = fully answers it, 3 = partly, 1 = does not answer it. Return JSON {"score": <1-5>}."""


def _json(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def judge(chat, question: str, answer: str, context: str) -> dict:
    f = _json(chat(FAITHFULNESS, f"Context:\n{context}\n\nAnswer:\n{answer}"))
    claims, supported = f.get("claims"), f.get("supported")
    faithfulness = None
    if isinstance(claims, int) and isinstance(supported, int) and claims > 0:
        faithfulness = max(0.0, min(1.0, supported / claims))
    r = _json(chat(RELEVANCY, f"Question: {question}\n\nAnswer:\n{answer}")).get("score")
    relevancy = (min(max(r, 1), 5) - 1) / 4 if isinstance(r, (int, float)) else None
    return {"faithfulness": faithfulness, "relevancy": relevancy}

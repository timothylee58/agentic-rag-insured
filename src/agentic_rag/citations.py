"""Assessment bonus: "handling of citations".

Context goes to the model as numbered sources, the answer must cite them as [n], and validate_citations rejects an
answer with no citation or one that points at a source that doesn't exist. The UI shows which sources were cited.
"""
from __future__ import annotations

import re

_CITE = re.compile(r"\[(\d+)\]")


def cited_numbers(answer: str) -> list[int]:
    return sorted({int(n) for n in _CITE.findall(answer)})


def validate_citations(answer: str, n_sources: int) -> tuple[bool, list[int]]:
    """An answer is valid only if it cites at least one source and every citation points at a real source."""
    nums = cited_numbers(answer)
    bad = [n for n in nums if n < 1 or n > n_sources]
    return bool(nums) and not bad, bad


def format_context(chunks) -> str:
    return "\n\n".join(f"[{i}] ({c.title} > {c.section})\n{c.text}" for i, c in enumerate(chunks, 1))


def format_sources(chunks, answer: str) -> list[dict]:
    used = set(cited_numbers(answer))
    return [
        {"n": i, "chunk_id": c.chunk_id, "title": c.title, "section": c.section, "text": c.text, "cited": i in used}
        for i, c in enumerate(chunks, 1)
    ]

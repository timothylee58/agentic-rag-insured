"""Second-stage reranking. Assessment bonus: "optimized retrieval in terms of retrieving accuracy".

Fusion gets the right chunk into the top 10; a reranker that reads the question and chunk together puts it first.
"""
from __future__ import annotations

import json
import re
from typing import Protocol

from .citations import format_context
from .ingest import Chunk


class Reranker(Protocol):
    """Second-stage scorer: reads the query with each candidate chunk and returns one relevance score per chunk."""

    def score(self, query: str, chunks: list[Chunk]) -> list[float]: ...


class CrossEncoderReranker:
    """Neural cross-encoder such as BAAI/bge-reranker-base. Runs locally, so it suits on-prem setups."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, f"{c.title}. {c.section}. {c.text}") for c in chunks])]


LISTWISE_PROMPT = """Rank the numbered policy chunks by how directly they answer the question.
Return JSON {"ranking": [<chunk numbers, most useful first>]}. Include every chunk number exactly once."""


class LLMReranker:
    """Listwise reranking with the same OpenAI-compatible model the agent uses: one call per query, no extra model."""

    def __init__(self, chat):
        # chat(system, user) -> str; injected so tests can pass a fake.
        self.chat = chat

    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        raw = self.chat(LISTWISE_PROMPT, f"Question: {query}\n\nChunks:\n{format_context(chunks)}")
        match = re.search(r"\{.*\}", raw, re.S)
        try:
            ranking = json.loads(match.group(0)).get("ranking", []) if match else []
        except json.JSONDecodeError:
            ranking = []
        seen = [n for n in dict.fromkeys(ranking) if isinstance(n, int) and 1 <= n <= len(chunks)]
        # Unranked chunks keep their first-stage order after the ranked ones, so a partial answer never loses recall.
        order = seen + [n for n in range(1, len(chunks) + 1) if n not in seen]
        scores = [0.0] * len(chunks)
        for pos, n in enumerate(order):
            scores[n - 1] = float(len(chunks) - pos)
        return scores


def build_reranker(kind: str | None, model: str | None = None, chat=None) -> Reranker | None:
    if not kind or kind == "none":
        return None
    if kind == "cross-encoder":
        return CrossEncoderReranker(model or "BAAI/bge-reranker-base")
    if kind == "llm":
        if chat is None:
            raise ValueError("RERANKER=llm needs LLM_API_KEY")
        return LLMReranker(chat)
    raise ValueError(f"unknown RERANKER {kind!r}: use none, cross-encoder or llm")

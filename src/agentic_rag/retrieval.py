"""First-stage retrieval.

Assessment requirement: "retrieve chunks correctly". Bonus: "optimized retrieval in terms of retrieving accuracy
and performance". Accuracy comes from fusing two retrievers with different blind spots (BM25 misses paraphrases,
vectors miss exact codes and abbreviations) plus an optional reranker; performance comes from in-memory indexes,
a small rerank pool and a query cache. eval_retrieval.py measures both.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from .ingest import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "to", "and", "or", "for", "in", "on", "is", "are", "do", "does", "i", "my", "can", "what", "how", "be", "with", "at", "by", "it"}


_ALIASES = {"kl": ["kuala", "lumpur"], "wfh": ["remote", "work"], "ai": ["ai"], "pdpa": ["personal", "data"]}


def _stem(tok: str) -> str:
    # Light plural stripping so "hotel" matches "hotels" without a stemming dependency.
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in _STOP:
            continue
        out.extend(_ALIASES.get(tok, [_stem(tok)]))
    return out


@dataclass
class Hit:
    chunk: Chunk
    score: float
    source: str


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(f"{c.title} {c.section} {c.text}") for c in chunks])

    def search(self, query: str, k: int) -> list[Hit]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1][:k]
        return [Hit(self.chunks[i], float(scores[i]), "bm25") for i in order if scores[i] > 0]


class DenseIndex:
    """Vector search. Uses an OpenAI-compatible embedding model when configured, else TF-IDF vectors offline."""

    def __init__(self, chunks: list[Chunk], embed_fn=None):
        self.chunks = chunks
        texts = [f"{c.title}. {c.section}. {c.text}" for c in chunks]
        self.embed_fn = embed_fn
        if embed_fn is None:
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
            self.matrix = self.vectorizer.fit_transform(texts)
        else:
            self.matrix = self._normalize(np.asarray(embed_fn(texts)))

    @staticmethod
    def _normalize(m: np.ndarray) -> np.ndarray:
        return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None)

    def search(self, query: str, k: int) -> list[Hit]:
        if self.embed_fn is None:
            scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        else:
            scores = self.matrix @ self._normalize(np.asarray(self.embed_fn([query])))[0]
        order = np.argsort(scores)[::-1][:k]
        return [Hit(self.chunks[i], float(scores[i]), "dense") for i in order if scores[i] > 0]


class HybridRetriever:
    """Reciprocal Rank Fusion of BM25 and dense results, optionally reranked by a second-stage scorer.

    Modes: "bm25", "dense", "hybrid" (RRF only) and "hybrid+rerank" (RRF candidates reordered by the reranker).
    """

    MODES = ("bm25", "dense", "hybrid", "hybrid+rerank")

    def __init__(self, chunks: list[Chunk], embed_fn=None, rrf_k: int = 60, reranker=None, rerank_pool: int = 10):
        self.bm25 = BM25Index(chunks)
        self.dense = DenseIndex(chunks, embed_fn)
        self.rrf_k = rrf_k
        self.reranker = reranker
        self.rerank_pool = rerank_pool
        self._cache: dict[tuple[str, int, str], list[Hit]] = {}

    def search(self, query: str, k: int = 5, mode: str | None = None) -> list[Hit]:
        mode = mode or ("hybrid+rerank" if self.reranker else "hybrid")
        key = (query.strip().lower(), k, mode)
        # Agent loops and repeat questions hit the same queries; caching keeps them at near-zero latency.
        if key not in self._cache:
            self._cache[key] = self._search(query, k, mode)
            if len(self._cache) > 512:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]

    def _search(self, query: str, k: int, mode: str) -> list[Hit]:
        if mode not in self.MODES:
            raise ValueError(f"unknown mode {mode!r}")
        if mode == "bm25":
            return self.bm25.search(query, k)
        if mode == "dense":
            return self.dense.search(query, k)
        if mode == "hybrid+rerank":
            if self.reranker is None:
                raise ValueError("hybrid+rerank needs a reranker")
            candidates = self._fuse(query, max(k, self.rerank_pool))
            scores = self.reranker.score(query, [h.chunk for h in candidates])
            # Keep the fusion rank as a tie-breaker so equal rerank scores don't shuffle good first-stage order.
            order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))[:k]
            return [Hit(candidates[i].chunk, scores[i], "rerank") for i in order]
        return self._fuse(query, k)

    def _fuse(self, query: str, k: int) -> list[Hit]:
        pool = max(k * 4, 20)
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for hits in (self.bm25.search(query, pool), self.dense.search(query, pool)):
            for rank, h in enumerate(hits):
                fused[h.chunk.chunk_id] = fused.get(h.chunk.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank + 1)
                by_id[h.chunk.chunk_id] = h.chunk
        best = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [Hit(by_id[cid], score, "hybrid") for cid, score in best]

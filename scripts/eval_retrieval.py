"""Retrieval quality on the golden set: hit@1, hit@k and MRR for BM25, dense, hybrid and hybrid + reranker.

Assessment: evidence that chunks are retrieved correctly, and the measurement behind the optimized-retrieval bonus.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rag.config import ROOT, get_settings  # noqa: E402
from agentic_rag.ingest import chunk_documents, load_documents  # noqa: E402
from agentic_rag.llm import OpenAICompatBrain  # noqa: E402
from agentic_rag.rerank import build_reranker  # noqa: E402
from agentic_rag.retrieval import HybridRetriever  # noqa: E402


def load_golden(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def evaluate(retriever: HybridRetriever, golden: list[dict], mode: str, k: int) -> dict:
    top1, hits, rr, latencies = 0, 0, 0.0, []
    misses = []
    for row in golden:
        t = time.perf_counter()
        results = retriever._search(row["question"], k, mode)  # bypass the cache so latency is real
        latencies.append((time.perf_counter() - t) * 1000)
        ids = [h.chunk.chunk_id for h in results]
        rank = next((i for i, cid in enumerate(ids, 1) if cid.startswith(row["expected"])), None)
        if rank:
            hits += 1
            rr += 1 / rank
            top1 += rank == 1
        else:
            misses.append(row["question"])
    n = len(golden)
    return {"mode": mode, "hit@1": round(top1 / n, 3), f"hit@{k}": round(hits / n, 3), "mrr": round(rr / n, 3),
            "p50_ms": round(sorted(latencies)[n // 2], 2), "misses": misses}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--min-hit", type=float, default=0.85, help="fail (exit 1) if the best configured mode's hit@k is below this")
    args = ap.parse_args()
    s = get_settings()
    chunks = chunk_documents(load_documents(s.docs_dir), s.chunk_size, s.chunk_overlap)
    chat = None if s.offline else OpenAICompatBrain(s.llm_model, s.llm_api_key, s.llm_base_url)._chat
    reranker = build_reranker(s.reranker, s.rerank_model, chat)
    retriever = HybridRetriever(chunks, reranker=reranker)
    modes = HybridRetriever.MODES if reranker else HybridRetriever.MODES[:3]
    if not reranker:
        print("No reranker configured (set RERANKER=cross-encoder or RERANKER=llm to add hybrid+rerank).")
    golden = load_golden(ROOT / "eval" / "golden.jsonl")
    print(f"{len(golden)} golden questions, k={args.k}\n")
    print(f"{'mode':14} {'hit@1':>6} {'hit@' + str(args.k):>6} {'MRR':>6} {'p50 ms':>7}")
    results = {}
    for mode in modes:
        r = evaluate(retriever, golden, mode, args.k)
        results[mode] = r
        print(f"{mode:14} {r['hit@1']:>6} {r[f'hit@{args.k}']:>6} {r['mrr']:>6} {r['p50_ms']:>7}")
    best_mode = modes[-1]
    best = results[best_mode]
    for q in best["misses"]:
        print(f"  {best_mode} miss: {q}")
    return 0 if best[f"hit@{args.k}"] >= args.min_hit else 1


if __name__ == "__main__":
    raise SystemExit(main())

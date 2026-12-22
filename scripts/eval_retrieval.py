"""Retrieval quality on the golden set: hit@k and MRR for BM25, dense and hybrid search."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rag.config import ROOT, get_settings  # noqa: E402
from agentic_rag.ingest import chunk_documents, load_documents  # noqa: E402
from agentic_rag.retrieval import HybridRetriever  # noqa: E402


def load_golden(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def evaluate(retriever: HybridRetriever, golden: list[dict], mode: str, k: int) -> dict:
    hits, rr, latencies = 0, 0.0, []
    misses = []
    for row in golden:
        t = time.perf_counter()
        results = retriever.search(row["question"], k=k, mode=mode)
        latencies.append((time.perf_counter() - t) * 1000)
        ids = [h.chunk.chunk_id for h in results]
        rank = next((i for i, cid in enumerate(ids, 1) if cid.startswith(row["expected"])), None)
        if rank:
            hits += 1
            rr += 1 / rank
        else:
            misses.append(row["question"])
    n = len(golden)
    return {"mode": mode, f"hit@{k}": round(hits / n, 3), "mrr": round(rr / n, 3),
            "p50_ms": round(sorted(latencies)[n // 2], 2), "misses": misses}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--min-hit", type=float, default=0.85, help="fail (exit 1) if hybrid hit@k is below this")
    args = ap.parse_args()
    s = get_settings()
    retriever = HybridRetriever(chunk_documents(load_documents(s.docs_dir), s.chunk_size, s.chunk_overlap))
    golden = load_golden(ROOT / "eval" / "golden.jsonl")
    print(f"{len(golden)} golden questions, k={args.k}\n")
    print(f"{'mode':8} {'hit@k':>6} {'MRR':>6} {'p50 ms':>7}")
    results = {}
    for mode in ("bm25", "dense", "hybrid"):
        r = evaluate(retriever, golden, mode, args.k)
        results[mode] = r
        print(f"{mode:8} {r[f'hit@{args.k}']:>6} {r['mrr']:>6} {r['p50_ms']:>7}")
    for q in results["hybrid"]["misses"]:
        print(f"  hybrid miss: {q}")
    return 0 if results["hybrid"][f"hit@{args.k}"] >= args.min_hit else 1


if __name__ == "__main__":
    raise SystemExit(main())

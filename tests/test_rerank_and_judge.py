import json

import pytest

from agentic_rag.judge import judge
from agentic_rag.rerank import LLMReranker, build_reranker
from agentic_rag.retrieval import HybridRetriever


def ranking_chat(numbers):
    return lambda system, user: json.dumps({"ranking": numbers})


def test_llm_reranker_follows_model_ranking(chunks):
    scores = LLMReranker(ranking_chat([3, 1, 2])).score("q", chunks[:3])
    assert scores.index(max(scores)) == 2


def test_llm_reranker_keeps_unranked_and_ignores_bad_ids(chunks):
    scores = LLMReranker(ranking_chat([2, 99, 2])).score("q", chunks[:3])
    order = sorted(range(3), key=lambda i: -scores[i])
    assert order == [1, 0, 2]


def test_llm_reranker_falls_back_to_first_stage_order_on_garbage(chunks):
    scores = LLMReranker(lambda s, u: "no idea").score("q", chunks[:3])
    assert scores == sorted(scores, reverse=True)


def test_rerank_mode_reorders_hybrid_candidates(chunks):
    expected = "05-leave-policy#other-leave"

    class PreferPaternity:
        def score(self, query, cands):
            return [1.0 if c.chunk_id.startswith(expected) else 0.0 for c in cands]

    r = HybridRetriever(chunks, reranker=PreferPaternity())
    assert r.search("leave days", k=3, mode="hybrid+rerank")[0].chunk.chunk_id.startswith(expected)


def test_search_results_are_cached(chunks):
    r = HybridRetriever(chunks)
    assert r.search("hotel limit", k=3) is r.search("  Hotel limit ", k=3)


def test_unknown_reranker_is_rejected():
    with pytest.raises(ValueError):
        build_reranker("magic")
    assert build_reranker("none") is None


def test_judge_scores_faithfulness_and_relevancy():
    replies = iter(['{"claims": 4, "supported": 3}', '{"score": 5}'])
    out = judge(lambda s, u: next(replies), "q", "a [1]", "ctx")
    assert out == {"faithfulness": 0.75, "relevancy": 1.0}


def test_judge_returns_none_when_model_output_is_unusable():
    out = judge(lambda s, u: "hmm", "q", "a", "ctx")
    assert out == {"faithfulness": None, "relevancy": None}

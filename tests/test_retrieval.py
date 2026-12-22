"""Assessment: "retrieve chunks correctly". Paraphrases and abbreviations are where single retrievers fail."""
import pytest

from agentic_rag.retrieval import tokenize

CASES = [
    ("Which encryption is required at rest?", "01-data-classification#handling-rules"),
    ("What is the hotel limit in KL?", "06-expense-claims#limits"),
    ("How many days of paternity leave?", "05-leave-policy#other-leave"),
    ("Can I work from home?", "04-remote-work-and-devices#working-arrangements"),
]


def _in_top(retriever, question, expected, mode, k=3):
    return any(h.chunk.chunk_id.startswith(expected) for h in retriever.search(question, k=k, mode=mode))


@pytest.mark.parametrize("question,expected", CASES)
def test_hybrid_finds_expected_chunk_in_top3(retriever, question, expected):
    assert _in_top(retriever, question, expected, "hybrid")


def test_hybrid_recovers_what_each_single_retriever_misses(retriever):
    # Keyword search misses the paraphrase ("work from home" vs "work remotely"),
    # the vector side misses the abbreviation ("KL"); fusion gets both.
    assert not _in_top(retriever, *CASES[3], "bm25")
    assert not _in_top(retriever, *CASES[1], "dense")
    assert _in_top(retriever, *CASES[3], "hybrid") and _in_top(retriever, *CASES[1], "hybrid")


def test_hybrid_returns_k_unique_chunks(retriever):
    hits = retriever.search("leave policy", k=5)
    assert len(hits) == 5
    assert len({h.chunk.chunk_id for h in hits}) == 5


def test_tokenizer_normalises_plurals_and_aliases():
    assert "hotel" in tokenize("Hotels")
    assert {"kuala", "lumpur"} <= set(tokenize("KL"))

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rag.config import get_settings  # noqa: E402
from agentic_rag.graph import build_agent  # noqa: E402
from agentic_rag.ingest import chunk_documents, load_documents  # noqa: E402
from agentic_rag.llm import RuleBasedBrain  # noqa: E402
from agentic_rag.retrieval import HybridRetriever  # noqa: E402


@pytest.fixture(scope="session")
def chunks():
    s = get_settings()
    return chunk_documents(load_documents(s.docs_dir), s.chunk_size, s.chunk_overlap)


@pytest.fixture(scope="session")
def retriever(chunks):
    return HybridRetriever(chunks)


@pytest.fixture()
def agent():
    return build_agent(brain=RuleBasedBrain())

"""The agent itself: a LangGraph state machine around retrieval.

Assessment requirement: "Build an Agentic RAG that retrieves chunks correctly" and "Discussion on the thought
process and implementation flow". The flow is route -> retrieve -> grade -> (rewrite -> retrieve)* -> generate ->
verify, with a refusal exit. Each node is one decision a plain RAG pipeline never makes, and each writes to `trace`
so the demo can show the reasoning step by step.
"""
from __future__ import annotations

import time
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from .citations import format_sources, validate_citations
from .config import Settings, get_settings
from .ingest import Chunk, chunk_documents, load_documents
from .llm import Brain, OpenAICompatBrain, RuleBasedBrain
from .rerank import build_reranker
from .retrieval import HybridRetriever

REFUSAL = "I couldn't find this in the policy documents, so I won't guess. Try rephrasing, or ask the policy owner."


class RAGState(TypedDict, total=False):
    question: str
    query: str
    candidates: list[Chunk]
    context: list[Chunk]
    rewrites: int
    verify_attempts: int
    answer: str
    sources: list[dict]
    status: Literal["answered", "direct", "refused", "unverified"]
    trace: list[dict]


def _log(state: RAGState, node: str, started: float, **detail) -> list[dict]:
    return state.get("trace", []) + [{"node": node, "ms": round((time.perf_counter() - started) * 1000, 1), **detail}]


class AgenticRAG:
    def __init__(self, retriever: HybridRetriever, brain: Brain, top_k: int = 5, max_rewrites: int = 2):
        self.retriever, self.brain = retriever, brain
        self.top_k, self.max_rewrites = top_k, max_rewrites
        self.graph = self._build()

    # Agentic step 1: decide whether to retrieve at all (traditional RAG always retrieves).
    def _route(self, s: RAGState) -> RAGState:
        t = time.perf_counter()
        decision = self.brain.route(s["question"])
        out: RAGState = {"query": s["question"], "rewrites": 0, "verify_attempts": 0}
        if decision["action"] == "respond":
            out |= {"answer": decision.get("reply", "Hello!"), "status": "direct", "sources": []}
        return out | {"trace": _log(s, "route", t, action=decision["action"])}

    def _retrieve(self, s: RAGState) -> RAGState:
        t = time.perf_counter()
        hits = self.retriever.search(s["query"], k=self.top_k)
        return {"candidates": [h.chunk for h in hits],
                "trace": _log(s, "retrieve", t, query=s["query"], chunks=[h.chunk.chunk_id for h in hits])}

    # Agentic step 2: judge the retrieved chunks before using them (traditional RAG trusts whatever comes back).
    def _grade(self, s: RAGState) -> RAGState:
        t = time.perf_counter()
        keep = self.brain.grade(s["question"], s["candidates"], query=s["query"])
        context = [s["candidates"][i - 1] for i in keep]
        return {"context": context,
                "trace": _log(s, "grade", t, kept=[c.chunk_id for c in context], dropped=len(s["candidates"]) - len(context))}

    # Agentic step 3: when nothing relevant came back, change the query and search again (bounded by max_rewrites).
    def _rewrite(self, s: RAGState) -> RAGState:
        t = time.perf_counter()
        query = self.brain.rewrite(s["question"], s["query"])
        return {"query": query, "rewrites": s["rewrites"] + 1, "trace": _log(s, "rewrite", t, new_query=query)}

    def _generate(self, s: RAGState) -> RAGState:
        t = time.perf_counter()
        answer = self.brain.generate(s["question"], s["context"], strict=s["verify_attempts"] > 0)
        return {"answer": answer, "trace": _log(s, "generate", t, strict=s["verify_attempts"] > 0)}

    # Agentic step 4: check the answer before showing it. Bonus "handling of citations": every [n] must point at a
    # real source, then the model confirms the claims are supported. One strict regeneration, then refuse.
    def _verify(self, s: RAGState) -> RAGState:
        t = time.perf_counter()
        answer = s["answer"]
        if answer.strip() == "INSUFFICIENT":
            return {"status": "refused", "answer": REFUSAL, "sources": [], "trace": _log(s, "verify", t, result="insufficient")}
        cites_ok, bad = validate_citations(answer, len(s["context"]))
        check = self.brain.verify(answer, s["context"]) if cites_ok else {"grounded": False, "reason": f"invalid citations {bad}"}
        ok = cites_ok and check["grounded"]
        out: RAGState = {"verify_attempts": s["verify_attempts"] + 1,
                         "trace": _log(s, "verify", t, citations_valid=cites_ok, grounded=check["grounded"], reason=check.get("reason", ""))}
        if ok:
            out |= {"status": "answered", "sources": format_sources(s["context"], answer)}
        return out

    # Saying "not found" is a feature: for policy questions a confident wrong answer costs more than no answer.
    def _refuse(self, s: RAGState) -> RAGState:
        unverified = s.get("verify_attempts", 0) > 0
        return {"answer": REFUSAL, "sources": [], "status": "unverified" if unverified else "refused",
                "trace": _log(s, "refuse", time.perf_counter(), reason="unverified answer" if unverified else "no relevant context")}

    def _after_route(self, s: RAGState) -> str:
        return END if s.get("status") == "direct" else "retrieve"

    def _after_grade(self, s: RAGState) -> str:
        if s["context"]:
            return "generate"
        return "rewrite" if s["rewrites"] < self.max_rewrites else "refuse"

    def _after_verify(self, s: RAGState) -> str:
        if s.get("status") in {"answered", "refused"}:
            return END
        return "generate" if s["verify_attempts"] < 2 else "refuse"

    def _build(self):
        g = StateGraph(RAGState)
        for name, fn in [("route", self._route), ("retrieve", self._retrieve), ("grade", self._grade),
                         ("rewrite", self._rewrite), ("generate", self._generate), ("verify", self._verify),
                         ("refuse", self._refuse)]:
            g.add_node(name, fn)
        g.add_edge(START, "route")
        g.add_conditional_edges("route", self._after_route, ["retrieve", END])
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges("grade", self._after_grade, ["generate", "rewrite", "refuse"])
        g.add_edge("rewrite", "retrieve")
        g.add_edge("generate", "verify")
        g.add_conditional_edges("verify", self._after_verify, ["generate", "refuse", END])
        g.add_edge("refuse", END)
        return g.compile()

    def ask(self, question: str) -> RAGState:
        return self.graph.invoke({"question": question, "trace": []})


def build_agent(settings: Settings | None = None, brain: Brain | None = None) -> AgenticRAG:
    settings = settings or get_settings()
    chunks = chunk_documents(load_documents(settings.docs_dir), settings.chunk_size, settings.chunk_overlap)
    embed_fn = None
    if settings.embed_model and settings.llm_api_key:
        from openai import OpenAI

        client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
        embed_fn = lambda texts: [d.embedding for d in client.embeddings.create(model=settings.embed_model, input=texts).data]
    if brain is None:
        brain = RuleBasedBrain() if settings.offline else OpenAICompatBrain(settings.llm_model, settings.llm_api_key, settings.llm_base_url)
    chat = brain._chat if isinstance(brain, OpenAICompatBrain) else None
    reranker = build_reranker(settings.reranker, settings.rerank_model, chat)
    return AgenticRAG(HybridRetriever(chunks, embed_fn, reranker=reranker), brain, settings.top_k, settings.max_rewrites)

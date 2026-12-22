"""Behaviour tests for the agent graph, using the deterministic offline brain.

Assessment: "explain test case build to assure quality". Each test forces one failure mode an agentic RAG must
handle (bad retrieval, hallucination, wrong citation, off-topic question) and checks the agent's response to it.
"""
from agentic_rag.graph import REFUSAL, AgenticRAG
from agentic_rag.llm import RuleBasedBrain


def nodes(out):
    return [step["node"] for step in out["trace"]]


def test_in_scope_question_is_answered_with_valid_citation(agent):
    out = agent.ask("How much can I claim for a hotel in Kuala Lumpur?")
    assert out["status"] == "answered"
    assert "RM 350" in out["answer"]
    assert any(s["cited"] for s in out["sources"])
    assert nodes(out) == ["route", "retrieve", "grade", "generate", "verify"]


def test_greeting_skips_retrieval(agent):
    out = agent.ask("hello")
    assert out["status"] == "direct"
    assert "retrieve" not in nodes(out)


def test_off_topic_question_rewrites_then_refuses(agent):
    out = agent.ask("What is the capital of France?")
    assert out["status"] == "refused"
    assert out["answer"] == REFUSAL
    assert nodes(out).count("rewrite") == agent.max_rewrites


class _FirstGradeFails(RuleBasedBrain):
    def __init__(self):
        self.calls = 0

    def grade(self, question, chunks, query=None):
        self.calls += 1
        return [] if self.calls == 1 else super().grade(question, chunks, query)


def test_failed_grade_triggers_rewrite_and_recovers(retriever):
    agent = AgenticRAG(retriever, _FirstGradeFails())
    out = agent.ask("How long is paternity leave?")
    assert nodes(out).count("rewrite") == 1
    assert out["status"] == "answered"


class _Hallucinates(RuleBasedBrain):
    def generate(self, question, chunks, strict=False):
        return "Paternity leave is 30 days [1]." if not strict else super().generate(question, chunks, strict)


def test_ungrounded_answer_is_regenerated(retriever):
    out = AgenticRAG(retriever, _Hallucinates()).ask("How long is paternity leave?")
    assert out["status"] == "answered"
    assert "7 days" in out["answer"]
    assert nodes(out).count("generate") == 2


class _AlwaysHallucinates(RuleBasedBrain):
    def generate(self, question, chunks, strict=False):
        return "Paternity leave is 30 days [1]."


def test_answer_that_never_verifies_is_withheld(retriever):
    out = AgenticRAG(retriever, _AlwaysHallucinates()).ask("How long is paternity leave?")
    assert out["status"] == "unverified"
    assert "30 days" not in out["answer"]


class _BadCitation(RuleBasedBrain):
    def generate(self, question, chunks, strict=False):
        return "Paternity leave is 7 days [9]."


def test_citation_to_missing_source_fails_verification(retriever):
    out = AgenticRAG(retriever, _BadCitation()).ask("How long is paternity leave?")
    assert out["status"] == "unverified"

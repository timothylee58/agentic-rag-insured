"""The model behind the agent's decisions.

Design choice for "explain test case build to assure quality": the graph depends on a five-method Brain protocol,
not on a vendor SDK. Tests swap in fakes that misbehave on purpose (hallucinate, cite wrong sources) to prove the
guard rails work; RuleBasedBrain lets the whole system run offline in CI.
"""
from __future__ import annotations

import json
import re
from typing import Protocol

from . import prompts
from .citations import format_context
from .ingest import Chunk
from .retrieval import tokenize


class Brain(Protocol):
    """The decisions the agent delegates to a language model."""

    def route(self, question: str) -> dict: ...
    def grade(self, question: str, chunks: list[Chunk], query: str | None = None) -> list[int]: ...
    def rewrite(self, question: str, failed_query: str) -> str: ...
    def generate(self, question: str, chunks: list[Chunk], strict: bool = False) -> str: ...
    def verify(self, answer: str, chunks: list[Chunk]) -> dict: ...


def _parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


class OpenAICompatBrain:
    """Works with any OpenAI-compatible endpoint: OpenAI, Groq, OpenRouter, Ollama, Qwen (DashScope) and others."""

    def __init__(self, model: str, api_key: str, base_url: str | None = None):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def _chat(self, system: str, user: str, as_json: bool = False) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if as_json:
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, temperature=0, messages=messages, response_format={"type": "json_object"}
                )
                return resp.choices[0].message.content or ""
            except Exception:
                # Some OpenAI-compatible servers reject response_format; the prompts already ask for JSON.
                pass
        resp = self.client.chat.completions.create(model=self.model, temperature=0, messages=messages)
        return resp.choices[0].message.content or ""

    def route(self, question: str) -> dict:
        out = _parse_json(self._chat(prompts.ROUTE, question, as_json=True))
        return out if out.get("action") in {"retrieve", "respond"} else {"action": "retrieve"}

    def grade(self, question: str, chunks: list[Chunk], query: str | None = None) -> list[int]:
        # Grade against the user's original question so a drifting rewrite cannot make off-topic text look relevant.
        user = f"Question: {question}\n\nChunks:\n{format_context(chunks)}"
        nums = _parse_json(self._chat(prompts.GRADE, user, as_json=True)).get("relevant", [])
        return [n for n in nums if isinstance(n, int) and 1 <= n <= len(chunks)]

    def rewrite(self, question: str, failed_query: str) -> str:
        user = f"Original question: {question}\nQuery that failed: {failed_query}"
        return _parse_json(self._chat(prompts.REWRITE, user, as_json=True)).get("query") or question

    def generate(self, question: str, chunks: list[Chunk], strict: bool = False) -> str:
        system = prompts.GENERATE_STRICT if strict else prompts.GENERATE
        return self._chat(system, f"Context:\n{format_context(chunks)}\n\nQuestion: {question}").strip()

    def verify(self, answer: str, chunks: list[Chunk]) -> dict:
        user = f"Context:\n{format_context(chunks)}\n\nAnswer:\n{answer}"
        out = _parse_json(self._chat(prompts.VERIFY, user, as_json=True))
        return {"grounded": bool(out.get("grounded", False)), "reason": out.get("reason", "")}


_GREETING = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|who are you|what can you do)\b", re.I)
_SYNONYMS = {
    "wfh": "remote work from home", "sick": "medical leave", "holiday": "annual leave", "vacation": "annual leave",
    "chatgpt": "external AI tool", "hacked": "security incident", "phishing": "security incident reporting",
    "laptop": "company device", "lost": "lost stolen device", "reimburse": "expense claims", "hotel": "expense limits hotels",
}


class RuleBasedBrain:
    """Deterministic stand-in for an LLM so the graph runs offline, in CI and in unit tests."""

    @staticmethod
    def _overlap(question: str, chunk: Chunk) -> int:
        return len(set(tokenize(question)) & set(tokenize(f"{chunk.title} {chunk.section} {chunk.text}")))

    def route(self, question: str) -> dict:
        if _GREETING.search(question):
            return {"action": "respond", "reply": "Hi! Ask me anything about Northwind's internal policies."}
        return {"action": "retrieve"}

    def grade(self, question: str, chunks: list[Chunk], query: str | None = None) -> list[int]:
        text = f"{question} {query or ''}"
        need = 1 if len(set(tokenize(question))) <= 2 else 2
        return [i for i, c in enumerate(chunks, 1) if self._overlap(text, c) >= need]

    def rewrite(self, question: str, failed_query: str) -> str:
        extra = [v for k, v in _SYNONYMS.items() if k in question.lower()]
        return f"{question} {' '.join(extra)}".strip()

    def generate(self, question: str, chunks: list[Chunk], strict: bool = False) -> str:
        q = set(tokenize(question))
        best = (0, None, None)
        for n, c in enumerate(chunks, 1):
            for sent in re.split(r"(?<=[.!?])\s+|\n+", c.text):
                score = len(q & set(tokenize(sent)))
                if score > best[0]:
                    best = (score, n, sent.strip(" -*"))
        if best[1] is None:
            return "INSUFFICIENT"
        return f"{best[2].replace('**', '')} [{best[1]}]"

    def verify(self, answer: str, chunks: list[Chunk]) -> dict:
        context = " ".join(c.text.replace("**", "") for c in chunks)
        claims = [s.strip() for s in re.split(r"\[\d+\]", answer) if s.strip(" .")]
        missing = [s for s in claims if s.rstrip(".") not in context]
        return {"grounded": not missing, "reason": missing[0] if missing else ""}

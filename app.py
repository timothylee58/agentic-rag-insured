"""Gradio demo: ask a policy question, see the grounded answer, its cited sources and every step the agent took.

Assessment requirement: "Demo on working prototype (can be working Streamlit/Gradio app)". The trace panel shows
the agentic flow live, which is the easiest way to explain the thought process during the presentation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agentic_rag.config import get_settings  # noqa: E402
from agentic_rag.graph import build_agent  # noqa: E402

settings = get_settings()
agent = build_agent(settings)
MODE = ("offline rule-based brain (no API key set)" if settings.offline else f"LLM: {settings.llm_model}") + (
    f", reranker: {settings.reranker}" if settings.reranker and settings.reranker != "none" else "")

EXAMPLES = [
    "Can I paste client data into ChatGPT?",
    "What is the hotel limit in KL?",
    "I clicked a phishing link. Who do I tell and how quickly?",
    "How many days a week can I work from home?",
    "What is the capital of France?",
]

STATUS_LABEL = {"answered": "Answered and verified", "direct": "Answered directly (no retrieval needed)",
                "refused": "Refused: no supporting policy found", "unverified": "Withheld: answer could not be verified"}


def render_sources(sources: list[dict]) -> str:
    if not sources:
        return "_No sources used._"
    lines = []
    for s in sources:
        mark = "**cited**" if s["cited"] else "retrieved, not cited"
        lines.append(f"**[{s['n']}] {s['title']} > {s['section']}** ({mark})\n\n> {s['text']}\n")
    return "\n".join(lines)


def render_trace(trace: list[dict]) -> str:
    rows = ["| # | step | ms | detail |", "|---|---|---|---|"]
    for i, step in enumerate(trace, 1):
        detail = ", ".join(f"{k}={v}" for k, v in step.items() if k not in {"node", "ms"})
        rows.append(f"| {i} | {step['node']} | {step['ms']} | {detail[:160]} |")
    return "\n".join(rows)


def ask(question: str):
    if not question.strip():
        return "", "", "", ""
    out = agent.ask(question.strip())
    return out["answer"], STATUS_LABEL.get(out["status"], out["status"]), render_sources(out.get("sources", [])), render_trace(out["trace"])


with gr.Blocks(title="Agentic RAG demo") as demo:
    gr.Markdown(f"# Agentic RAG over company policies\nHybrid retrieval, self-grading, query rewriting and verified citations. Running with {MODE}.\n\n"
                "_Corpus: synthetic policies for a fictional company, Northwind Analytics Sdn Bhd._")
    with gr.Row():
        question = gr.Textbox(label="Question", placeholder="Ask about leave, expenses, AI use, security...", scale=4)
        submit = gr.Button("Ask", variant="primary", scale=1)
    gr.Examples(EXAMPLES, inputs=question)
    with gr.Row():
        with gr.Column(scale=3):
            answer = gr.Markdown(label="Answer")
            status = gr.Textbox(label="Status", interactive=False)
            sources = gr.Markdown(label="Sources")
        with gr.Column(scale=2):
            gr.Markdown("### Agent trace")
            trace = gr.Markdown()
    for trigger in (submit.click, question.submit):
        trigger(ask, inputs=question, outputs=[answer, status, sources, trace])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)

"""Assessment: "explain test case build to assure quality", end to end.

End-to-end agent eval: answer accuracy, citation validity, refusals on out-of-scope questions, loops and latency.

Runs with the configured LLM (set LLM_API_KEY), or the offline rule-based brain when no key is set.
With a key it also scores faithfulness and answer relevancy with an LLM judge (RAGAS-style metrics).
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rag.citations import validate_citations  # noqa: E402
from agentic_rag.config import ROOT, get_settings  # noqa: E402
from agentic_rag.graph import build_agent  # noqa: E402
from agentic_rag.judge import judge  # noqa: E402
from agentic_rag.llm import OpenAICompatBrain  # noqa: E402


def main() -> int:
    settings = get_settings()
    agent = build_agent(settings)
    golden = [json.loads(l) for l in (ROOT / "eval" / "golden.jsonl").read_text().splitlines() if l.strip()]
    oos = [l.strip() for l in (ROOT / "eval" / "out_of_scope.txt").read_text().splitlines() if l.strip()]
    print(f"brain: {'offline rule-based' if settings.offline else settings.llm_model}\n")

    judge_chat = None if settings.offline else OpenAICompatBrain(settings.llm_model, settings.llm_api_key, settings.llm_base_url)._chat
    correct = answered = cites_ok = retrieved_right = 0
    rewrites, latencies, failures, faith, relev = [], [], [], [], []
    for row in golden:
        t = time.perf_counter()
        out = agent.ask(row["question"])
        latencies.append(time.perf_counter() - t)
        rewrites.append(sum(1 for s in out["trace"] if s["node"] == "rewrite"))
        if out["status"] == "answered":
            answered += 1
            cites_ok += validate_citations(out["answer"], len(out["sources"]))[0]
            retrieved_right += any(s["chunk_id"].startswith(row["expected"]) and s["cited"] for s in out["sources"])
            if judge_chat:
                context = "\n\n".join(f"[{s['n']}] {s['text']}" for s in out["sources"])
                scores = judge(judge_chat, row["question"], out["answer"], context)
                if scores["faithfulness"] is not None:
                    faith.append(scores["faithfulness"])
                if scores["relevancy"] is not None:
                    relev.append(scores["relevancy"])
        if row["answer_contains"].lower() in out["answer"].lower():
            correct += 1
        else:
            failures.append((row["question"], out["status"], out["answer"][:120]))

    refused = sum(agent.ask(q)["status"] in {"refused", "direct"} for q in oos)
    n = len(golden)
    report = {
        "answer_accuracy": round(correct / n, 3),
        "answered_rate": round(answered / n, 3),
        "citation_validity": round(cites_ok / max(answered, 1), 3),
        "cited_expected_source": round(retrieved_right / max(answered, 1), 3),
        "out_of_scope_refusal": round(refused / len(oos), 3),
        "avg_rewrites": round(statistics.mean(rewrites), 2),
        "p50_latency_s": round(statistics.median(latencies), 2),
    }
    if faith:
        report["faithfulness_llm_judge"] = round(statistics.mean(faith), 3)
    if relev:
        report["answer_relevancy_llm_judge"] = round(statistics.mean(relev), 3)
    for k, v in report.items():
        print(f"{k:24} {v}")
    for q, status, ans in failures:
        print(f"\n  miss [{status}] {q}\n    -> {ans}")
    (ROOT / "eval" / "last_agent_report.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

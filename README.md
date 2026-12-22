# Agentic RAG over company policies

A small agentic RAG prototype: it retrieves policy chunks with hybrid search, checks whether they actually answer the question, rewrites the query when they don't, answers with numbered citations, and verifies the answer is grounded before showing it. If it can't verify, it says so instead of guessing.

Built for the Cognify AI candidate assessment (Question 1).

> The corpus in `data/docs` is **synthetic**: internal policies for a fictional company, Northwind Analytics Sdn Bhd. Drop your own `.md`, `.txt` or `.pdf` files into that folder to use real documents.

## Architecture

```mermaid
flowchart LR
    Q([Question]) --> R{Route}
    R -- greeting / meta --> D([Direct reply])
    R -- needs facts --> RET[Hybrid retrieve<br/>BM25 + vectors, RRF]
    RET --> G{Grade chunks}
    G -- relevant --> GEN[Generate with<br/>numbered citations]
    G -- none relevant, tries left --> RW[Rewrite query] --> RET
    G -- none relevant, no tries left --> X([Refuse])
    GEN --> V{Verify<br/>citations + grounding}
    V -- grounded --> A([Answer + sources])
    V -- not grounded, first time --> GEN
    V -- still not grounded --> X
```

| Node | What it does | Why |
|---|---|---|
| `route` | Decides whether the question needs retrieval | Greetings shouldn't cost a search |
| `retrieve` | BM25 and dense search, fused with Reciprocal Rank Fusion | Keywords catch exact terms ("SEV2", "RM 350"), vectors catch paraphrases |
| `grade` | LLM keeps only chunks that help answer the question | Stops weak context from reaching the generator |
| `rewrite` | Reformulates the query in policy language, max 2 times | Recovers from vocabulary mismatch ("WFH" vs "remote work") |
| `generate` | Answers only from numbered context, every sentence cited | Makes every claim checkable |
| `verify` | Checks citations point at real sources, then an LLM grounding check | Catches hallucinations before the user sees them |
| `refuse` | Returns a fixed "not found" message | Saying "I don't know" beats a confident wrong answer |

Every node appends to a `trace` (step, latency, decision), which the UI shows next to the answer.

### Project layout

```
src/agentic_rag/
  ingest.py      load .md/.txt/.pdf, split by heading, sentence-window chunks with overlap
  retrieval.py   BM25Index, DenseIndex (embeddings or TF-IDF), HybridRetriever (RRF)
  llm.py         Brain protocol: OpenAICompatBrain (any OpenAI-compatible API) and RuleBasedBrain (offline)
  prompts.py     prompts for route, grade, rewrite, generate, verify
  citations.py   citation parsing and validation, source formatting
  graph.py       LangGraph StateGraph wiring the nodes and loops
app.py           Gradio demo: answer, status, cited sources, agent trace
scripts/         eval_retrieval.py (hit@k, MRR), eval_agent.py (end-to-end)
eval/            golden.jsonl (26 questions), out_of_scope.txt (5 questions)
tests/           pytest suite (27 tests)
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add LLM_API_KEY to use a real model; leave blank for offline mode
set -a && source .env && set +a
python app.py          # http://localhost:7860
```

With Docker:

```bash
docker build -t agentic-rag .
docker run -p 7860:7860 --env-file .env agentic-rag
```

**Offline mode.** With no `LLM_API_KEY`, the agent uses `RuleBasedBrain`, a deterministic stand-in for the LLM (keyword-overlap grading, synonym rewrites, extractive answers, exact-match grounding). It keeps the demo, tests and CI runnable without network access or cost. Use a real model for the actual demo.

**Any provider.** `OpenAICompatBrain` talks to any OpenAI-compatible endpoint, so OpenAI, Groq, OpenRouter, Qwen (DashScope) or a local Ollama model work by setting `LLM_BASE_URL` and `LLM_MODEL`. Running locally matters for on-prem and regulated deployments.

## Traditional RAG vs agentic RAG

| | Traditional RAG | This agentic RAG |
|---|---|---|
| Flow | Retrieve once, then answer | A graph with loops: grade, rewrite, retry |
| Bad retrieval | Answers from whatever came back | Detects it and rewrites the query, or refuses |
| Hallucination | Not checked | Citation check plus grounding check, one regeneration |
| Unanswerable questions | Often answers anyway | Refuses with a fixed message |
| Transparency | Answer only | Answer, cited sources and a step-by-step trace |
| Cost and latency | 1 LLM call | 3 to 4 LLM calls on the happy path, more when it loops; capped by `max_rewrites` and one regeneration |

## Testing and quality

Five layers, all runnable offline in CI:

1. **Unit tests** (`tests/test_ingest.py`, `tests/test_citations.py`): unique chunk ids, overlap behaviour, disclaimer lines never indexed, citation parsing rejects missing or out-of-range citations.
2. **Retrieval tests** (`tests/test_retrieval.py`): expected chunk in the hybrid top 3 for paraphrased and abbreviated questions, plus a test showing BM25 misses a paraphrase and the vector side misses an abbreviation that hybrid fusion recovers.
3. **Agent behaviour tests** (`tests/test_agent.py`), using fake brains that misbehave on purpose:
   - a greeting skips retrieval
   - an off-topic question rewrites the maximum number of times, then refuses
   - a failed first grade triggers a rewrite and the agent recovers
   - a hallucinated answer is caught and regenerated in strict mode
   - an answer that never verifies is withheld
   - a citation to a non-existent source fails verification
4. **LLM adapter tests** (`tests/test_llm.py`): malformed or out-of-range model output (bad JSON, chunk ids that don't exist, unknown actions) falls back safely instead of crashing the graph.
5. **Evals** (`scripts/`):
   - `eval_retrieval.py`: hit@k and MRR for BM25, dense and hybrid on 26 golden questions. CI fails if hybrid hit@3 drops below 0.85.
   - `eval_agent.py`: answer accuracy (expected fact appears), citation validity, whether the expected source was cited, refusal rate on out-of-scope questions, rewrites per question and latency.

### Results so far

Offline mode (TF-IDF vectors, rule-based brain), measured on 23 Dec 2026:

| Retrieval (k=3) | hit@3 | MRR |
|---|---|---|
| BM25 | 0.962 | 0.923 |
| Dense (TF-IDF) | 0.962 | 0.885 |
| Hybrid (RRF) | 0.962 | 0.923 |

| Agent (offline brain) | Score |
|---|---|
| Answer accuracy | 0.846 |
| Citation validity | 1.0 |
| Expected source cited | 0.885 |
| Out-of-scope refusal | 0.8 |

TF-IDF is a weak stand-in for real embeddings, so dense and hybrid look close here. Set `EMBED_MODEL` and an LLM key and rerun both scripts for the numbers that matter.

## Design choices and trade-offs

- **Grade against the original question, not the rewrite**, so a drifting rewrite can't make off-topic text look relevant.
- **RRF instead of score blending**: BM25 and cosine scores live on different scales; rank fusion needs no tuning.
- **Section-aware chunking**: chunks never cross a heading, and each carries `title > section`, which makes citations readable.
- **Brain protocol**: the graph depends on five decisions, not on a vendor SDK. That makes the agent testable with fakes and portable across providers.
- **Hard caps** on rewrites and regenerations keep cost and latency bounded.

## Next steps

- Cross-encoder reranker after fusion, and a score threshold before grading
- RAGAS faithfulness and answer-relevancy scores in the eval script
- Multi-turn memory and metadata filters (department, effective date)
- Streaming tokens to the UI

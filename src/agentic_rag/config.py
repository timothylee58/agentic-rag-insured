from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    docs_dir: Path = ROOT / "data" / "docs"
    chunk_size: int = 700
    chunk_overlap: int = 120
    top_k: int = 5
    max_rewrites: int = 2
    llm_base_url: str | None = os.getenv("LLM_BASE_URL")
    llm_api_key: str | None = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    embed_model: str | None = os.getenv("EMBED_MODEL")
    reranker: str | None = os.getenv("RERANKER")
    rerank_model: str | None = os.getenv("RERANK_MODEL")

    @property
    def offline(self) -> bool:
        # No key means the deterministic rule-based LLM, so the demo and CI run without network access.
        return not self.llm_api_key


def get_settings() -> Settings:
    return Settings()

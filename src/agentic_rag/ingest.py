"""Loading and chunking. Part of "retrieve chunks correctly": a chunk is only retrievable if it is cut well.

Chunks never cross a markdown heading, so each one keeps a single topic and carries a citable "Title > Section".
Long sections are split on sentence boundaries with overlap, so a fact is never cut in half.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    meta: dict = field(default_factory=dict, compare=False, hash=False)


def load_documents(docs_dir: Path) -> list[tuple[str, str]]:
    docs: list[tuple[str, str]] = []
    for path in sorted(docs_dir.iterdir()):
        if path.suffix.lower() in {".md", ".txt"}:
            docs.append((path.stem, path.read_text(encoding="utf-8")))
        elif path.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            pages = [p.extract_text() or "" for p in PdfReader(str(path)).pages]
            docs.append((path.stem, "\n\n".join(pages)))
    return docs


def _split_sections(text: str) -> tuple[str, list[tuple[str, str]]]:
    # Markdown headings become section boundaries so every chunk carries a citable section name.
    title = ""
    sections: list[tuple[str, str]] = []
    current, buf = "Overview", []
    for line in text.splitlines():
        if line.startswith("# ") and not title:
            title = line[2:].strip()
            continue
        if line.startswith("## "):
            if "".join(buf).strip():
                sections.append((current, "\n".join(buf).strip()))
            current, buf = line[3:].strip(), []
            continue
        if line.startswith(">"):
            continue
        buf.append(line)
    if "".join(buf).strip():
        sections.append((current, "\n".join(buf).strip()))
    return title, sections


def _window(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    out, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) + 1 > size:
            out.append(cur.strip())
            cur = cur[-overlap:] + " " + s
        else:
            cur = f"{cur} {s}" if cur else s
    if cur.strip():
        out.append(cur.strip())
    return out


def chunk_documents(docs: list[tuple[str, str]], size: int = 700, overlap: int = 120) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    chunks: list[Chunk] = []
    for doc_id, text in docs:
        title, sections = _split_sections(text)
        title = title or doc_id
        for section, body in sections:
            for i, piece in enumerate(_window(body, size, overlap)):
                slug = re.sub(r"[^a-z0-9]+", "-", section.lower()).strip("-")
                chunks.append(Chunk(f"{doc_id}#{slug}-{i}", doc_id, title, section, piece))
    return chunks

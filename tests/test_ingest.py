import pytest

from agentic_rag.ingest import _window, chunk_documents


def test_every_chunk_has_unique_id_and_section(chunks):
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(c.section and c.title for c in chunks)


def test_demo_disclaimer_is_not_indexed(chunks):
    assert not any("Synthetic demo document" in c.text for c in chunks)


def test_long_sections_are_split_with_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    pieces = _window(text, size=200, overlap=40)
    assert len(pieces) > 1
    assert all(len(p) <= 260 for p in pieces)
    assert pieces[0][-20:].split()[-1] in pieces[1]


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_documents([("d", "# T\n## S\ntext")], size=100, overlap=100)

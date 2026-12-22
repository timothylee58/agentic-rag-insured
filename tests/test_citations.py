from agentic_rag.citations import format_sources, validate_citations


def test_valid_citations():
    assert validate_citations("Use the VPN [1]. Report in one hour [2].", 2) == (True, [])


def test_citation_out_of_range_is_rejected():
    ok, bad = validate_citations("Use the VPN [3].", 2)
    assert not ok and bad == [3]


def test_answer_without_citation_is_rejected():
    assert validate_citations("Use the VPN.", 2)[0] is False


def test_sources_mark_only_cited_chunks(chunks):
    sources = format_sources(chunks[:3], "Fact [2].")
    assert [s["cited"] for s in sources] == [False, True, False]

"""Parsing and guard-rail tests for the LLM adapter, with the network call replaced."""
from agentic_rag.llm import OpenAICompatBrain, _parse_json


def make_brain(reply: str) -> OpenAICompatBrain:
    brain = OpenAICompatBrain.__new__(OpenAICompatBrain)
    brain._chat = lambda system, user, as_json=False: reply
    return brain


def test_parse_json_tolerates_surrounding_text():
    assert _parse_json('Sure! {"relevant": [1, 2]} hope that helps') == {"relevant": [1, 2]}
    assert _parse_json("not json") == {}


def test_grade_drops_out_of_range_and_non_integer_ids(chunks):
    brain = make_brain('{"relevant": [1, 3, 99, "2"]}')
    assert brain.grade("q", chunks[:3]) == [1, 3]


def test_unknown_route_action_defaults_to_retrieve():
    assert make_brain('{"action": "launch_missiles"}').route("q") == {"action": "retrieve"}


def test_unparseable_verify_counts_as_not_grounded(chunks):
    assert make_brain("I think so?").verify("answer [1]", chunks[:1])["grounded"] is False


def test_empty_rewrite_falls_back_to_question():
    assert make_brain("{}").rewrite("original question", "q") == "original question"

"""Unit tests for agent state, nodes, routing, and context helpers.

All external calls (hybrid_search, the evaluation chain, generate_answer)
are replaced with fakes: no database, OpenAI, or model downloads.
"""

import copy

import pytest
from pydantic import ValidationError

from app.agents import nodes
from app.agents.nodes import (
    ABSTENTION_MESSAGE,
    ContextEvaluation,
    ContextEvaluationError,
    abstain_node,
    evaluate_node,
    generate_node,
    retrieve_node,
    route_after_evaluation,
)
from app.agents.state import initial_state
from app.generation.context import format_context, format_sources


def doc(chunk_id, content="text", **scores):
    base = {
        "chunk_id": chunk_id,
        "document_id": 1,
        "filename": "deep_learning.pdf",
        "content": content,
        "page_number": chunk_id,
        "similarity": 0.9,
        "keyword_score": 0.4,
        "rrf_score": 0.03,
        "rerank_score": 8.0,
    }
    base.update(scores)
    return base


def state_with(documents=None, **overrides):
    state = initial_state("What is knowledge distillation?")
    state["retrieved_documents"] = documents or []
    state.update(overrides)
    return state


class FakeChain:
    """Stands in for prompt | llm.with_structured_output(include_raw=True)."""

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.inputs = []

    def invoke(self, inputs):
        self.inputs.append(inputs)
        if self.error:
            raise self.error
        return self.result


def ok(sufficient, reason="because"):
    return {
        "raw": object(),
        "parsed": ContextEvaluation(sufficient=sufficient, reason=reason),
        "parsing_error": None,
    }


@pytest.fixture
def chain(monkeypatch):
    fake = FakeChain(result=ok(True))
    monkeypatch.setattr(nodes, "get_evaluation_chain", lambda: fake)
    return fake


@pytest.fixture
def no_external_calls(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected external call")

    monkeypatch.setattr(nodes, "hybrid_search", forbidden)
    monkeypatch.setattr(nodes, "generate_answer", forbidden)
    monkeypatch.setattr(nodes, "get_evaluation_chain", forbidden)


# ---------------------------------------------------------------- state

def test_initial_state_is_fresh_each_call():
    first = initial_state("q1")
    second = initial_state("q2")
    assert first == {
        "question": "q1",
        "search_query": "q1",
        "retrieved_documents": [],
        "context_sufficient": False,
        "evaluation_reason": None,
        "retry_count": 0,
        "previous_queries": [],
        "rewrite_exhausted": False,
        "last_chunk_ids": [],
        "retrieval_unchanged": False,
        "answer": "",
        "sources": [],
        "citations_valid": False,
        "citation_errors": [],
        "generation_abstained": False,
    }
    for key in ("retrieved_documents", "previous_queries", "sources",
                "citation_errors", "last_chunk_ids"):
        first[key].append("x")
        assert second[key] == []


# ---------------------------------------------------------------- context helpers

def test_format_context_matches_expected_layout():
    docs = [doc(3, "Knowledge distillation transfers..."),
            doc(5, "Student models learn...")]
    assert format_context(docs) == (
        "[Source 1]\nDocument: deep_learning.pdf\nPage: 3\n"
        "Content: Knowledge distillation transfers...\n\n"
        "[Source 2]\nDocument: deep_learning.pdf\nPage: 5\n"
        "Content: Student models learn..."
    )


def test_format_context_empty():
    assert format_context([]) == ""


def test_format_sources_ids_order_metadata_and_nulls():
    docs = [doc(17), doc(4, similarity=None), doc(9, keyword_score=None)]
    del docs[2]["rerank_score"]  # missing key -> None
    sources = format_sources(docs)
    assert [s["source_id"] for s in sources] == [1, 2, 3]
    assert [s["chunk_id"] for s in sources] == [17, 4, 9]
    assert sources[0] == {
        "source_id": 1, "chunk_id": 17, "filename": "deep_learning.pdf",
        "page_number": 17, "similarity": 0.9, "keyword_score": 0.4,
        "rrf_score": 0.03, "rerank_score": 8.0,
    }
    assert sources[1]["similarity"] is None
    assert sources[2]["keyword_score"] is None
    assert sources[2]["rerank_score"] is None
    assert "content" not in sources[0]


def test_helpers_do_not_mutate_inputs():
    docs = [doc(1), doc(2)]
    before = copy.deepcopy(docs)
    format_context(docs)
    format_sources(docs)
    assert docs == before


# ---------------------------------------------------------------- retrieve

def test_retrieve_node_calls_hybrid_search(monkeypatch):
    calls = []
    results = [doc(1), doc(2)]

    def fake_hybrid_search(query, db):
        calls.append((query, db))
        return results

    monkeypatch.setattr(nodes, "hybrid_search", fake_hybrid_search)
    db = object()
    state = state_with(search_query="rewritten search query",
                       previous_queries=["What is knowledge distillation?"],
                       context_sufficient=True, evaluation_reason="old")
    before = copy.deepcopy(state)

    update = retrieve_node(state, db)

    # Retrieval uses the CURRENT search query, not the question.
    assert calls == [("rewritten search query", db)]
    assert update == {
        "retrieved_documents": results,
        "previous_queries": ["What is knowledge distillation?",
                             "rewritten search query"],
        "last_chunk_ids": [1, 2],
        "retrieval_unchanged": False,
        "context_sufficient": False,   # reset for the new documents
        "evaluation_reason": None,
    }
    assert state == before  # input state (and its lists) not mutated


def test_retrieve_node_empty_results(monkeypatch):
    monkeypatch.setattr(nodes, "hybrid_search", lambda query, db: [])
    update = retrieve_node(state_with(), object())
    assert update["retrieved_documents"] == []
    assert update["previous_queries"] == ["What is knowledge distillation?"]


def test_retrieve_node_propagates_failures(monkeypatch):
    def broken(query, db):
        raise ConnectionError("database down")

    monkeypatch.setattr(nodes, "hybrid_search", broken)
    with pytest.raises(ConnectionError):
        retrieve_node(state_with(), object())


# ---------------------------------------------------------------- evaluate

def test_evaluate_passes_question_and_formatted_context(chain):
    docs = [doc(1, "alpha"), doc(2, "beta")]
    evaluate_node(state_with(docs))
    assert chain.inputs == [{
        "question": "What is knowledge distillation?",
        "context": format_context(docs),
    }]


def test_evaluate_sufficient(chain):
    chain.result = ok(True, "Directly explains the concept.")
    assert evaluate_node(state_with([doc(1)])) == {
        "context_sufficient": True,
        "evaluation_reason": "Directly explains the concept.",
    }


def test_evaluate_insufficient(chain):
    chain.result = ok(False, "Context is about ML, not earnings.")
    assert evaluate_node(state_with([doc(1)])) == {
        "context_sufficient": False,
        "evaluation_reason": "Context is about ML, not earnings.",
    }


def test_evaluate_empty_retrieval_skips_llm(monkeypatch):
    def forbidden():
        raise AssertionError("evaluator must not be called")

    monkeypatch.setattr(nodes, "get_evaluation_chain", forbidden)
    assert evaluate_node(state_with([])) == {
        "context_sufficient": False,
        "evaluation_reason": "No documents retrieved.",
    }


def test_evaluate_parsing_error_raises(chain):
    chain.result = {"raw": object(), "parsed": None,
                    "parsing_error": ValueError("bad json")}
    with pytest.raises(ContextEvaluationError, match="malformed") as info:
        evaluate_node(state_with([doc(1)]))
    assert isinstance(info.value.__cause__, ValueError)


@pytest.mark.parametrize("result", [
    {"raw": object(), "parsed": None, "parsing_error": None},
    {"raw": object(), "parsed": {"sufficient": True}, "parsing_error": None},
    "not a dict",
])
def test_evaluate_missing_or_wrong_parsed_raises(chain, result):
    chain.result = result
    with pytest.raises(ContextEvaluationError):
        evaluate_node(state_with([doc(1)]))


def test_evaluate_operational_failure_is_not_abstention(chain):
    chain.error = TimeoutError("OpenAI timeout")
    with pytest.raises(TimeoutError):
        evaluate_node(state_with([doc(1)]))


def test_evaluate_does_not_mutate_state_or_documents(chain):
    docs = [doc(1), doc(2)]
    state = state_with(docs)
    before = copy.deepcopy(state)
    evaluate_node(state)
    assert state == before


def test_context_evaluation_schema_validates():
    assert ContextEvaluation(sufficient=False, reason="r").sufficient is False
    with pytest.raises(ValidationError):
        ContextEvaluation(reason="missing sufficient")


def test_evaluation_chain_uses_structured_output():
    """Build the real chain (no network call) and inspect its shape."""
    nodes.get_evaluation_chain.cache_clear()
    try:
        chain = nodes.get_evaluation_chain()
        assert chain.first is nodes.CONTEXT_EVALUATION_PROMPT
        assert nodes.get_evaluation_chain() is chain  # cached
        assert "ContextEvaluation" in repr(chain)
    finally:
        nodes.get_evaluation_chain.cache_clear()


# ---------------------------------------------------------------- generate

def test_generate_node_uses_existing_chain(monkeypatch):
    calls = []

    def fake_generate_answer(question, context):
        calls.append((question, context))
        return "KD transfers knowledge [Source 1]."

    monkeypatch.setattr(nodes, "generate_answer", fake_generate_answer)
    docs = [doc(17, "alpha"), doc(21, "beta", similarity=None)]
    state = state_with(docs, context_sufficient=True)
    before = copy.deepcopy(state)

    update = generate_node(state)

    assert calls == [("What is knowledge distillation?", format_context(docs))]
    assert update == {
        "answer": "KD transfers knowledge [Source 1].",
        "sources": format_sources(docs),
    }
    assert [s["source_id"] for s in update["sources"]] == [1, 2]
    assert update["sources"][1]["similarity"] is None
    assert state == before


# ---------------------------------------------------------------- abstain

def test_abstain_node_makes_no_calls(no_external_calls):
    update = abstain_node(state_with([doc(1)], context_sufficient=False,
                                     evaluation_reason="off topic"))
    assert update == {"answer": ABSTENTION_MESSAGE, "sources": []}
    assert ABSTENTION_MESSAGE == (
        "The available documents do not contain sufficient information "
        "to answer your question."
    )


def test_abstain_node_does_not_drop_evaluation_reason():
    update = abstain_node(state_with(evaluation_reason="why"))
    assert "evaluation_reason" not in update  # left intact in state


# ---------------------------------------------------------------- routing

def test_route_true_to_generate(no_external_calls):
    assert route_after_evaluation(state_with(context_sufficient=True)) \
        == "generate"


def test_route_false_to_abstain(no_external_calls):
    assert route_after_evaluation(state_with(context_sufficient=False)) \
        == "abstain"


@pytest.mark.parametrize("value", ["yes", 1, None, "true"])
def test_route_non_boolean_values_abstain(value):
    assert route_after_evaluation(state_with(context_sufficient=value)) \
        == "abstain"

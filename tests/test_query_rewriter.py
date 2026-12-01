"""Query rewriter: structured output handling, normalization, rewrite_node.

The rewrite chain is replaced with a fake; no OpenAI calls.
"""

import copy
from types import SimpleNamespace

import pytest

from app.agents import nodes, rewriter
from app.agents.prompts import QUERY_REWRITE_PROMPT
from app.agents.rewriter import (
    MAX_QUERY_LENGTH,
    QueryRewriteError,
    RewrittenQuery,
    normalize_query,
    rewrite_query,
)
from app.agents.state import initial_state


class FakeChain:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.inputs = []

    def invoke(self, inputs):
        self.inputs.append(inputs)
        if self.error:
            raise self.error
        return self.result


def ok(query):
    return {"raw": None, "parsing_error": None,
            "parsed": RewrittenQuery(query=query)}


@pytest.fixture
def chain(monkeypatch):
    fake = FakeChain(result=ok("model compression knowledge distillation"))
    monkeypatch.setattr(rewriter, "get_rewrite_chain", lambda: fake)
    return fake


@pytest.fixture
def budget(monkeypatch):
    def set_budget(n):
        monkeypatch.setattr(nodes, "get_settings",
                            lambda: SimpleNamespace(MAX_RETRIEVAL_RETRIES=n))
    set_budget(2)
    return set_budget


def rewrite_state(**overrides):
    state = initial_state("How do companies make massive AI models smaller?")
    state.update(
        previous_queries=["How do companies make massive AI models smaller?"],
        evaluation_reason="Context covers architecture, not compression.",
        retrieved_documents=[{"chunk_id": 1}],
    )
    state.update(overrides)
    return state


# ---------------------------------------------------------------- normalize

@pytest.mark.parametrize("variant", [
    "Knowledge Distillation", "knowledge distillation",
    "knowledge   distillation", "  KNOWLEDGE\tdistillation\n",
])
def test_normalize_query_variants(variant):
    assert normalize_query(variant) == "knowledge distillation"


def test_normalize_query_empty():
    assert normalize_query("   \n\t") == ""


# ---------------------------------------------------------------- rewrite_query

def test_rewrite_query_passes_all_inputs(chain):
    rewrite_query(
        question="Original Q?",
        search_query="current query",
        evaluation_reason="feedback text",
        previous_queries=["q one", "q two"],
    )
    assert chain.inputs == [{
        "question": "Original Q?",
        "search_query": "current query",
        "evaluation_reason": "feedback text",
        "previous_queries": "- q one\n- q two",
    }]


def test_rewrite_query_placeholders_for_empty_inputs(chain):
    rewrite_query("Q", "Q", "", [])
    assert chain.inputs[0]["evaluation_reason"] == "(none)"
    assert chain.inputs[0]["previous_queries"] == "(none)"


def test_rewrite_query_collapses_whitespace(chain):
    chain.result = ok("  neural network \n model   compression  ")
    assert rewrite_query("Q", "Q", "r", []) == "neural network model compression"


@pytest.mark.parametrize("raw", ["", "   ", "\n\t"])
def test_rewrite_query_empty_is_unusable_not_error(chain, raw):
    chain.result = ok(raw)
    assert rewrite_query("Q", "Q", "r", []) == ""


def test_rewrite_query_length_limit(chain):
    chain.result = ok("a" * MAX_QUERY_LENGTH)
    assert len(rewrite_query("Q", "Q", "r", [])) == MAX_QUERY_LENGTH
    chain.result = ok("a" * (MAX_QUERY_LENGTH + 1))
    assert rewrite_query("Q", "Q", "r", []) == ""


@pytest.mark.parametrize("result", [
    {"raw": None, "parsed": None, "parsing_error": ValueError("bad json")},
    {"raw": None, "parsed": None, "parsing_error": None},
    {"raw": None, "parsed": {"query": "dict not model"}, "parsing_error": None},
    "not a dict",
])
def test_rewrite_query_malformed_output_raises(chain, result):
    chain.result = result
    with pytest.raises(QueryRewriteError):
        rewrite_query("Q", "Q", "r", [])


def test_rewrite_query_api_failure_propagates(chain):
    chain.error = TimeoutError("OpenAI timeout")
    with pytest.raises(TimeoutError):
        rewrite_query("Q", "Q", "r", [])


def test_rewrite_chain_uses_structured_output():
    rewriter.get_rewrite_chain.cache_clear()
    try:
        built = rewriter.get_rewrite_chain()
        assert built.first is QUERY_REWRITE_PROMPT
        assert "RewrittenQuery" in repr(built)
        assert rewriter.get_rewrite_chain() is built
    finally:
        rewriter.get_rewrite_chain.cache_clear()


# ---------------------------------------------------------------- rewrite_node

def test_rewrite_node_accepts_new_query(chain, budget):
    state = rewrite_state()
    before = copy.deepcopy(state)

    update = nodes.rewrite_node(state)

    assert update == {
        "search_query": "model compression knowledge distillation",
        "retry_count": 1,
        "rewrite_exhausted": False,
    }
    assert "question" not in update
    assert "previous_queries" not in update  # appended only by retrieve
    assert state == before  # input not mutated
    assert chain.inputs[0]["question"] == state["question"]
    assert chain.inputs[0]["evaluation_reason"] == state["evaluation_reason"]


@pytest.mark.parametrize("duplicate", [
    "How do companies make massive AI models smaller?",
    "how do companies   make massive ai models SMALLER?",
])
def test_rewrite_node_rejects_duplicates(chain, budget, duplicate):
    chain.result = ok(duplicate)
    assert nodes.rewrite_node(rewrite_state()) == {"rewrite_exhausted": True}


def test_rewrite_node_rejects_duplicate_of_any_earlier_query(chain, budget):
    chain.result = ok("First Rewrite")
    state = rewrite_state(
        previous_queries=["original", "first rewrite"], retry_count=1)
    assert nodes.rewrite_node(state) == {"rewrite_exhausted": True}


def test_rewrite_node_rejects_empty(chain, budget):
    chain.result = ok("   ")
    assert nodes.rewrite_node(rewrite_state()) == {"rewrite_exhausted": True}


def test_rewrite_node_never_exceeds_budget(chain, budget):
    budget(1)
    update = nodes.rewrite_node(rewrite_state(retry_count=1))
    assert update == {"rewrite_exhausted": True}
    assert chain.inputs == []  # rewriter LLM not called


def test_rewrite_node_increments_from_current_count(chain, budget):
    update = nodes.rewrite_node(rewrite_state(retry_count=1,
                                              previous_queries=["a", "b"]))
    assert update["retry_count"] == 2


def test_rewrite_node_propagates_operational_failures(chain, budget):
    chain.result = {"raw": None, "parsed": None,
                    "parsing_error": ValueError("bad")}
    with pytest.raises(QueryRewriteError):
        nodes.rewrite_node(rewrite_state())


def test_rewrite_node_does_not_log_query_text(chain, budget, caplog):
    chain.result = ok("secret-rewritten-query")
    with caplog.at_level("DEBUG"):
        nodes.rewrite_node(rewrite_state(question="secret-question"))
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "accepted=True" in text
    assert "secret-rewritten-query" not in text
    assert "secret-question" not in text

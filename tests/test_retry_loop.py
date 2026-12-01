"""Bounded retry loop: routing decisions, budget enforcement, termination,
and the application-level LLM call budget."""

from types import SimpleNamespace

import pytest

from app.agents import graph as agent_graph
from app.agents import nodes
from app.agents.state import initial_state
from app.core.config import Settings
from tests.agent_harness import Harness


@pytest.fixture
def budget(monkeypatch):
    def set_budget(n):
        monkeypatch.setattr(nodes, "get_settings",
                            lambda: SimpleNamespace(MAX_RETRIEVAL_RETRIES=n))
    set_budget(2)
    return set_budget


def routed_state(**overrides):
    state = initial_state("q")
    state.update(retrieved_documents=[{"chunk_id": 1}],
                 previous_queries=["q"])
    state.update(overrides)
    return state


# ---------------------------------------------------------------- routing

def test_sufficient_routes_to_generate(budget):
    assert nodes.route_after_evaluation(
        routed_state(context_sufficient=True)) == "generate"


def test_insufficient_with_budget_routes_to_rewrite(budget):
    assert nodes.route_after_evaluation(routed_state()) == "rewrite"
    assert nodes.route_after_evaluation(routed_state(retry_count=1)) \
        == "rewrite"


def test_exhausted_budget_routes_to_abstain(budget):
    assert nodes.route_after_evaluation(routed_state(retry_count=2)) \
        == "abstain"


def test_zero_retries_disables_rewriting(budget):
    budget(0)
    assert nodes.route_after_evaluation(routed_state()) == "abstain"


def test_rewrite_exhausted_routes_to_abstain(budget):
    assert nodes.route_after_evaluation(
        routed_state(rewrite_exhausted=True)) == "abstain"


def test_no_documents_routes_to_abstain_without_rewriting(budget):
    assert nodes.route_after_evaluation(
        routed_state(retrieved_documents=[])) == "abstain"


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_non_boolean_sufficiency_never_generates(budget, value):
    assert nodes.route_after_evaluation(
        routed_state(context_sufficient=value)) != "generate"


def test_route_after_rewrite():
    assert nodes.route_after_rewrite(routed_state()) == "retrieve"
    assert nodes.route_after_rewrite(
        routed_state(rewrite_exhausted=True)) == "abstain"


def test_routers_make_no_external_calls(budget, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("routers must not call out")

    for name in ("hybrid_search", "rewrite_query", "generate_answer",
                 "validate_grounding", "get_evaluation_chain"):
        monkeypatch.setattr(nodes, name, forbidden)
    nodes.route_after_evaluation(routed_state())
    nodes.route_after_rewrite(routed_state())
    nodes.route_after_validation(routed_state())


# ---------------------------------------------------------------- config

def test_retry_budget_validation():
    base = {"DATABASE_URL": "postgresql+psycopg://u:p@h/d",
            "OPENAI_API_KEY": "sk-test"}
    assert Settings(**base).MAX_RETRIEVAL_RETRIES == 2
    assert Settings(**base, MAX_RETRIEVAL_RETRIES=0).MAX_RETRIEVAL_RETRIES == 0
    for bad in (-1, 6):
        with pytest.raises(ValueError):
            Settings(**base, MAX_RETRIEVAL_RETRIES=bad)


# ---------------------------------------------------------------- graph loop

@pytest.mark.parametrize("max_retries", [0, 1, 2, 5])
def test_never_more_than_budget_plus_one_retrievals(monkeypatch, max_retries):
    h = Harness(monkeypatch, sufficient=[False], max_retries=max_retries)
    state = h.invoke()
    assert len(h.calls["retrieve"]) == max_retries + 1
    assert state["retry_count"] == max_retries
    assert len(h.calls["rewrite"]) == max_retries
    assert h.calls["generate"] == []
    assert h.trace[-1] == "abstain"


def test_zero_budget_abstains_immediately(monkeypatch):
    h = Harness(monkeypatch, sufficient=[False], max_retries=0)
    h.invoke()
    assert h.trace == ["retrieve", "evaluate", "abstain"]


def test_history_records_each_executed_query_once_in_order(monkeypatch):
    h = Harness(monkeypatch, sufficient=[False], rewrites=["a", "b"])
    state = h.invoke("orig")
    assert state["previous_queries"] == ["orig", "a", "b"]


def test_duplicate_after_first_retry_stops_loop(monkeypatch):
    h = Harness(monkeypatch, sufficient=[False], rewrites=["new", "NEW "])
    state = h.invoke("orig")
    assert h.trace == ["retrieve", "evaluate", "rewrite", "retrieve",
                       "evaluate", "rewrite", "abstain"]
    assert state["retry_count"] == 1       # rejected rewrite not counted


def test_worst_case_llm_call_budget(monkeypatch):
    """R=2, success on the last attempt: 3 evaluations + 2 rewrites +
    1 generation + 1 grounding check = 7 application-level LLM calls."""
    h = Harness(monkeypatch, sufficient=[False, False, True], max_retries=2)
    state = h.invoke()
    assert state["citations_valid"] is True
    assert {k: len(v) for k, v in h.calls.items()} == {
        "retrieve": 3, "evaluate": 3, "rewrite": 2, "generate": 1,
        "grounding": 1}
    assert h.llm_calls == 7


@pytest.mark.parametrize("max_retries", [0, 2, 5])
def test_recursion_limit_covers_longest_valid_path(monkeypatch, max_retries):
    # Longest path: all retries used, then generation + failed validation.
    h = Harness(monkeypatch, sufficient=[False] * max_retries + [True],
                answer="bad [Source 99].", max_retries=max_retries)
    h.invoke()
    steps = len(h.trace)
    assert steps == 3 * max_retries + 5
    assert agent_graph.recursion_limit_for(max_retries) > steps


def test_recursion_limit_is_an_operational_error(monkeypatch):
    from langgraph.errors import GraphRecursionError

    Harness(monkeypatch, sufficient=[False], max_retries=5)
    monkeypatch.setattr(agent_graph, "recursion_limit_for", lambda n: 4)
    with pytest.raises(GraphRecursionError):
        agent_graph.run_agentic_rag("q", db="db")

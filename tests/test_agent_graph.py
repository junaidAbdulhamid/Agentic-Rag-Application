"""Integration tests that execute the real compiled LangGraph workflow.

Paths A–F from the Module 2.3 spec, plus state, isolation, and failure
properties. See tests/agent_harness.py for what is faked.
"""

import pytest

from app.agents import graph as agent_graph
from app.agents import nodes
from app.agents.citation_validator import CitationEvaluation
from app.agents.nodes import ABSTENTION_MESSAGE, GROUNDING_FAILURE_MESSAGE
from app.generation.prompts import NO_ANSWER_TOKEN
from tests.agent_harness import Harness, doc

PATH_A = ["retrieve", "evaluate", "generate", "validate"]
PATH_B = ["retrieve", "evaluate", "rewrite", "retrieve", "evaluate",
          "generate", "validate"]
PATH_C = ["retrieve", "evaluate", "rewrite", "retrieve", "evaluate",
          "rewrite", "retrieve", "evaluate", "abstain"]
PATH_D = ["retrieve", "evaluate", "rewrite", "abstain"]
PATH_E_F = ["retrieve", "evaluate", "generate", "validate", "abstain"]


def test_path_a_first_retrieval_succeeds(monkeypatch):
    h = Harness(monkeypatch, sufficient=[True],
                answer="KD transfers knowledge [Source 1].")
    state = h.invoke("What is KD?")
    assert h.trace == PATH_A
    assert state["answer"] == "KD transfers knowledge [Source 1]."
    assert state["citations_valid"] is True
    assert [s["source_id"] for s in state["sources"]] == [1]  # cited only
    assert h.calls["retrieve"] == ["What is KD?"]


def test_path_b_success_after_rewrite(monkeypatch):
    h = Harness(monkeypatch, sufficient=[False, True])
    state = h.invoke("How do companies make massive AI models smaller?")
    assert h.trace == PATH_B
    assert h.calls["retrieve"] == [
        "How do companies make massive AI models smaller?", "rewrite 1"]
    assert state["previous_queries"] == h.calls["retrieve"]
    assert state["retry_count"] == 1
    assert state["citations_valid"] is True


def test_path_c_all_attempts_fail(monkeypatch):
    h = Harness(monkeypatch, sufficient=[False], max_retries=2)
    state = h.invoke("Apple earnings?")
    assert h.trace == PATH_C
    assert len(h.calls["retrieve"]) == 3          # MAX_RETRIEVAL_RETRIES + 1
    assert state["retry_count"] == 2
    assert state["answer"] == ABSTENTION_MESSAGE
    assert state["sources"] == []
    assert h.calls["generate"] == []              # never generated


def test_path_d_duplicate_rewrite(monkeypatch):
    h = Harness(monkeypatch, sufficient=[False],
                rewrites=["  ORIGINAL   question "])
    state = h.invoke("original question")
    assert h.trace == PATH_D
    assert state["rewrite_exhausted"] is True
    assert state["retry_count"] == 0              # rejected: not counted
    assert len(h.calls["retrieve"]) == 1
    assert state["answer"] == ABSTENTION_MESSAGE


def test_path_e_structural_citation_failure(monkeypatch):
    h = Harness(monkeypatch,
                answer="Knowledge distillation reduces complexity [Source 99].")
    state = h.invoke()
    assert h.trace == PATH_E_F
    assert h.calls["grounding"] == []             # semantic check skipped
    assert state["citation_errors"] == ["Source 99 does not exist."]
    assert state["answer"] == GROUNDING_FAILURE_MESSAGE
    assert state["sources"] == []


def test_path_f_semantic_citation_failure(monkeypatch):
    h = Harness(monkeypatch,
                answer="KD reduces inference costs by exactly 90% [Source 1].",
                grounding=CitationEvaluation(
                    valid=False,
                    unsupported_claims=["'exactly 90%' is not supported"]))
    state = h.invoke()
    assert h.trace == PATH_E_F
    assert len(h.calls["grounding"]) == 1
    assert state["answer"] == GROUNDING_FAILURE_MESSAGE
    assert "90%" not in state["answer"]
    assert state["sources"] == []


def test_generation_level_abstention_terminates(monkeypatch):
    h = Harness(monkeypatch, answer=NO_ANSWER_TOKEN)
    state = h.invoke()
    assert h.trace == PATH_E_F
    assert state["generation_abstained"] is True
    assert state["answer"] == ABSTENTION_MESSAGE
    assert h.calls["grounding"] == []


def test_original_question_is_used_for_judgment_and_generation(monkeypatch):
    h = Harness(monkeypatch, sufficient=[False, False, True])
    state = h.invoke("THE ORIGINAL QUESTION")
    assert state["question"] == "THE ORIGINAL QUESTION"
    assert state["search_query"] == "rewrite 2"   # only search_query changed
    assert h.calls["retrieve"] == ["THE ORIGINAL QUESTION", "rewrite 1",
                                   "rewrite 2"]
    assert all(c["question"] == "THE ORIGINAL QUESTION"
               for c in h.calls["evaluate"] + h.calls["generate"]
               + h.calls["rewrite"] + h.calls["grounding"])


def test_rewriter_receives_feedback_and_history(monkeypatch):
    h = Harness(monkeypatch, sufficient=[False, False, True])
    h.invoke("Q")
    assert h.calls["rewrite"] == [
        {"question": "Q", "search_query": "Q", "evaluation_reason": "reason 1",
         "previous_queries": ["Q"]},
        {"question": "Q", "search_query": "rewrite 1",
         "evaluation_reason": "reason 2",
         "previous_queries": ["Q", "rewrite 1"]},
    ]


def test_empty_corpus_skips_evaluator_and_rewriter(monkeypatch):
    h = Harness(monkeypatch, documents=[])
    state = h.invoke()
    assert h.trace == ["retrieve", "evaluate", "abstain"]
    assert h.llm_calls == 0
    assert state["evaluation_reason"] == "No documents retrieved."


def test_invocations_do_not_share_state_or_dependencies(monkeypatch):
    h = Harness(monkeypatch, sufficient=[False, True])
    first = h.invoke("first", db="db-A")
    h.sufficient, h.trace = [True], []
    second = h.invoke("second", db="db-B")
    assert set(h.dbs_seen[:2]) == {"db-A"} and h.dbs_seen[2:] == ["db-B"]
    assert first["previous_queries"] == ["first", "rewrite 1"]
    assert second["previous_queries"] == ["second"]
    assert second["retry_count"] == 0


def test_compiled_graph_is_reused_and_holds_no_session():
    graph = agent_graph.get_agent_graph()
    assert agent_graph.get_agent_graph() is graph
    assert not hasattr(graph, "db")


@pytest.mark.parametrize("stage", ["retrieve", "evaluate", "rewrite",
                                   "generate", "grounding"])
def test_operational_failures_propagate(monkeypatch, stage):
    h = Harness(monkeypatch, sufficient=[False, True])

    def boom(*args, **kwargs):
        raise RuntimeError(f"{stage} failed")

    if stage == "retrieve":
        monkeypatch.setattr(nodes, "hybrid_search", boom)
    elif stage == "evaluate":
        monkeypatch.setattr(nodes, "get_evaluation_chain",
                            lambda: type("B", (), {"invoke": staticmethod(boom)})())
    elif stage == "rewrite":
        monkeypatch.setattr(nodes, "rewrite_query", boom)
    elif stage == "generate":
        monkeypatch.setattr(nodes, "generate_answer", boom)
    else:
        monkeypatch.setattr(nodes, "validate_grounding", boom)

    with pytest.raises(RuntimeError, match=f"{stage} failed"):
        h.invoke()
    assert "abstain" not in h.trace  # failure is never an abstention


def test_graph_structure():
    g = agent_graph.get_agent_graph().get_graph()
    assert set(g.nodes) == {"__start__", "retrieve", "evaluate", "rewrite",
                            "generate", "validate", "abstain", "__end__"}
    edges = {(e.source, e.target, e.conditional) for e in g.edges}
    assert edges == {
        ("__start__", "retrieve", False),
        ("retrieve", "evaluate", False),
        ("evaluate", "generate", True),
        ("evaluate", "rewrite", True),
        ("evaluate", "abstain", True),
        ("rewrite", "retrieve", True),
        ("rewrite", "abstain", True),
        ("generate", "validate", False),
        ("validate", "__end__", True),
        ("validate", "abstain", True),
        ("abstain", "__end__", False),
    }


def test_run_agentic_rag_returns_public_fields_only(monkeypatch):
    Harness(monkeypatch)
    result = agent_graph.run_agentic_rag("q", db="db")
    assert set(result) == {"answer", "sources"}


def test_run_agentic_rag_logs_outcome_without_sensitive_text(monkeypatch,
                                                             caplog):
    Harness(monkeypatch, sufficient=[False], rewrites=["secret-rewrite",
                                                       "other"])
    secret = "my-sensitive-question"
    with caplog.at_level("INFO"):
        agent_graph.run_agentic_rag(secret, db="db")
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "outcome=abstained" in messages
    assert "cause=retries_exhausted" in messages
    assert "retrievals=3" in messages
    assert secret not in messages and "secret-rewrite" not in messages

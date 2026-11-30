"""Integration tests that execute the real compiled LangGraph workflow.

Only the external dependencies used *inside* nodes are faked
(hybrid_search, the evaluation chain, generate_answer). Graph wiring,
routing, state merging, and runtime-context injection are real.
"""

import pytest

from app.agents import graph as agent_graph
from app.agents import nodes
from app.agents.nodes import ABSTENTION_MESSAGE, ContextEvaluation
from app.agents.state import AgentContext, initial_state


def doc(chunk_id):
    return {"chunk_id": chunk_id, "document_id": 1, "filename": "f.pdf",
            "content": f"content {chunk_id}", "page_number": chunk_id,
            "similarity": 0.8, "keyword_score": None,
            "rrf_score": 0.02, "rerank_score": 5.0}


class Harness:
    """Fakes external calls and records the order in which nodes ran."""

    def __init__(self, monkeypatch, documents, sufficient=True):
        self.trace = []
        self.dbs_seen = []
        self.documents = documents
        self.sufficient = sufficient
        self.evaluator_calls = 0

        harness = self

        class FakeChain:
            def invoke(self, inputs):
                harness.trace.append("evaluate_llm")
                harness.evaluator_calls += 1
                return {"raw": None, "parsing_error": None,
                        "parsed": ContextEvaluation(
                            sufficient=harness.sufficient, reason="test")}

        def fake_hybrid_search(query, db):
            harness.trace.append("retrieve")
            harness.dbs_seen.append(db)
            return harness.documents

        def fake_generate_answer(question, context):
            harness.trace.append("generate")
            return f"answer to {question}"

        original_abstain = nodes.abstain_node

        def traced_abstain(state, run_id="-"):
            harness.trace.append("abstain")
            return original_abstain(state, run_id=run_id)

        monkeypatch.setattr(nodes, "hybrid_search", fake_hybrid_search)
        monkeypatch.setattr(nodes, "get_evaluation_chain", lambda: FakeChain())
        monkeypatch.setattr(nodes, "generate_answer", fake_generate_answer)
        monkeypatch.setattr(nodes, "abstain_node", traced_abstain)


def invoke(question="q", db="db"):
    return agent_graph.get_agent_graph().invoke(
        initial_state(question),
        context=AgentContext(db=db, run_id="test")
    )


def test_sufficient_path(monkeypatch):
    h = Harness(monkeypatch, [doc(1), doc(2)], sufficient=True)
    state = invoke("What is KD?")
    assert h.trace == ["retrieve", "evaluate_llm", "generate"]
    assert state["answer"] == "answer to What is KD?"
    assert [s["source_id"] for s in state["sources"]] == [1, 2]


def test_insufficient_path(monkeypatch):
    h = Harness(monkeypatch, [doc(1)], sufficient=False)
    state = invoke()
    assert h.trace == ["retrieve", "evaluate_llm", "abstain"]
    assert "generate" not in h.trace
    assert state["answer"] == ABSTENTION_MESSAGE
    assert state["sources"] == []


def test_empty_retrieval_skips_evaluator_and_abstains(monkeypatch):
    h = Harness(monkeypatch, [], sufficient=True)
    state = invoke()
    assert h.trace == ["retrieve", "abstain"]
    assert h.evaluator_calls == 0
    assert state["evaluation_reason"] == "No documents retrieved."
    assert state["answer"] == ABSTENTION_MESSAGE


def test_state_is_carried_between_nodes(monkeypatch):
    docs = [doc(7)]
    Harness(monkeypatch, docs, sufficient=True)
    state = invoke("original question")
    assert state["question"] == "original question"  # preserved
    assert state["retrieved_documents"] == docs
    assert state["context_sufficient"] is True
    assert state["evaluation_reason"] == "test"
    assert state["sources"][0]["chunk_id"] == 7


def test_invocations_do_not_share_state_or_dependencies(monkeypatch):
    h = Harness(monkeypatch, [doc(1)], sufficient=True)
    first = invoke("first", db="db-A")

    h.documents, h.sufficient = [], True
    second = invoke("second", db="db-B")

    assert h.dbs_seen == ["db-A", "db-B"]
    assert first["question"] == "first" and second["question"] == "second"
    assert second["retrieved_documents"] == []
    assert second["sources"] == [] and first["sources"] != []


def test_compiled_graph_is_reused_and_holds_no_session():
    graph = agent_graph.get_agent_graph()
    assert agent_graph.get_agent_graph() is graph
    assert not hasattr(graph, "db")


@pytest.mark.parametrize("stage", ["retrieve", "evaluate", "generate"])
def test_failures_propagate(monkeypatch, stage):
    h = Harness(monkeypatch, [doc(1)], sufficient=True)

    def boom(*args, **kwargs):
        raise RuntimeError(f"{stage} failed")

    if stage == "retrieve":
        monkeypatch.setattr(nodes, "hybrid_search", boom)
    elif stage == "evaluate":
        class Broken:
            invoke = staticmethod(boom)
        monkeypatch.setattr(nodes, "get_evaluation_chain", lambda: Broken())
    else:
        monkeypatch.setattr(nodes, "generate_answer", boom)

    with pytest.raises(RuntimeError, match=f"{stage} failed"):
        invoke()
    assert "abstain" not in h.trace  # failure is never an abstention


def test_graph_structure():
    g = agent_graph.get_agent_graph().get_graph()
    assert set(g.nodes) == {"__start__", "retrieve", "evaluate",
                            "generate", "abstain", "__end__"}
    edges = {(e.source, e.target, e.conditional) for e in g.edges}
    assert edges == {
        ("__start__", "retrieve", False),
        ("retrieve", "evaluate", False),
        ("evaluate", "generate", True),
        ("evaluate", "abstain", True),
        ("generate", "__end__", False),
        ("abstain", "__end__", False),
    }


def test_run_agentic_rag_returns_public_fields_only(monkeypatch):
    Harness(monkeypatch, [doc(1)], sufficient=True)
    result = agent_graph.run_agentic_rag("q", db="db")
    assert set(result) == {"answer", "sources"}


def test_run_agentic_rag_logs_outcome_without_question(monkeypatch, caplog):
    Harness(monkeypatch, [doc(1)], sufficient=False)
    secret = "my-sensitive-question"
    with caplog.at_level("INFO"):
        agent_graph.run_agentic_rag(secret, db="db")
    messages = [r.getMessage() for r in caplog.records]
    assert any("outcome=abstained" in m for m in messages)
    assert any("node=abstain cause=evaluator_insufficient" in m
               for m in messages)
    assert all(secret not in m for m in messages)

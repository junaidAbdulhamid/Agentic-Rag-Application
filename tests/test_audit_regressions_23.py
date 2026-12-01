"""Regression tests for the post-Module-2.3 audit findings #1–#5.

Each section reproduces the original failure and asserts the fixed
behaviour. No OpenAI calls; see tests/agent_harness.py.
"""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.agents import graph as agent_graph
from app.agents import nodes
from app.agents.citation_validator import validate_citations
from app.agents.nodes import (
    ABSTENTION_MESSAGE,
    GROUNDING_FAILURE_MESSAGE,
    UNCHANGED_DOCUMENTS_REASON,
)
from app.agents.state import initial_state
from app.api.schemas.routes import query as query_route
from app.db.session import get_db
from app.generation import pipeline
from app.generation.prompts import NO_ANSWER_TOKEN, is_no_answer
from app.main import app
from tests.agent_harness import Harness, doc

SOURCES = [{"source_id": i} for i in (1, 2, 3)]


# ===========================================================================
# #1  Retries returning the same chunks are not re-judged by the LLM
# ===========================================================================

def test_identical_retry_documents_skip_evaluator(monkeypatch):
    h = Harness(monkeypatch, sufficient=[False], same_documents=True)
    state = h.invoke()
    assert len(h.calls["retrieve"]) == 3          # budget still bounds loop
    assert len(h.calls["evaluate"]) == 1          # only the first attempt
    assert state["answer"] == ABSTENTION_MESSAGE


def test_identical_documents_cannot_flip_into_an_answer(monkeypatch):
    # Before the fix, a second LLM judgment of the SAME evidence returning
    # True produced an answer. Now the earlier verdict stands.
    h = Harness(monkeypatch, sufficient=[False, True], same_documents=True)
    state = h.invoke()
    assert h.calls["generate"] == []
    assert state["citations_valid"] is False
    assert state["answer"] == ABSTENTION_MESSAGE


def test_rewriter_is_told_documents_were_unchanged(monkeypatch):
    h = Harness(monkeypatch, sufficient=[False], same_documents=True)
    h.invoke()
    assert h.calls["rewrite"][1]["evaluation_reason"] == \
        UNCHANGED_DOCUMENTS_REASON


def test_reordered_same_chunks_count_as_unchanged(monkeypatch):
    calls = []

    def fake_hybrid_search(query, db):
        calls.append(query)
        docs = [doc(1), doc(2)]
        return docs if len(calls) == 1 else list(reversed(docs))

    monkeypatch.setattr(nodes, "hybrid_search", fake_hybrid_search)
    first = nodes.retrieve_node(initial_state("q"), db=None)
    state = dict(initial_state("q"), **first, search_query="rewrite")
    second = nodes.retrieve_node(state, db=None)
    assert first["retrieval_unchanged"] is False
    assert second["retrieval_unchanged"] is True


def test_different_documents_are_evaluated(monkeypatch):
    h = Harness(monkeypatch, sufficient=[False, True])   # distinct chunks
    state = h.invoke()
    assert len(h.calls["evaluate"]) == 2
    assert state["citations_valid"] is True


def test_partially_overlapping_documents_are_evaluated(monkeypatch):
    h = Harness(monkeypatch, sufficient=[False, True])
    original = h.documents_for_attempt
    h.documents_for_attempt = lambda attempt: (
        original(1) if attempt == 1 else [doc(1), doc(99)])
    h.invoke()
    assert len(h.calls["evaluate"]) == 2


# ===========================================================================
# #2  Bracketed prose is not mistaken for a malformed citation
# ===========================================================================

@pytest.mark.parametrize("answer", [
    "Clone the [source code] repository first [Source 1].",
    "See the [Sources and Methods] section [Source 1].",
    "The [Source Data] table lists inputs [Source 2].",
    "Open [source control] settings [Source 1] [Source 3].",
])
def test_bracketed_prose_does_not_reject_valid_answer(answer):
    assert validate_citations(answer, SOURCES)["valid"] is True


@pytest.mark.parametrize("marker", [
    "[Source]", "[Source:]", "[Source 0]", "[Source 1, 2]", "[Sources 1-3]",
    "[Source one]", "[Sources two and three]", "[source 1]", "[Source #2]",
])
def test_real_malformed_citations_still_rejected(marker):
    result = validate_citations(f"Claim [Source 1]. Other {marker}.", SOURCES)
    assert result["valid"] is False
    assert any("Malformed" in e for e in result["errors"])


def test_unclosed_prose_bracket_is_ignored_but_unclosed_citation_is_not():
    assert validate_citations("A [Source 1]. See [source code here",
                              SOURCES)["valid"] is True
    assert validate_citations("A [Source 1]. See [Source 2 and more",
                              SOURCES)["valid"] is False


# ===========================================================================
# #3  Baseline never shows a decorated no-answer token to users
# #5  Agentic path treats decorated tokens as generation abstention
# ===========================================================================

NEAR_MISSES = [
    NO_ANSWER_TOKEN, f"{NO_ANSWER_TOKEN}.", f'"{NO_ANSWER_TOKEN}"',
    f"**{NO_ANSWER_TOKEN}**", f"`{NO_ANSWER_TOKEN}`",
    NO_ANSWER_TOKEN.lower(), "Insufficient context", "insufficient-context!",
    f"  {NO_ANSWER_TOKEN}\n",
]

NOT_TOKENS = [
    f"{NO_ANSWER_TOKEN} because the context lacks earnings data",
    f"The answer is {NO_ANSWER_TOKEN}",
    "INSUFFICIENT", "", "   ",
    "Knowledge distillation transfers knowledge [Source 1].",
]


@pytest.mark.parametrize("text", NEAR_MISSES)
def test_is_no_answer_accepts_decorated_token(text):
    assert is_no_answer(text) is True


@pytest.mark.parametrize("text", NOT_TOKENS)
def test_is_no_answer_rejects_other_text(text):
    assert is_no_answer(text) is False


@pytest.mark.parametrize("raw", NEAR_MISSES)
def test_baseline_never_returns_token(monkeypatch, raw):
    monkeypatch.setattr(pipeline, "hybrid_search", lambda query, db: [doc(1)])
    monkeypatch.setattr(pipeline, "generate_answer",
                        lambda question, context: raw)
    result = pipeline.run_rag_pipeline("q", None)
    assert result == {"answer": "No relevant documents are available.",
                      "sources": []}


@pytest.mark.parametrize("raw", NEAR_MISSES)
def test_agentic_decorated_token_is_generation_abstention(monkeypatch, raw):
    h = Harness(monkeypatch, answer=raw)
    state = h.invoke()
    assert state["generation_abstained"] is True
    assert state["answer"] == ABSTENTION_MESSAGE          # not grounding msg
    assert state["answer"] != GROUNDING_FAILURE_MESSAGE
    assert h.calls["grounding"] == []


def test_token_embedded_in_answer_is_still_validated(monkeypatch):
    h = Harness(monkeypatch,
                answer=f"{NO_ANSWER_TOKEN} but here is a guess anyway.")
    state = h.invoke()
    assert state["generation_abstained"] is False
    assert state["answer"] == GROUNDING_FAILURE_MESSAGE   # no citations


# ===========================================================================
# #4  Agentic requests have a wall-clock deadline (HTTP 503)
# ===========================================================================

def test_deadline_stops_graph_before_next_step(monkeypatch):
    h = Harness(monkeypatch, sufficient=[False], deadline_seconds=100.0)
    clock = [1000.0]
    monkeypatch.setattr(agent_graph.time, "monotonic", lambda: clock[0])

    original = nodes.evaluate_node

    def slow_evaluate(state, run_id="-"):
        clock[0] += 150.0                      # this step takes too long
        return original(state, run_id=run_id)

    monkeypatch.setattr(nodes, "evaluate_node", slow_evaluate)

    with pytest.raises(agent_graph.RequestDeadlineExceeded,
                       match="before step 'rewrite'"):
        agent_graph.run_agentic_rag("q", db="db")
    assert h.calls["rewrite"] == []            # no further paid work
    assert len(h.calls["retrieve"]) == 1


def test_no_deadline_hit_on_normal_request(monkeypatch):
    Harness(monkeypatch, deadline_seconds=120.0)
    result = agent_graph.run_agentic_rag("q", db="db")
    assert result["answer"] == "Grounded answer [Source 1]."


def test_abstention_is_never_blocked_by_deadline(monkeypatch):
    from app.agents.state import AgentContext

    Harness(monkeypatch, documents=[])
    state = agent_graph.get_agent_graph().invoke(
        initial_state("q"),
        context=AgentContext(db="db", run_id="t", deadline=None))
    assert state["answer"] == ABSTENTION_MESSAGE


def test_deadline_returns_503_over_http(monkeypatch):
    def timed_out(question, db):
        raise agent_graph.RequestDeadlineExceeded("deadline")

    monkeypatch.setattr(query_route, "get_settings",
                        lambda: SimpleNamespace(RAG_MODE="agentic"))
    monkeypatch.setattr(query_route, "run_agentic_rag", timed_out)
    app.dependency_overrides[get_db] = lambda: None
    try:
        with TestClient(app) as client:
            response = client.post("/query", json={"question": "q"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "5"
    assert response.json() == {
        "detail": "The request took too long to process. Please try again."}


def test_deadline_setting_validation():
    from app.core.config import Settings

    base = {"DATABASE_URL": "postgresql+psycopg://u:p@h/d",
            "OPENAI_API_KEY": "sk-test"}
    assert Settings(**base).REQUEST_DEADLINE_SECONDS == 120.0
    for bad in (0, -5):
        with pytest.raises(ValueError):
            Settings(**base, REQUEST_DEADLINE_SECONDS=bad)

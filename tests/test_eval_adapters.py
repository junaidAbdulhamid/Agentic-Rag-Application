"""System adapters: standardized outputs from the REAL pipeline / graph code.

Only external calls are faked (retrieval, generation, agent LLM steps);
pipeline logic, the compiled LangGraph workflow, routing, and the retry
budget are real. No OpenAI calls, no database.
"""

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.agents import graph as agent_graph
from app.agents.citation_validator import CitationEvaluation
from app.agents.nodes import ABSTENTION_MESSAGE, GROUNDING_FAILURE_MESSAGE
from app.db.session import get_db
from app.evaluation import adapters
from app.evaluation.adapters import AgenticAdapter, make_hybrid_adapter, make_vector_adapter
from app.evaluation.telemetry import track_usage
from app.generation import pipeline
from app.generation.prompts import NO_ANSWER_TOKEN
from app.main import app
from tests.agent_harness import Harness, doc


@pytest.fixture
def baseline(monkeypatch):
    """Fake retrieval (both retrievers) + generation for the baselines."""
    calls = {"hybrid": [], "vector": [], "generate": []}
    state = {"docs": [doc(1), doc(2)], "answer": "Answer [Source 2].",
             "error": None}

    def hybrid(query, db):
        calls["hybrid"].append((query, db))
        if state["error"]:
            raise state["error"]
        return state["docs"]

    def vector(query, db, top_k):
        calls["vector"].append((query, db, top_k))
        return state["docs"]

    def generate(question, context):
        calls["generate"].append({"question": question, "context": context})
        return state["answer"]

    monkeypatch.setattr(pipeline, "hybrid_search", hybrid)
    monkeypatch.setattr(adapters, "retrieve_documents", vector)
    monkeypatch.setattr(pipeline, "generate_answer", generate)
    return calls, state


# ---------------------------------------------------------------- baselines

def test_hybrid_adapter_standard_output(baseline):
    calls, _ = baseline
    out = make_hybrid_adapter().run("q-1", "What is X?", db="db")
    assert out.ok and out.system == "hybrid" and out.question_id == "q-1"
    assert calls["hybrid"] == [("What is X?", "db")] and calls["vector"] == []
    assert out.answer == "Answer [Source 2]." and out.abstained is False
    assert out.search_queries == ["What is X?"]
    assert out.retrieval_attempts == 1 and out.retry_count == 0
    assert [c.chunk_id for c in out.initial_documents] == [1, 2]
    assert out.initial_documents == out.final_documents
    assert [c.rank for c in out.final_documents] == [1, 2]
    # Sources the API returns (all) vs sources actually cited.
    assert [s["source_id"] for s in out.returned_sources] == [1, 2]
    assert out.cited_source_ids == [2]
    assert out.citation is None            # baselines do not validate
    assert out.usage.llm_calls == 1 and out.usage.embedding_calls == 1
    assert out.latency_ms is not None and out.latency_ms >= 0


def test_vector_adapter_uses_semantic_top_k(baseline):
    from app.core.config import get_settings

    calls, _ = baseline
    out = make_vector_adapter().run("q", "Q?", db="db")
    assert calls["vector"] == [("Q?", "db", get_settings().TOP_K)]
    assert calls["hybrid"] == []
    assert out.system == "vector" and out.ok


def test_baseline_generation_abstention(baseline):
    _, state = baseline
    state["answer"] = f"{NO_ANSWER_TOKEN}."
    out = make_hybrid_adapter().run("q", "Q?", db="db")
    assert out.abstained and out.abstention_reason == "generation_abstained"
    assert out.generated_answer == f"{NO_ANSWER_TOKEN}."
    assert out.answer == pipeline.NO_DOCUMENTS_MESSAGE
    assert out.returned_sources == [] and out.cited_source_ids == []
    assert out.final_documents              # context retrieved before abstain


def test_baseline_empty_retrieval_makes_no_llm_call(baseline):
    calls, state = baseline
    state["docs"] = []
    out = make_hybrid_adapter().run("q", "Q?", db="db")
    assert out.abstained and out.abstention_reason == "no_documents"
    assert calls["generate"] == [] and out.usage.llm_calls == 0
    assert out.usage.usage_complete is True and out.usage.input_tokens == 0


def test_baseline_operational_error_is_captured_not_abstention(baseline):
    _, state = baseline
    state["error"] = ConnectionError("db down at host secret-host")
    out = make_hybrid_adapter().run("q", "Q?", db="db")
    assert not out.ok and out.abstained is False
    assert out.error.type == "ConnectionError"
    assert out.usage.input_tokens is None and not out.usage.usage_complete


def test_mocked_generation_leaves_token_usage_unknown(baseline):
    out = make_hybrid_adapter().run("q", "Q?", db="db")
    # One app-level call happened but no provider usage was observed.
    assert out.usage.llm_calls == 1
    assert out.usage.input_tokens is None
    assert out.usage.output_tokens is None
    assert out.usage.usage_complete is False


def fake_chat(answer="Answer [Source 1].", usage=True):
    message = AIMessage(content=answer, response_metadata={
        "model_name": "gpt-4.1-mini-2025-04-14"})
    if usage:
        message.usage_metadata = {"input_tokens": 120, "output_tokens": 30,
                                  "total_tokens": 150}
    return GenericFakeChatModel(messages=iter([message]))


def test_provider_usage_is_captured_through_langchain(monkeypatch, baseline):
    model = fake_chat()
    monkeypatch.setattr(pipeline, "generate_answer",
                        lambda question, context: model.invoke(question).content)
    out = make_hybrid_adapter().run("q", "Q?", db="db")
    assert out.usage.usage_complete is True
    assert (out.usage.input_tokens, out.usage.output_tokens) == (120, 30)
    assert out.usage.by_model == {"gpt-4.1-mini-2025-04-14": {
        "calls": 1, "input_tokens": 120, "output_tokens": 30}}


def test_call_without_usage_metadata_is_unknown_not_zero():
    with track_usage() as tracker:
        fake_chat(usage=False).invoke("hi")
    totals = tracker.totals(expected_calls=1)
    assert totals["observed_calls"] == 1
    assert totals["input_tokens"] is None and not totals["usage_complete"]


def test_usage_tracking_is_inactive_outside_block():
    with track_usage() as tracker:
        pass
    fake_chat().invoke("hi")
    assert tracker.calls == 0


def test_persisted_output_drops_chunk_text(baseline):
    out = make_hybrid_adapter().run("q", "Q?", db="db")
    data = out.persisted()
    assert "content" not in data["attempts"][0]["documents"][0]
    assert data["search_queries"] == ["Q?"] and data["retrieval_attempts"] == 1


# ---------------------------------------------------------------- agentic

def test_agentic_success_after_retry_captures_every_attempt(monkeypatch):
    h = Harness(monkeypatch, sufficient=[False, True],
                answer="Grounded [Source 1].")
    out = AgenticAdapter().run("q-7", "Original?", db="db")
    assert out.ok and out.system == "agentic" and not out.abstained
    assert out.search_queries == ["Original?", "rewrite 1"]
    assert out.retry_count == 1 and out.retrieval_attempts == 2
    # Initial and final retrievals are distinct (harness shifts chunk ids).
    assert [c.chunk_id for c in out.initial_documents] == [1, 2]
    assert [c.chunk_id for c in out.final_documents] == [1001, 1002]
    assert [d.sufficient for d in out.context_decisions] == [False, True]
    assert [d.llm_skipped for d in out.context_decisions] == [False, False]
    assert out.citation.checked and out.citation.valid
    # Cited-only sources returned; both candidates were retrieved.
    assert [s["source_id"] for s in out.returned_sources] == [1]
    assert out.cited_source_ids == [1]
    # 2 evaluations + 1 rewrite + 1 generation + 1 grounding check.
    assert out.usage.llm_calls == h.llm_calls == 5
    assert out.usage.embedding_calls == 2
    assert out.usage.input_tokens is None     # mocked: unknown, not 0


def test_agentic_structural_rejection_keeps_generated_answer_internal(monkeypatch):
    h = Harness(monkeypatch, answer="Made up [Source 99].")
    out = AgenticAdapter().run("q", "Q?", db="db")
    assert out.abstained and out.answer == GROUNDING_FAILURE_MESSAGE
    assert out.generated_answer == "Made up [Source 99]."   # rejected, internal
    assert out.citation.failed_stage == "structural"
    assert out.abstention_reason == "citation_invalid"
    assert out.returned_sources == []
    # Retrieved context is still captured even though nothing was cited.
    assert [c.chunk_id for c in out.final_documents] == [1, 2]
    assert out.usage.llm_calls == h.llm_calls == 2      # no semantic check


def test_agentic_semantic_rejection(monkeypatch):
    Harness(monkeypatch, grounding=CitationEvaluation(
        valid=False, unsupported_claims=["claim"]))
    out = AgenticAdapter().run("q", "Q?", db="db")
    assert out.citation.failed_stage == "semantic"
    assert out.citation.errors == ["claim"]
    assert out.usage.llm_calls == 3


def test_agentic_generation_abstention(monkeypatch):
    Harness(monkeypatch, answer=NO_ANSWER_TOKEN)
    out = AgenticAdapter().run("q", "Q?", db="db")
    assert out.abstained and out.answer == ABSTENTION_MESSAGE
    assert out.citation.generation_abstained and not out.citation.checked
    assert out.abstention_reason == "generation_abstained"


def test_agentic_skipped_evaluations_are_not_counted(monkeypatch):
    h = Harness(monkeypatch, sufficient=[False], same_documents=True)
    out = AgenticAdapter().run("q", "Q?", db="db")
    assert [d.llm_skipped for d in out.context_decisions] == [False, True, True]
    assert [a.unchanged for a in out.attempts] == [False, True, True]
    assert out.abstention_reason == "retries_exhausted"
    assert out.usage.llm_calls == h.llm_calls == 3   # 1 evaluate + 2 rewrites


def test_agentic_empty_corpus(monkeypatch):
    Harness(monkeypatch, documents=[])
    out = AgenticAdapter().run("q", "Q?", db="db")
    assert out.abstention_reason == "no_documents"
    assert out.usage.llm_calls == 0 and out.usage.usage_complete is True


def test_agentic_operational_error_is_captured(monkeypatch):
    Harness(monkeypatch)
    from app.agents import nodes

    def boom(query, db):
        raise TimeoutError("timeout")

    monkeypatch.setattr(nodes, "hybrid_search", boom)
    out = AgenticAdapter().run("q", "Q?", db="db")
    assert out.error.type == "TimeoutError" and not out.abstained
    assert out.latency_ms is not None


def test_agentic_requests_are_isolated(monkeypatch):
    h = Harness(monkeypatch, sufficient=[False, True])
    first = AgenticAdapter().run("a", "First?", db="db-A")
    h.sufficient = [True]
    second = AgenticAdapter().run("b", "Second?", db="db-B")
    assert h.dbs_seen == ["db-A", "db-A", "db-B"]
    assert first.search_queries == ["First?", "rewrite 1"]
    assert second.search_queries == ["Second?"] and second.retry_count == 0


# ---------------------------------------------------------------- production compatibility

def test_traced_and_untraced_execution_agree(monkeypatch):
    Harness(monkeypatch, sufficient=[False, True])
    plain = agent_graph.execute_agentic_rag("Q?", db="db")
    Harness(monkeypatch, sufficient=[False, True])
    traced = agent_graph.execute_agentic_rag("Q?", db="db", trace=True)
    assert plain.steps == []
    assert [s["node"] for s in traced.steps] == [
        "retrieve", "evaluate", "rewrite", "retrieve", "evaluate",
        "generate", "validate"]
    for key in ("answer", "sources", "previous_queries", "retry_count",
                "citations_valid"):
        assert plain.final_state[key] == traced.final_state[key]


def test_run_rag_pipeline_public_contract_unchanged(baseline):
    result = pipeline.run_rag_pipeline("Q?", "db")
    assert set(result) == {"answer", "sources"}
    assert result == pipeline.execute_rag_pipeline("Q?", "db").public()


@pytest.mark.parametrize("mode", ["agentic", "baseline"])
def test_post_query_response_shape_unchanged(monkeypatch, baseline, mode):
    from types import SimpleNamespace

    from app.api.schemas.routes import query as query_route

    Harness(monkeypatch)
    monkeypatch.setattr(query_route, "get_settings",
                        lambda: SimpleNamespace(RAG_MODE=mode))
    app.dependency_overrides[get_db] = lambda: "db"
    try:
        with TestClient(app) as client:
            response = client.post("/query", json={"question": "Q?"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"answer", "sources"}
    for internal in ("generated_answer", "citation_errors", "retry_count",
                     "previous_queries"):
        assert internal not in body

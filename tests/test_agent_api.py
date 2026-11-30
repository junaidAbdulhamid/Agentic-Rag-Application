"""API tests for POST /query in agentic mode (the default).

hybrid_search, the evaluator chain, and generate_answer are faked: no
OpenAI calls, no model downloads. The ingestion test at the bottom uses
the real `ragdb_test` PostgreSQL database with mocked PDF parsing and
embeddings.
"""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.agents import nodes
from app.agents.nodes import ABSTENTION_MESSAGE, ContextEvaluation
from app.api.schemas.routes import query as query_route
from app.db.session import get_db
from app.main import app

DOCS = [
    {"chunk_id": 17, "document_id": 1, "filename": "deep_learning.pdf",
     "content": "Knowledge distillation ...", "page_number": 3,
     "similarity": 0.94, "keyword_score": 0.42,
     "rrf_score": 0.0325, "rerank_score": 8.76},
    {"chunk_id": 21, "document_id": 1, "filename": "deep_learning.pdf",
     "content": "Teacher-student ...", "page_number": 5,
     "similarity": None, "keyword_score": 0.2,
     "rrf_score": 0.0161, "rerank_score": 2.1},
]


class Fakes:
    def __init__(self):
        self.documents = DOCS
        self.sufficient = True
        self.evaluator_calls = 0
        self.generate_calls = 0
        self.chain_error = None
        self.chain_result = None


@pytest.fixture
def fakes(monkeypatch):
    f = Fakes()

    class FakeChain:
        def invoke(self, inputs):
            f.evaluator_calls += 1
            if f.chain_error:
                raise f.chain_error
            if f.chain_result is not None:
                return f.chain_result
            return {"raw": None, "parsing_error": None,
                    "parsed": ContextEvaluation(sufficient=f.sufficient,
                                                reason="internal reason")}

    def fake_generate_answer(question, context):
        f.generate_calls += 1
        return "Distillation transfers knowledge [Source 1]."

    monkeypatch.setattr(query_route, "get_settings",
                        lambda: SimpleNamespace(RAG_MODE="agentic"))
    monkeypatch.setattr(nodes, "hybrid_search",
                        lambda query, db: f.documents)
    monkeypatch.setattr(nodes, "get_evaluation_chain", lambda: FakeChain())
    monkeypatch.setattr(nodes, "generate_answer", fake_generate_answer)
    return f


@pytest.fixture
def client(fakes):
    app.dependency_overrides[get_db] = lambda: None
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_sufficient_context_generates_answer(client, fakes):
    response = client.post("/query",
                           json={"question": "What is knowledge distillation?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Distillation transfers knowledge [Source 1]."
    assert body["sources"][0] == {
        "source_id": 1, "chunk_id": 17, "filename": "deep_learning.pdf",
        "page_number": 3, "similarity": 0.94, "keyword_score": 0.42,
        "rrf_score": 0.0325, "rerank_score": 8.76,
    }
    assert body["sources"][1]["similarity"] is None
    assert set(body) == {"answer", "sources"}  # no internal state leaked
    assert fakes.evaluator_calls == 1 and fakes.generate_calls == 1


def test_insufficient_context_abstains(client, fakes):
    fakes.sufficient = False
    response = client.post("/query",
                           json={"question": "What were Apple's earnings?"})
    assert response.status_code == 200
    assert response.json() == {"answer": ABSTENTION_MESSAGE, "sources": []}
    assert "internal reason" not in response.text
    assert fakes.generate_calls == 0


def test_empty_database_abstains_without_evaluator(client, fakes):
    fakes.documents = []
    response = client.post("/query", json={"question": "anything"})
    assert response.status_code == 200
    assert response.json() == {"answer": ABSTENTION_MESSAGE, "sources": []}
    assert fakes.evaluator_calls == 0 and fakes.generate_calls == 0


@pytest.mark.parametrize("payload", [
    {"question": ""}, {"question": "   "}, {"question": "x" * 2001}, {},
])
def test_invalid_questions_rejected(client, payload):
    assert client.post("/query", json=payload).status_code == 422


def test_retrieval_failure_returns_500(client, monkeypatch, fakes):
    def broken(query, db):
        raise ConnectionError("db down")

    monkeypatch.setattr(nodes, "hybrid_search", broken)
    response = client.post("/query", json={"question": "q"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to process question."}
    assert fakes.generate_calls == 0


def test_evaluator_api_failure_returns_500_not_abstention(client, fakes):
    fakes.chain_error = TimeoutError("OpenAI timeout")
    response = client.post("/query", json={"question": "q"})
    assert response.status_code == 500
    assert ABSTENTION_MESSAGE not in response.text
    assert fakes.generate_calls == 0


def test_malformed_evaluator_output_returns_500(client, fakes):
    fakes.chain_result = {"raw": None, "parsed": None,
                          "parsing_error": ValueError("bad json")}
    response = client.post("/query", json={"question": "q"})
    assert response.status_code == 500
    assert fakes.generate_calls == 0


def test_generation_failure_returns_500(client, monkeypatch):
    def broken(question, context):
        raise RuntimeError("LLM down")

    monkeypatch.setattr(nodes, "generate_answer", broken)
    assert client.post("/query", json={"question": "q"}).status_code == 500


def test_baseline_mode_uses_deterministic_pipeline(client, monkeypatch):
    calls = []

    def fake_pipeline(question, db):
        calls.append(question)
        return {"answer": "baseline", "sources": []}

    def forbidden(question, db):
        raise AssertionError("agentic path must not run in baseline mode")

    monkeypatch.setattr(query_route, "get_settings",
                        lambda: SimpleNamespace(RAG_MODE="baseline"))
    monkeypatch.setattr(query_route, "run_rag_pipeline", fake_pipeline)
    monkeypatch.setattr(query_route, "run_agentic_rag", forbidden)

    response = client.post("/query", json={"question": "q"})
    assert response.json() == {"answer": "baseline", "sources": []}
    assert calls == ["q"]


def test_rag_mode_setting_validation():
    from pydantic import ValidationError

    from app.core.config import Settings

    base = {"DATABASE_URL": "postgresql+psycopg://u:p@h/d",
            "OPENAI_API_KEY": "sk-test"}
    assert Settings(**base).RAG_MODE == "agentic"
    assert Settings(**base, RAG_MODE="baseline").RAG_MODE == "baseline"
    with pytest.raises(ValidationError):
        Settings(**base, RAG_MODE="magic")


def test_existing_endpoints_still_registered(client):
    assert client.get("/").json() == {"message": "Agentic RAG API is running"}
    paths = {route.path for route in app.routes}
    assert {"/health", "/documents/upload", "/query"} <= paths


def test_document_upload_still_works(db, monkeypatch):
    """Real ingestion into ragdb_test; PDF parsing and embeddings mocked."""
    from app.core.config import get_settings
    from app.db.models import DocumentChunk
    from app.ingestion import pipeline as ingestion

    dim = get_settings().EMBEDDING_DIMENSIONS
    monkeypatch.setattr(ingestion, "load_pdf", lambda content: [
        {"page_number": 1, "content": "Knowledge distillation basics."},
    ])
    monkeypatch.setattr(ingestion, "generate_embeddings",
                        lambda chunks: [[0.01] * dim for _ in chunks])

    app.dependency_overrides[get_db] = lambda: db
    try:
        with TestClient(app) as test_client:
            response = test_client.post(
                "/documents/upload",
                files={"file": ("kd.pdf", b"%PDF-1.4 test", "application/pdf")}
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "kd.pdf"
    assert body["chunks_created"] == 1
    assert body["status"] == "completed"
    assert db.query(DocumentChunk).count() == 1

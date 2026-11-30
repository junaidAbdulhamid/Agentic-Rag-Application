"""API tests for POST /query. Retrieval and the LLM are mocked: no OpenAI
calls, no model downloads, no database access."""

import pytest
from fastapi.testclient import TestClient

from app.db.session import get_db
from app.generation import pipeline
from app.main import app

HYBRID_RESULTS = [
    {   # found by both retrievers
        "chunk_id": 17, "document_id": 1, "filename": "deep_learning.pdf",
        "content": "Knowledge distillation ...", "page_number": 3,
        "similarity": 0.94, "keyword_score": 0.42,
        "rrf_score": 0.0325, "rerank_score": 8.76,
    },
    {   # keyword-only
        "chunk_id": 21, "document_id": 1, "filename": "deep_learning.pdf",
        "content": "Teacher-student training ...", "page_number": 5,
        "similarity": None, "keyword_score": 0.2,
        "rrf_score": 0.0161, "rerank_score": 2.1,
    },
    {   # semantic-only
        "chunk_id": 30, "document_id": 2, "filename": "notes.pdf",
        "content": "Model compression ...", "page_number": 1,
        "similarity": 0.81, "keyword_score": None,
        "rrf_score": 0.0159, "rerank_score": -1.5,
    },
]


@pytest.fixture
def client(monkeypatch):
    # These tests cover the baseline (deterministic) pipeline.
    from types import SimpleNamespace
    from app.api.schemas.routes import query as query_route
    monkeypatch.setattr(query_route, "get_settings",
                        lambda: SimpleNamespace(RAG_MODE="baseline"))

    captured = {}

    def fake_hybrid_search(query, db):
        captured["query"] = query
        return captured.get("results", HYBRID_RESULTS)

    def fake_generate_answer(question, context):
        captured["context"] = context
        return "Distillation transfers knowledge [Source 1]."

    monkeypatch.setattr(pipeline, "hybrid_search", fake_hybrid_search)
    monkeypatch.setattr(pipeline, "generate_answer", fake_generate_answer)
    app.dependency_overrides[get_db] = lambda: None
    with TestClient(app) as test_client:
        test_client.captured = captured
        yield test_client
    app.dependency_overrides.clear()


def test_successful_query(client):
    response = client.post("/query", json={"question": "  What is KD?  "})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Distillation transfers knowledge [Source 1]."
    assert client.captured["query"] == "What is KD?"
    assert body["sources"][0] == {
        "source_id": 1, "chunk_id": 17, "filename": "deep_learning.pdf",
        "page_number": 3, "similarity": 0.94, "keyword_score": 0.42,
        "rrf_score": 0.0325, "rerank_score": 8.76,
    }


def test_nullable_scores(client):
    sources = client.post("/query", json={"question": "q"}).json()["sources"]
    assert sources[1]["similarity"] is None
    assert sources[1]["keyword_score"] == 0.2
    assert sources[2]["keyword_score"] is None
    assert sources[2]["similarity"] == 0.81


def test_source_ids_match_context(client):
    sources = client.post("/query", json={"question": "q"}).json()["sources"]
    context = client.captured["context"]
    for source, result in zip(sources, HYBRID_RESULTS):
        block = f"[Source {source['source_id']}]\n" \
                f"Document: {result['filename']}\n" \
                f"Page: {result['page_number']}\n" \
                f"Content: {result['content']}"
        assert block in context
    assert [s["source_id"] for s in sources] == [1, 2, 3]


def test_empty_retrieval(client):
    client.captured["results"] = []
    response = client.post("/query", json={"question": "anything"})
    assert response.status_code == 200
    assert response.json() == {
        "answer": "No relevant documents are available.",
        "sources": [],
    }
    assert "context" not in client.captured  # LLM not called


@pytest.mark.parametrize("payload", [
    {"question": ""},
    {"question": "   "},
    {"question": "x" * 2001},
    {},
    {"question": 123},
])
def test_invalid_questions(client, payload):
    assert client.post("/query", json=payload).status_code == 422


def test_pipeline_failure_returns_500(client, monkeypatch):
    def broken(query, db):
        raise RuntimeError("db down")
    monkeypatch.setattr(pipeline, "hybrid_search", broken)
    response = client.post("/query", json={"question": "q"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to process question."}


def test_existing_endpoints_still_registered(client):
    assert client.get("/").json() == {"message": "Agentic RAG API is running"}
    paths = {route.path for route in app.routes}
    assert {"/health", "/documents/upload", "/query"} <= paths

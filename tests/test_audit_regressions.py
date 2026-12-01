"""Regression tests for the pre-production audit findings #1–#8.

Each section reproduces the original failure and asserts the fixed
behaviour. No OpenAI calls are made. Database tests use the isolated
`ragdb_test` database (fixtures in conftest.py) or a scratch database that
is created and dropped by the test itself.
"""

import hashlib
import logging
import subprocess
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from sqlalchemy import create_engine, inspect, text

from app.api import security
from app.api.schemas.query import QueryRequest
from app.api.security import RateLimiter
from app.agents import nodes
from app.core.config import get_settings
from app.db.models import Document, DocumentChunk
from app.db.session import get_db
from app.ingestion import loader
from app.ingestion import pipeline as ingestion
from app.main import app

DIM = get_settings().EMBEDDING_DIMENSIONS
CORRUPT_PDF = b"%PDF-1.4\nthis is not really a pdf\n%%EOF"


def security_settings(api_key="", query_limit=0, upload_limit=0):
    return SimpleNamespace(
        API_KEY=SecretStr(api_key),
        RATE_LIMIT_QUERY_PER_MINUTE=query_limit,
        RATE_LIMIT_UPLOAD_PER_MINUTE=upload_limit,
    )


class FakePage:
    def __init__(self, text):
        self._text = text

    def extract_text(self):
        return self._text


def fake_reader(*page_texts):
    """Stand-in for pypdf.PdfReader returning pages with the given text."""
    return lambda stream: SimpleNamespace(
        pages=[FakePage(t) for t in page_texts]
    )


@pytest.fixture
def embed_calls(monkeypatch):
    calls = []

    def fake_embeddings(chunks):
        calls.append(len(chunks))
        return [[0.01] * DIM for _ in chunks]

    monkeypatch.setattr(ingestion, "generate_embeddings", fake_embeddings)
    return calls


@pytest.fixture
def api(monkeypatch):
    """TestClient with retrieval/LLM faked and no database."""
    calls = {"hybrid_search": 0}

    def fake_hybrid_search(query, db):
        calls["hybrid_search"] += 1
        return []

    monkeypatch.setattr(nodes, "hybrid_search", fake_hybrid_search)
    app.dependency_overrides[get_db] = lambda: None
    with TestClient(app) as client:
        client.calls = calls
        yield client
    app.dependency_overrides.clear()


@pytest.fixture
def db_api(db):
    """TestClient whose requests use the ragdb_test session."""
    app.dependency_overrides[get_db] = lambda: db
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def upload(client, content=b"%PDF-1.4 test", filename="doc.pdf", headers=None):
    return client.post(
        "/documents/upload",
        files={"file": (filename, content, "application/pdf")},
        headers=headers or {},
    )


# ===========================================================================
# #1  Authentication, rate limiting, and per-upload cost cap
# ===========================================================================

class TestApiKeyAuth:

    @pytest.fixture(autouse=True)
    def enable_auth(self, monkeypatch):
        monkeypatch.setattr(security, "get_settings",
                            lambda: security_settings(api_key="s3cret"))

    @pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"},
                                         {"X-API-Key": ""}])
    def test_query_rejects_missing_or_wrong_key(self, api, headers):
        response = api.post("/query", json={"question": "q"}, headers=headers)
        assert response.status_code == 401
        assert response.json() == {"detail": "Invalid or missing API key."}
        assert api.calls["hybrid_search"] == 0  # no paid work done

    def test_query_accepts_correct_key(self, api):
        response = api.post("/query", json={"question": "q"},
                            headers={"X-API-Key": "s3cret"})
        assert response.status_code == 200

    def test_upload_rejects_missing_key(self, api, embed_calls):
        assert upload(api).status_code == 401
        assert embed_calls == []

    def test_health_and_root_stay_public(self, api):
        assert api.get("/").status_code == 200
        assert "/health" in {r.path for r in app.routes}


def test_auth_disabled_when_api_key_unset_or_empty(monkeypatch):
    for value in (None, SecretStr("")):
        monkeypatch.setattr(security, "get_settings",
                            lambda v=value: SimpleNamespace(API_KEY=v))
        assert security.auth_enabled() is False
        security.require_api_key(x_api_key=None)  # does not raise


class TestRateLimiting:

    def test_query_returns_429_after_limit(self, api, monkeypatch):
        monkeypatch.setattr(security, "get_settings",
                            lambda: security_settings(query_limit=2))
        codes = [api.post("/query", json={"question": "q"}).status_code
                 for _ in range(3)]
        assert codes == [200, 200, 429]
        assert api.calls["hybrid_search"] == 2

    def test_429_includes_retry_after(self, api, monkeypatch):
        monkeypatch.setattr(security, "get_settings",
                            lambda: security_settings(query_limit=1))
        api.post("/query", json={"question": "q"})
        response = api.post("/query", json={"question": "q"})
        assert response.status_code == 429
        assert 1 <= int(response.headers["Retry-After"]) <= 61

    def test_upload_limited_independently(self, api, monkeypatch, embed_calls):
        monkeypatch.setattr(security, "get_settings",
                            lambda: security_settings(upload_limit=1,
                                                      query_limit=0))
        monkeypatch.setattr(ingestion, "_find_by_hash", lambda db, h: None)
        monkeypatch.setattr(ingestion, "load_pdf", lambda c: [])
        assert upload(api).status_code == 422          # counted (no text)
        assert upload(api).status_code == 429          # over upload limit
        assert api.post("/query", json={"question": "q"}).status_code == 200

    def test_zero_disables_limit(self, api, monkeypatch):
        monkeypatch.setattr(security, "get_settings",
                            lambda: security_settings(query_limit=0))
        codes = {api.post("/query", json={"question": "q"}).status_code
                 for _ in range(5)}
        assert codes == {200}

    def test_window_slides_and_clients_are_separate(self, monkeypatch):
        clock = [1000.0]
        monkeypatch.setattr(security.time, "monotonic", lambda: clock[0])
        limiter = RateLimiter("t", lambda: 2)

        def req(host):
            return SimpleNamespace(client=SimpleNamespace(host=host))

        limiter(req("a")); limiter(req("a"))
        with pytest.raises(Exception) as info:
            limiter(req("a"))
        assert info.value.status_code == 429
        limiter(req("b"))  # different client, own budget

        clock[0] += 60.0   # window expires
        limiter(req("a"))


def test_chunk_cap_rejects_before_embedding(api, monkeypatch, embed_calls):
    monkeypatch.setattr(ingestion, "get_settings",
                        lambda: SimpleNamespace(MAX_CHUNKS_PER_DOCUMENT=2))
    monkeypatch.setattr(ingestion, "_find_by_hash", lambda db, h: None)
    monkeypatch.setattr(ingestion, "load_pdf",
                        lambda c: [{"page_number": 1, "content": "x"}])
    monkeypatch.setattr(ingestion, "chunk_documents", lambda pages: [
        {"content": "c", "page_number": 1, "chunk_index": i} for i in range(3)
    ])
    response = upload(api)
    assert response.status_code == 422
    assert "too large" in response.json()["detail"]
    assert embed_calls == []  # no paid embedding call


# ===========================================================================
# #2  OpenAI clients have bounded timeouts and retries
# ===========================================================================

def test_generation_and_embedding_clients_have_timeouts():
    from app.generation.llm import llm
    from app.ingestion.embeddings import embedding_model

    settings = get_settings()
    assert llm.root_client.timeout == settings.OPENAI_TIMEOUT_SECONDS
    assert llm.root_client.max_retries == settings.OPENAI_MAX_RETRIES
    assert embedding_model.client._client.timeout == \
        settings.OPENAI_TIMEOUT_SECONDS
    assert embedding_model.client._client.max_retries == \
        settings.OPENAI_MAX_RETRIES


def test_separate_evaluator_model_gets_timeouts(monkeypatch):
    import langchain_openai
    from langchain_core.runnables import RunnableLambda

    import app.core.config as config

    created = {}

    class RecordingChatOpenAI:
        def __init__(self, **kwargs):
            created.update(kwargs)

        def with_structured_output(self, schema, include_raw=False):
            return RunnableLambda(lambda x: x)

    base = get_settings()
    monkeypatch.setattr(config, "get_settings", lambda: base.model_copy(
        update={"EVALUATOR_MODEL": "some-other-model",
                "OPENAI_TIMEOUT_SECONDS": 12.0, "OPENAI_MAX_RETRIES": 1}))
    monkeypatch.setattr(langchain_openai, "ChatOpenAI", RecordingChatOpenAI)

    nodes.get_evaluation_chain.cache_clear()
    try:
        nodes.get_evaluation_chain()
    finally:
        nodes.get_evaluation_chain.cache_clear()

    assert created["model"] == "some-other-model"
    assert created["timeout"] == 12.0 and created["max_retries"] == 1


# ===========================================================================
# #3  NUL bytes in extracted PDF text / filenames no longer break ingestion
# ===========================================================================

def test_loader_strips_nul_bytes(monkeypatch):
    monkeypatch.setattr(loader, "PdfReader",
                        fake_reader("Teacher\x00student", "\x00\x00"))
    assert loader.load_pdf(b"%PDF") == [
        {"page_number": 1, "content": "Teacherstudent"}
    ]  # NUL-only page is dropped as empty


def test_ingest_document_with_nul_text_succeeds(db, monkeypatch, embed_calls):
    monkeypatch.setattr(loader, "PdfReader",
                        fake_reader("Knowledge\x00 distillation"))
    result = ingestion.ingest_document("nul.pdf", b"%PDF nul", db)
    assert result["status"] == "completed"
    stored = db.query(DocumentChunk).one().content
    assert "\x00" not in stored and "Knowledge distillation" in stored


def test_upload_filename_with_nul_is_sanitized(db_api, db, monkeypatch,
                                                embed_calls):
    monkeypatch.setattr(ingestion, "load_pdf",
                        lambda c: [{"page_number": 1, "content": "text"}])
    # httpx percent-encodes NUL in filenames, so send a raw multipart body
    # exactly as a hostile client could.
    boundary = "regressionboundary"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="re\x00port.pdf"\r\n'
        "Content-Type: application/pdf\r\n\r\n"
        "%PDF-1.4 nul filename\r\n"
        f"--{boundary}--\r\n"
    ).encode()
    response = db_api.post(
        "/documents/upload", content=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    assert response.status_code == 200, response.text
    assert db.query(Document).one().filename == "report.pdf"


# ===========================================================================
# #4  NUL byte in the question is a validation error, not a 500
# ===========================================================================

def test_query_with_nul_returns_422_without_retrieval(api):
    response = api.post("/query", json={"question": "abc\u0000def"})
    assert response.status_code == 422
    assert "NUL" in response.text
    assert api.calls["hybrid_search"] == 0  # no paid embedding call


def test_query_request_schema_rejects_nul():
    with pytest.raises(ValidationError):
        QueryRequest(question="a\x00b")
    assert QueryRequest(question="ok ✓ émoji 🤖").question == "ok ✓ émoji 🤖"


# ===========================================================================
# #5  Corrupt PDFs are client errors (422), not 500s
# ===========================================================================

def test_load_pdf_corrupt_raises_value_error():
    with pytest.raises(ValueError, match="Unreadable PDF file."):
        loader.load_pdf(CORRUPT_PDF)  # real pypdf, real corrupt bytes


def test_upload_corrupt_pdf_returns_422(api, monkeypatch, embed_calls):
    monkeypatch.setattr(ingestion, "_find_by_hash", lambda db, h: None)
    response = upload(api, content=CORRUPT_PDF)
    assert response.status_code == 422
    assert response.json() == {"detail": "Unreadable PDF file."}
    assert embed_calls == []


# ===========================================================================
# #6  Schema setup works on a fresh database and upgrades old tables
# ===========================================================================

def test_ensure_schema_on_fresh_and_legacy_databases(engine):
    from app.db.schema import ensure_schema

    name = "ragdb_regression_scratch"
    admin = create_engine(engine.url.set(database="postgres"),
                          isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{name}"'))
        conn.execute(text(f'CREATE DATABASE "{name}"'))

    scratch = create_engine(engine.url.set(database=name))
    try:
        # Legacy schema: documents table without content_hash, no pgvector.
        with scratch.begin() as conn:
            conn.execute(text(
                "CREATE TABLE documents (id SERIAL PRIMARY KEY, "
                "filename VARCHAR NOT NULL, created_at TIMESTAMPTZ)"
            ))

        ensure_schema(scratch)
        ensure_schema(scratch)  # idempotent

        inspector = inspect(scratch)
        assert {"documents", "document_chunks"} <= set(inspector.get_table_names())
        columns = {c["name"] for c in inspector.get_columns("documents")}
        assert "content_hash" in columns
        with scratch.connect() as conn:
            assert conn.execute(text(
                "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
            )).scalar() == 1
            assert conn.execute(text(
                "SELECT 1 FROM pg_indexes WHERE indexname = "
                "'uq_documents_content_hash'"
            )).scalar() == 1
    finally:
        scratch.dispose()
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}"'))
        admin.dispose()


# ===========================================================================
# #7  Application INFO logs are emitted under a real process
# ===========================================================================

def test_app_info_logs_are_emitted():
    code = (
        "import app.main, logging; "
        "logging.getLogger('app.agents.graph').info('probe-info-line'); "
        "logging.getLogger('httpx').info('third-party-noise')"
    )
    result = subprocess.run([sys.executable, "-W", "ignore", "-c", code],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "INFO app.agents.graph: probe-info-line" in result.stderr
    assert "third-party-noise" not in result.stderr


def test_configure_logging_respects_level():
    from app.core.main import configure_logging

    configure_logging("WARNING")
    try:
        assert not logging.getLogger("app.x").isEnabledFor(logging.INFO)
    finally:
        configure_logging(get_settings().LOG_LEVEL)
    assert logging.getLogger("app.x").isEnabledFor(logging.INFO)


# ===========================================================================
# #8  Re-uploading identical bytes does not duplicate chunks
# ===========================================================================

def test_duplicate_upload_returns_existing_document(db, monkeypatch,
                                                    embed_calls):
    monkeypatch.setattr(ingestion, "load_pdf", lambda c: [
        {"page_number": 1, "content": "Knowledge distillation."}])

    first = ingestion.ingest_document("kd.pdf", b"%PDF same bytes", db)
    second = ingestion.ingest_document("kd-copy.pdf", b"%PDF same bytes", db)

    assert first["status"] == "completed"
    assert second == {"document_id": first["document_id"],
                      "filename": "kd.pdf", "chunks_created": 0,
                      "status": "duplicate"}
    assert embed_calls == [1]  # second upload made no embedding call
    assert db.query(Document).count() == 1
    assert db.query(DocumentChunk).count() == 1
    assert db.query(Document).one().content_hash == \
        hashlib.sha256(b"%PDF same bytes").hexdigest()


def test_different_bytes_are_not_duplicates(db, monkeypatch, embed_calls):
    monkeypatch.setattr(ingestion, "load_pdf", lambda c: [
        {"page_number": 1, "content": "text"}])
    ingestion.ingest_document("a.pdf", b"%PDF one", db)
    result = ingestion.ingest_document("a.pdf", b"%PDF two", db)
    assert result["status"] == "completed"
    assert db.query(Document).count() == 2


def test_concurrent_duplicate_race_returns_existing(db, engine, monkeypatch,
                                                    embed_calls):
    """Another request commits the same bytes between our check and insert."""
    content = b"%PDF raced"
    content_hash = hashlib.sha256(content).hexdigest()
    with engine.begin() as conn:
        winner_id = conn.execute(text(
            "INSERT INTO documents (filename, content_hash) "
            "VALUES ('winner.pdf', :h) RETURNING id"), {"h": content_hash}
        ).scalar()

    real_find = ingestion._find_by_hash
    lookups = []

    def stale_first_lookup(session, h):
        lookups.append(h)
        return None if len(lookups) == 1 else real_find(session, h)

    monkeypatch.setattr(ingestion, "_find_by_hash", stale_first_lookup)
    monkeypatch.setattr(ingestion, "load_pdf", lambda c: [
        {"page_number": 1, "content": "text"}])

    result = ingestion.ingest_document("loser.pdf", content, db)

    assert result == {"document_id": winner_id, "filename": "winner.pdf",
                      "chunks_created": 0, "status": "duplicate"}
    assert db.query(DocumentChunk).count() == 0  # loser's chunks rolled back


def test_duplicate_upload_via_api(db_api, monkeypatch, embed_calls):
    monkeypatch.setattr(ingestion, "load_pdf", lambda c: [
        {"page_number": 1, "content": "text"}])
    first = upload(db_api, content=b"%PDF-1.4 api dup").json()
    second = upload(db_api, content=b"%PDF-1.4 api dup")
    assert second.status_code == 200
    assert second.json()["status"] == "duplicate"
    assert second.json()["document_id"] == first["document_id"]

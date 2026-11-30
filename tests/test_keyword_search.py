"""Integration tests for PostgreSQL full-text keyword search.

Run against a real PostgreSQL + pgvector database (SQLite has no FTS
equivalent). Uses a dedicated database, `ragdb_test` by default, which is
created automatically if missing. The application database is never
touched. Override with TEST_DATABASE_URL.

The whole module is skipped, with the reason shown, if PostgreSQL is
unreachable.
"""

import os

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.db.models import Base, Document, DocumentChunk
from app.retrieval.keyword_search import keyword_search


def _test_url():
    if os.environ.get("TEST_DATABASE_URL"):
        return make_url(os.environ["TEST_DATABASE_URL"])
    return make_url(get_settings().DATABASE_URL).set(database="ragdb_test")


@pytest.fixture(scope="module")
def engine():
    url = _test_url()
    if url.database == make_url(get_settings().DATABASE_URL).database:
        pytest.fail("Test database must differ from the application database.")

    admin_url = url.set(database="postgres")
    try:
        admin = create_engine(admin_url, isolation_level="AUTOCOMMIT")
        with admin.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :n"),
                {"n": url.database}
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{url.database}"'))
        admin.dispose()
    except Exception as error:  # pragma: no cover - environment dependent
        pytest.skip(f"PostgreSQL unavailable for integration tests: {error}")

    test_engine = create_engine(url)
    with test_engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(test_engine)
    yield test_engine
    test_engine.dispose()


@pytest.fixture
def db(engine):
    with engine.begin() as conn:
        conn.execute(text(
            "TRUNCATE document_chunks, documents RESTART IDENTITY CASCADE"
        ))
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


DIM = get_settings().EMBEDDING_DIMENSIONS


def seed(db, rows):
    """rows: list of (filename, page_number, content). Returns chunk ids."""
    documents = {}
    ids = []
    for index, (filename, page, content) in enumerate(rows):
        if filename not in documents:
            documents[filename] = Document(filename=filename)
            db.add(documents[filename])
            db.flush()
        chunk = DocumentChunk(
            document_id=documents[filename].id,
            content=content,
            page_number=page,
            chunk_index=index,
            embedding=[0.001] * DIM,
        )
        db.add(chunk)
        db.flush()
        ids.append(chunk.id)
    db.commit()
    return ids


CORPUS = [
    ("dl.pdf", 3, "Knowledge distillation transfers knowledge from a large "
                  "teacher model to a small student model."),
    ("dl.pdf", 4, "The student model is trained on soft targets."),
    ("cooking.pdf", 1, "Bake the bread at high temperature."),
    ("dl.pdf", 9, "Distillation of knowledge: knowledge distillation helps "
                  "compress a teacher into a student. Distillation works."),
]


def test_lexical_matching_with_stemming(db):
    ids = seed(db, CORPUS)
    results = keyword_search("distilling", db)  # stems to 'distil'
    assert {r["chunk_id"] for r in results} == {ids[0], ids[3]}


def test_result_structure(db):
    ids = seed(db, CORPUS)
    result = keyword_search("bread", db)[0]
    assert result == {
        "chunk_id": ids[2],
        "document_id": result["document_id"],
        "filename": "cooking.pdf",
        "content": CORPUS[2][2],
        "page_number": 1,
        "keyword_score": result["keyword_score"],
    }
    assert isinstance(result["document_id"], int)
    assert isinstance(result["keyword_score"], float)
    assert result["keyword_score"] > 0


def test_ranking_order(db):
    # Cover density rewards query terms that appear close together.
    ids = seed(db, [
        ("a.pdf", 1, "Knowledge is useful. Many unrelated words appear "
                     "here before we finally mention distillation."),
        ("a.pdf", 2, "Knowledge distillation compresses models."),
        ("a.pdf", 3, "Knowledge distillation, i.e. knowledge distillation, "
                     "is distillation of knowledge."),
    ])
    results = keyword_search("knowledge distillation", db)
    scores = [r["keyword_score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert len(set(scores)) == 3
    # Most adjacent occurrences > one adjacent occurrence > far apart.
    assert [r["chunk_id"] for r in results] == [ids[2], ids[1], ids[0]]


def test_tie_break_by_chunk_id(db):
    ids = seed(db, [("a.pdf", 1, "gradient descent"),
                    ("a.pdf", 2, "gradient descent")])
    results = keyword_search("gradient descent", db)
    assert [r["chunk_id"] for r in results] == ids


def test_top_k(db):
    seed(db, CORPUS)
    assert len(keyword_search("student", db, top_k=1)) == 1
    assert len(keyword_search("student", db, top_k=10)) == 3


def test_no_matches_returns_empty_list(db):
    seed(db, CORPUS)
    assert keyword_search("quantum chromodynamics", db) == []


def test_stopword_only_query_returns_empty_list(db):
    seed(db, CORPUS)
    assert keyword_search("the and of", db) == []


def test_empty_corpus(db):
    assert keyword_search("anything", db) == []


@pytest.mark.parametrize("hostile", [
    "'; DROP TABLE documents; --",
    '"teacher model" -bread or ((( & | !',
    "student:* <-> teacher",
])
def test_user_input_is_parameterized(db, hostile):
    seed(db, CORPUS)
    keyword_search(hostile, db)  # must not raise or execute SQL
    assert db.execute(text("SELECT count(*) FROM documents")).scalar() == 2


def test_websearch_syntax_exclusion(db):
    ids = seed(db, CORPUS)
    results = keyword_search("student -soft", db)
    assert ids[1] not in {r["chunk_id"] for r in results}


def test_create_indexes_is_idempotent_and_index_is_usable(engine, db):
    from scripts.create_indexes import create_indexes

    create_indexes(bind=engine)
    create_indexes(bind=engine)  # second run must be a no-op

    with engine.connect() as conn:
        names = {row[0] for row in conn.execute(text(
            "SELECT indexname FROM pg_indexes "
            "WHERE tablename = 'document_chunks'"
        ))}
    assert {"idx_chunks_embedding_hnsw", "idx_chunks_content_fts"} <= names

    seed(db, CORPUS)
    # Compile the real keyword query and confirm the planner can use the
    # GIN expression index (seq scans disabled: tables are tiny).
    from sqlalchemy.dialects import postgresql
    captured = {}

    class Capture:
        def execute(self, statement):
            captured["sql"] = statement
            return self

        def all(self):
            return []

    keyword_search("teacher", Capture())
    compiled = captured["sql"].compile(
        dialect=postgresql.dialect(),
        compile_kwargs={"literal_binds": True}
    )
    with engine.connect() as conn:
        conn.execute(text("SET enable_seqscan = off"))
        plan = "\n".join(row[0] for row in conn.execute(
            text(f"EXPLAIN {compiled}")
        ))
    assert "idx_chunks_content_fts" in plan

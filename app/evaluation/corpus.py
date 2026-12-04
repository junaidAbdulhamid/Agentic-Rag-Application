"""Isolated evaluation database and corpus indexing.

Evaluation never touches the application database:

- The URL comes from EVAL_DATABASE_URL, or DATABASE_URL with the database
  name replaced by "ragdb_eval". It is refused if it names the same
  database as DATABASE_URL.
- The database is created if missing and given the normal schema
  (ensure_schema: additive and idempotent).
- Corpus documents are added through the production chunk -> embed ->
  store path (store_pages). Documents already present (same SHA-256) are
  skipped. Nothing is ever deleted; if the evaluation database contains
  documents that are not in the corpus manifest, evaluation refuses to
  run instead of cleaning up.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List

from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import Engine, URL, make_url
from sqlalchemy.orm import Session, sessionmaker

from app.evaluation.datasets import LoadedDataset, load_document_pages

logger = logging.getLogger(__name__)

DEFAULT_EVAL_DATABASE = "ragdb_eval"


class EvalDatabaseError(RuntimeError):
    """The evaluation database is unsafe or not ready."""


def eval_database_url(settings) -> URL:
    app_url = make_url(settings.DATABASE_URL)
    if settings.EVAL_DATABASE_URL:
        url = make_url(settings.EVAL_DATABASE_URL)
    else:
        url = app_url.set(database=DEFAULT_EVAL_DATABASE)
    same_server = (url.host, url.port) == (app_url.host, app_url.port)
    if same_server and url.database == app_url.database:
        raise EvalDatabaseError(
            "The evaluation database must differ from the application "
            "database (set EVAL_DATABASE_URL to a separate database)."
        )
    return url


def create_eval_engine(settings, create_if_missing: bool = True) -> Engine:
    from app.db.schema import ensure_schema

    url = eval_database_url(settings)
    if create_if_missing:
        admin = create_engine(
            url.set(database="postgres"), isolation_level="AUTOCOMMIT"
        )
        try:
            with admin.connect() as conn:
                exists = conn.execute(
                    text("SELECT 1 FROM pg_database WHERE datname = :n"),
                    {"n": url.database},
                ).scalar()
                if not exists:
                    # Name comes from configuration, not user input; quoted.
                    conn.execute(text(f'CREATE DATABASE "{url.database}"'))
                    logger.info("Created evaluation database %s", url.database)
        finally:
            admin.dispose()
    engine = create_engine(url, pool_pre_ping=True)
    ensure_schema(engine)
    return engine


def session_factory(engine: Engine):
    """New Session per call; callers use `with factory() as db:`."""
    return sessionmaker(bind=engine, autoflush=False)


@dataclass
class CorpusStatus:
    # content_hash -> documents.id for corpus documents present in the DB
    present: Dict[str, int] = field(default_factory=dict)
    missing: List[str] = field(default_factory=list)      # doc_ids
    foreign_documents: int = 0   # DB documents not in the manifest

    @property
    def ready(self) -> bool:
        return not self.missing and self.foreign_documents == 0


def corpus_status(db: Session, loaded: LoadedDataset) -> CorpusStatus:
    from app.db.models import Document

    expected = {doc.sha256: doc.doc_id for doc in loaded.dataset.corpus.documents}
    rows = db.execute(select(Document.id, Document.content_hash)).all()
    status = CorpusStatus()
    for document_id, content_hash in rows:
        if content_hash in expected:
            status.present[content_hash] = document_id
        else:
            status.foreign_documents += 1
    status.missing = [
        doc_id for sha, doc_id in expected.items() if sha not in status.present
    ]
    return status


def document_id_map(db: Session, loaded: LoadedDataset) -> Dict[int, str]:
    """documents.id -> dataset doc_id (for evidence matching)."""
    status = corpus_status(db, loaded)
    if not status.ready:
        raise EvalDatabaseError(
            f"Evaluation corpus not ready: missing={status.missing} "
            f"foreign_documents={status.foreign_documents}. Run "
            "`python scripts/run_evaluation.py prepare-corpus --live` on a "
            "fresh evaluation database."
        )
    by_hash = {doc.sha256: doc.doc_id for doc in loaded.dataset.corpus.documents}
    return {
        document_id: by_hash[content_hash]
        for content_hash, document_id in status.present.items()
    }


def prepare_corpus(db: Session, loaded: LoadedDataset) -> List[Dict[str, object]]:
    """Index missing corpus documents (embeddings: paid, small)."""
    from app.ingestion.pipeline import _find_by_hash, store_pages

    status = corpus_status(db, loaded)
    if status.foreign_documents:
        raise EvalDatabaseError(
            f"The evaluation database contains {status.foreign_documents} "
            "document(s) that are not part of this corpus. Point "
            "EVAL_DATABASE_URL at an empty database; nothing is deleted "
            "automatically."
        )
    results = []
    for doc in loaded.dataset.corpus.documents:
        if _find_by_hash(db, doc.sha256) is not None:
            results.append({"doc_id": doc.doc_id, "status": "present"})
            continue
        pages = load_document_pages(loaded.document_path(doc))
        stored = store_pages(
            filename=f"{doc.doc_id}.txt", content_hash=doc.sha256,
            pages=pages, db=db,
        )
        results.append({
            "doc_id": doc.doc_id, "status": stored["status"],
            "chunks": stored["chunks_created"],
        })
    return results

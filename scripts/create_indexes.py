"""Create search indexes for hybrid retrieval (idempotent, non-destructive).

    python -m scripts.create_indexes

Creates, if missing:
  - idx_chunks_embedding_hnsw : HNSW index for pgvector cosine search
  - idx_chunks_content_fts    : GIN expression index for full-text search

Safe to run repeatedly. Never drops or rewrites tables or data.
Run `python scripts/init_db.py` first if the tables do not exist yet.
"""

import logging
import sys

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from app.db.session import engine
from app.retrieval.keyword_search import TS_CONFIG

logger = logging.getLogger("scripts.create_indexes")

TABLE_NAME = "document_chunks"
REQUIRED_COLUMNS = {"embedding", "content"}
MIN_PGVECTOR_HNSW = (0, 5, 0)  # HNSW was added in pgvector 0.5.0

INDEX_STATEMENTS = {
    "idx_chunks_embedding_hnsw": (
        f"CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw "
        f"ON {TABLE_NAME} USING hnsw (embedding vector_cosine_ops)"
    ),
    # Must match app/retrieval/keyword_search.py::content_tsvector().
    "idx_chunks_content_fts": (
        f"CREATE INDEX IF NOT EXISTS idx_chunks_content_fts "
        f"ON {TABLE_NAME} USING gin (to_tsvector('{TS_CONFIG}', content))"
    ),
}


class IndexSetupError(RuntimeError):
    pass


def _parse_version(version: str) -> tuple:
    parts = []
    for piece in version.split(".")[:3]:
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits or 0))
    return tuple(parts + [0] * (3 - len(parts)))


def check_pgvector(connection) -> str:
    version = connection.execute(
        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    ).scalar()

    if version is None:
        raise IndexSetupError(
            "pgvector extension is not installed in this database. "
            "Run: CREATE EXTENSION IF NOT EXISTS vector;"
        )

    if _parse_version(version) < MIN_PGVECTOR_HNSW:
        raise IndexSetupError(
            f"pgvector {version} does not support HNSW (requires >= 0.5.0)."
        )

    return version


def check_table(bind: Engine) -> None:
    inspector = inspect(bind)

    if not inspector.has_table(TABLE_NAME):
        raise IndexSetupError(
            f"Table '{TABLE_NAME}' does not exist. "
            "Run `python scripts/init_db.py` first."
        )

    columns = {column["name"] for column in inspector.get_columns(TABLE_NAME)}
    missing = REQUIRED_COLUMNS - columns
    if missing:
        raise IndexSetupError(
            f"Table '{TABLE_NAME}' is missing columns: {sorted(missing)}"
        )


def create_indexes(bind: Engine = engine) -> None:
    check_table(bind)

    # One transaction: either both indexes are created or neither is.
    with bind.begin() as connection:
        version = check_pgvector(connection)
        logger.info("pgvector version %s detected", version)

        existing = {
            row[0]
            for row in connection.execute(
                text("SELECT indexname FROM pg_indexes WHERE tablename = :t"),
                {"t": TABLE_NAME}
            )
        }

        for name, statement in INDEX_STATEMENTS.items():
            if name in existing:
                logger.info("Index %s already exists, skipping", name)
                continue
            logger.info("Creating index %s ...", name)
            connection.execute(text(statement))
            logger.info("Created index %s", name)

    logger.info("Search indexes are ready.")


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    try:
        create_indexes()
    except IndexSetupError as error:
        logger.error("%s", error)
        return 1
    except Exception:
        logger.exception("Index creation failed; transaction rolled back.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

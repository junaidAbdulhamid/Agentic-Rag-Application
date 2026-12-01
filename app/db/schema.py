"""Idempotent, non-destructive schema setup.

Safe to run on an empty database and on an existing one:
1. enable pgvector (required before any Vector column can be created),
2. create missing tables,
3. apply additive column/index changes that create_all cannot make on
   tables that already exist.

Nothing is dropped or rewritten.
"""

import logging

from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.db.models import Base

logger = logging.getLogger(__name__)

# Additive changes for tables created before the column existed.
ADDITIVE_MIGRATIONS = (
    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash VARCHAR(64)",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_content_hash "
    "ON documents (content_hash)",
)


def ensure_schema(engine: Engine) -> None:
    with engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

    Base.metadata.create_all(bind=engine)

    with engine.begin() as connection:
        for statement in ADDITIVE_MIGRATIONS:
            connection.execute(text(statement))

    logger.info("Database schema is up to date.")

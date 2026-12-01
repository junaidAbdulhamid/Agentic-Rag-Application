"""Create or update the database schema (idempotent, non-destructive).

    python scripts/init_db.py

Enables pgvector, creates missing tables, and applies additive changes.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db.session import engine  # pyright: ignore[reportMissingImports]

from app.db.schema import ensure_schema  # pyright: ignore[reportMissingImports]

def init_db():

    ensure_schema(engine)

    print("Database schema is ready.")

if __name__ == "__main__":

    init_db()

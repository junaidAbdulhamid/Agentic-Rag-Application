import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Force a dummy OpenAI key for the test process. Environment variables take
# precedence over .env, so no test can accidentally make a paid API call
# with the real key. (Tests mock every OpenAI-backed function anyway.)
os.environ["OPENAI_API_KEY"] = "sk-test-dummy-key"

# Auth is off by default in tests (enabled explicitly where tested), even
# if the developer's .env sets API_KEY.
os.environ["API_KEY"] = ""

# Settings also require DATABASE_URL; fall back to the docker-compose
# defaults if neither the environment nor .env provides one.
if "DATABASE_URL" not in os.environ and not (ROOT / ".env").exists():
    os.environ["DATABASE_URL"] = (
        "postgresql+psycopg://raguser:ragpassword@localhost:5432/ragdb"
    )

# Settings resolve paths relative to the working directory.
os.chdir(ROOT)


# ---------------------------------------------------------------------------
# PostgreSQL integration fixtures (shared by keyword-search and ingestion
# tests). They use a dedicated test database, never the application DB.
# ---------------------------------------------------------------------------

import pytest  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402
from sqlalchemy.engine import make_url  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402


def _test_url():
    from app.core.config import get_settings

    if os.environ.get("TEST_DATABASE_URL"):
        return make_url(os.environ["TEST_DATABASE_URL"])
    return make_url(get_settings().DATABASE_URL).set(database="ragdb_test")


@pytest.fixture(scope="session")
def engine():
    from app.core.config import get_settings
    from app.db.schema import ensure_schema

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
    ensure_schema(test_engine)  # same path as scripts/init_db.py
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


@pytest.fixture(autouse=True)
def _reset_rate_limits():
    """Each test starts with empty rate-limit windows."""
    from app.api.security import query_rate_limit, upload_rate_limit

    query_rate_limit.reset()
    upload_rate_limit.reset()
    yield
    query_rate_limit.reset()
    upload_rate_limit.reset()

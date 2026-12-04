from functools import lru_cache
from typing import Literal, Optional

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):

    APP_NAME: str = "Agentic RAG API"

    DATABASE_URL: str

    OPENAI_API_KEY: str

    EMBEDDING_MODEL: str = "text-embedding-3-small"

    EMBEDDING_DIMENSIONS: int = 1536

    CHUNK_SIZE: int = 1000

    CHUNK_OVERLAP: int = 200

    LLM_MODEL: str = "gpt-4.1-mini"

    # Baseline semantic-only retrieval limit (kept for evaluations).
    TOP_K: int = 5

    # ---- Module 2.1: hybrid retrieval ----

    # Stage 1: candidates from pgvector cosine search.
    SEMANTIC_TOP_K: int = Field(default=20, gt=0)

    # Stage 2: candidates from PostgreSQL full-text search.
    KEYWORD_TOP_K: int = Field(default=20, gt=0)

    # Stage 3: candidates kept after Reciprocal Rank Fusion.
    FUSION_TOP_K: int = Field(default=15, gt=0)

    # Stage 4: final chunks kept after cross-encoder reranking.
    RERANK_TOP_K: int = Field(default=5, gt=0)

    # RRF smoothing constant: score = sum(1 / (RRF_K + rank)).
    RRF_K: int = Field(default=60, gt=0)

    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    RERANKER_BATCH_SIZE: int = Field(default=16, gt=0)

    # Max tokens per (question, chunk) pair; longer pairs are truncated.
    RERANKER_MAX_LENGTH: int = Field(default=512, gt=0)

    # ---- Module 2.2: agentic orchestration ----

    # "agentic": LangGraph retrieve -> evaluate -> generate | abstain
    # "baseline": deterministic hybrid RAG (run_rag_pipeline), kept for
    #             evaluation comparisons.
    RAG_MODE: Literal["agentic", "baseline"] = "agentic"

    # Model for agent judgments (context evaluation, query rewriting,
    # citation grounding). None -> LLM_MODEL.
    EVALUATOR_MODEL: Optional[str] = None

    # ---- Module 2.3: bounded retrieval recovery ----

    # Additional retrieval attempts after the first one (0 disables query
    # rewriting). Max total retrievals = MAX_RETRIEVAL_RETRIES + 1.
    MAX_RETRIEVAL_RETRIES: int = Field(default=2, ge=0, le=5)

    # Wall-clock budget for one agentic request. Checked before every graph
    # step; when exceeded the request fails with HTTP 503. A step already
    # in flight can overrun by at most one OpenAI call's own limit
    # (OPENAI_TIMEOUT_SECONDS x (1 + OPENAI_MAX_RETRIES)).
    REQUEST_DEADLINE_SECONDS: float = Field(default=120.0, gt=0)

    # ---- Production hardening ----

    # Shared secret for X-API-Key. Unset/empty disables auth (local dev
    # only); the app logs a warning at startup when auth is disabled.
    API_KEY: Optional[SecretStr] = None

    # Per-client requests per minute (0 disables the limit). In-memory,
    # per process: use a shared store (e.g. Redis) when running replicas.
    RATE_LIMIT_QUERY_PER_MINUTE: int = Field(default=30, ge=0)
    RATE_LIMIT_UPLOAD_PER_MINUTE: int = Field(default=5, ge=0)

    # Upper bound on chunks (and therefore embedding cost) per upload.
    MAX_CHUNKS_PER_DOCUMENT: int = Field(default=2000, gt=0)

    # OpenAI client limits (chat + embeddings).
    OPENAI_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0)
    OPENAI_MAX_RETRIES: int = Field(default=2, ge=0)

    # ---- Module 3.1: offline evaluation (never used by request handling) ----

    # Isolated evaluation database. None -> DATABASE_URL with the database
    # name replaced by "ragdb_eval". Must differ from the application DB.
    EVAL_DATABASE_URL: Optional[str] = None

    # Model for offline LLM judges. None -> LLM_MODEL (note: a judge from the
    # same model family as the generator may favour its own answers).
    EVAL_JUDGE_MODEL: Optional[str] = None

    # Level for this application's loggers ("app.*", "scripts.*").
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    model_config = SettingsConfigDict(

        env_file=".env",

        extra="ignore"

    )

@lru_cache

def get_settings() -> Settings:

    return Settings()  # type: ignore

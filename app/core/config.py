from functools import lru_cache
from typing import Literal, Optional

from pydantic import Field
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

    # Model for the context-sufficiency evaluator. None -> LLM_MODEL.
    EVALUATOR_MODEL: Optional[str] = None

    model_config = SettingsConfigDict(

        env_file=".env",

        extra="ignore"

    )

@lru_cache

def get_settings() -> Settings:

    return Settings()  # type: ignore

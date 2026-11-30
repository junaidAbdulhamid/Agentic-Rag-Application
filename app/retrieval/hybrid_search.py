"""Hybrid retrieval orchestration.

    question
      ├─ semantic search (pgvector)  ── SEMANTIC_TOP_K
      └─ keyword search  (Postgres FTS) ── KEYWORD_TOP_K
              │
      Reciprocal Rank Fusion ── FUSION_TOP_K
              │
      Cross-encoder rerank   ── RERANK_TOP_K
              │
      final chunks → generation pipeline

Semantic and keyword search run sequentially: they share one SQLAlchemy
Session, and a Session must not be used concurrently.
"""

import logging
import time
from typing import Any, Dict, List

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.keyword_search import keyword_search
from app.retrieval.reranker import rerank_documents
from app.retrieval.vector_search import retrieve_documents

logger = logging.getLogger(__name__)


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def hybrid_search(query: str, db: Session) -> List[Dict[str, Any]]:

    settings = get_settings()
    total_start = time.perf_counter()
    timings: Dict[str, float] = {}
    stage = "semantic"

    try:
        # Stage 1: Semantic retrieval (existing baseline function)
        start = time.perf_counter()
        semantic_results = retrieve_documents(
            query=query,
            db=db,
            top_k=settings.SEMANTIC_TOP_K
        )
        timings["semantic_ms"] = _elapsed_ms(start)

        # Stage 2: Keyword retrieval
        stage = "keyword"
        start = time.perf_counter()
        keyword_results = keyword_search(
            query=query,
            db=db,
            top_k=settings.KEYWORD_TOP_K
        )
        timings["keyword_ms"] = _elapsed_ms(start)

        # Stage 3: Reciprocal Rank Fusion
        stage = "fusion"
        start = time.perf_counter()
        fused_results = reciprocal_rank_fusion(
            [semantic_results, keyword_results],
            k=settings.RRF_K,
            top_k=settings.FUSION_TOP_K
        )
        timings["fusion_ms"] = _elapsed_ms(start)

        # Stage 4: Cross-encoder reranking (skipped when nothing matched,
        # so an empty corpus never triggers a model download)
        stage = "rerank"
        start = time.perf_counter()
        if fused_results:
            final_results = rerank_documents(
                query=query,
                documents=fused_results,
                top_k=settings.RERANK_TOP_K
            )
        else:
            final_results = []
        timings["rerank_ms"] = _elapsed_ms(start)

    except Exception:
        # Log which stage failed (no query text), then propagate.
        logger.exception("Hybrid retrieval failed at stage=%s", stage)
        raise

    # Counts and latency only: no query text or chunk content in logs.
    logger.info(
        "hybrid_search query_chars=%d semantic=%d keyword=%d fused=%d "
        "final=%d semantic_ms=%s keyword_ms=%s fusion_ms=%s rerank_ms=%s "
        "total_ms=%s",
        len(query),
        len(semantic_results),
        len(keyword_results),
        len(fused_results),
        len(final_results),
        timings["semantic_ms"],
        timings["keyword_ms"],
        timings["fusion_ms"],
        timings["rerank_ms"],
        _elapsed_ms(total_start)
    )

    return final_results

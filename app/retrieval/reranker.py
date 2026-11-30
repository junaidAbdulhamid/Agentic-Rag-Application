"""Local cross-encoder reranking.

A cross-encoder reads the question and a chunk *together* in one
transformer forward pass and outputs a single relevance score. That is
more accurate than comparing two independently computed embeddings, but
too slow to run over the whole corpus, so it only rescores the small
candidate set produced by fusion.

Notes:
- The model runs locally via sentence-transformers. The first call
  downloads the weights (~90 MB) from Hugging Face and loads torch, so
  the first query is noticeably slower. Later calls reuse the cached
  in-process model.
- Scores are raw, uncalibrated relevance logits. They are only meaningful
  for ordering candidates for the same question. They are NOT
  probabilities or confidence values.
"""

import logging
from functools import lru_cache
from typing import Any, Dict, List

from app.core.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_reranker():
    """Return the process-wide CrossEncoder, loading it on first use.

    The import lives inside the function so that importing this module
    does not import torch or download model weights.
    """
    from sentence_transformers import CrossEncoder

    settings = get_settings()

    logger.info(
        "Loading cross-encoder reranker model=%s max_length=%d",
        settings.RERANKER_MODEL,
        settings.RERANKER_MAX_LENGTH
    )

    return CrossEncoder(
        settings.RERANKER_MODEL,
        max_length=settings.RERANKER_MAX_LENGTH
    )


def rerank_documents(
    query: str,
    documents: List[Dict[str, Any]],
    top_k: int = 5
) -> List[Dict[str, Any]]:

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if not documents:
        return []

    settings = get_settings()
    model = get_reranker()

    # Step 1: One (question, passage) pair per candidate
    pairs = [(query, document["content"]) for document in documents]

    # Step 2: Batched inference
    scores = model.predict(
        pairs,
        batch_size=settings.RERANKER_BATCH_SIZE,
        show_progress_bar=False
    )

    scores = [float(score) for score in scores]

    if len(scores) != len(documents):
        raise RuntimeError(
            f"Reranker returned {len(scores)} scores "
            f"for {len(documents)} candidates."
        )

    # Step 3: Attach scores to copies (input dicts stay untouched)
    reranked = [
        {**document, "rerank_score": score}
        for document, score in zip(documents, scores)
    ]

    # Step 4: Sort by reranker score; break ties with the fusion score,
    # then chunk_id, for deterministic output.
    reranked.sort(
        key=lambda d: (
            -d["rerank_score"],
            -(d.get("rrf_score") or 0.0),
            d["chunk_id"]
        )
    )

    return reranked[:top_k]

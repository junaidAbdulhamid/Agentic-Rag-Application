"""PostgreSQL full-text keyword retrieval.

Ranks chunks with PostgreSQL's native cover-density ranking (ts_rank_cd).
This is *not* BM25: ts_rank_cd scores how many query terms appear and how
close together they are, without corpus-level IDF weighting.
"""

from sqlalchemy import func, literal_column, select
from sqlalchemy.orm import Session

from app.db.models import Document, DocumentChunk

# Text-search configuration. The tsvector expression below must be
# equivalent to the GIN expression index created in
# scripts/create_indexes.py, otherwise PostgreSQL cannot use the index:
#     to_tsvector('english'::regconfig, content)
TS_CONFIG = "english"


def _ts_config():
    # A fixed SQL constant (never user input), rendered inline so the
    # query expression matches the index expression exactly.
    return literal_column(f"'{TS_CONFIG}'::regconfig")


def content_tsvector():
    """SQL expression: to_tsvector('english'::regconfig, document_chunks.content)."""
    return func.to_tsvector(_ts_config(), DocumentChunk.content)


def keyword_search(
    query: str,
    db: Session,
    top_k: int = 20
) -> list[dict]:

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    # Step 1: Searchable document representation (matches the GIN index)
    document_vector = content_tsvector()

    # Step 2: Parse the user's question into a tsquery.
    # websearch_to_tsquery accepts free text ("quoted phrases", -exclusions,
    # OR) and never raises on malformed input. The question is sent as a
    # bound parameter, never interpolated into SQL.
    search_query = func.websearch_to_tsquery(_ts_config(), query)

    # Step 3: Cover-density relevance score
    rank = func.ts_rank_cd(document_vector, search_query)

    # Step 4: Filter to matches, order by score, tie-break by chunk id
    statement = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            Document.filename,
            DocumentChunk.content,
            DocumentChunk.page_number,
            rank.label("keyword_score")
        )
        .join(
            Document,
            DocumentChunk.document_id == Document.id
        )
        .where(document_vector.op("@@")(search_query))
        .order_by(rank.desc(), DocumentChunk.id.asc())
        .limit(top_k)
    )

    rows = db.execute(statement).all()

    # Step 5: Format results (same shape as vector_search + keyword_score)
    return [
        {
            "chunk_id": row.id,
            "document_id": row.document_id,
            "filename": row.filename,
            "content": row.content,
            "page_number": row.page_number,
            "keyword_score": float(row.keyword_score)
        }
        for row in rows
    ]

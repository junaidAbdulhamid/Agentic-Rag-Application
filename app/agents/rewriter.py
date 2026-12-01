"""Structured query rewriting for retrieval recovery.

The rewriter proposes a new *retrieval* query when the evaluator judged
the retrieved context insufficient. It never changes the user's question.

Outcomes:
- a usable new query                      -> returned (stripped)
- an empty / oversized proposal           -> returned as "" (the node
  treats it as "no usable rewrite" and stops the recovery path)
- malformed output, refusal, API failure  -> QueryRewriteError / API
  exception propagates (operational failure, HTTP 500)
"""

from functools import lru_cache
from typing import List

from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from app.agents.prompts import QUERY_REWRITE_PROMPT
from app.agents.structured import (
    StructuredOutputError,
    build_structured_chain,
    parse_structured,
)

# Same limit as the API's question length (QueryRequest.max_length).
MAX_QUERY_LENGTH = 2000


class RewrittenQuery(BaseModel):
    # Length is enforced in Python (rewrite_query) rather than in the JSON
    # schema, so an empty or oversized proposal ends the recovery path
    # gracefully instead of surfacing as a schema-validation error.
    query: str = Field(description="Optimized document retrieval query")


class QueryRewriteError(StructuredOutputError):
    """The rewriter ran but returned no valid structured result."""


@lru_cache(maxsize=1)
def get_rewrite_chain() -> Runnable:
    return build_structured_chain(QUERY_REWRITE_PROMPT, RewrittenQuery)


def normalize_query(query: str) -> str:
    """Case- and whitespace-insensitive form used for duplicate detection.

    Catches superficial variants ("Knowledge  Distillation" vs
    "knowledge distillation"). It does NOT detect semantically equivalent
    rephrasings; that would need an extra embedding call per rewrite.
    """
    return " ".join(query.casefold().split())


def rewrite_query(
    question: str,
    search_query: str,
    evaluation_reason: str,
    previous_queries: List[str]
) -> str:
    """Return a proposed retrieval query, or "" if none is usable."""
    result = get_rewrite_chain().invoke({
        "question": question,
        "search_query": search_query,
        "evaluation_reason": evaluation_reason or "(none)",
        "previous_queries": "\n".join(
            f"- {query}" for query in previous_queries
        ) or "(none)",
    })

    rewritten = parse_structured(
        result, RewrittenQuery, QueryRewriteError, "Query rewriter"
    )

    query = " ".join(rewritten.query.split())  # collapse whitespace

    if len(query) > MAX_QUERY_LENGTH:
        return ""

    return query

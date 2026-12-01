"""Graph state and per-invocation runtime context.

AgentState is the data that flows between nodes. Each node returns a
*partial* dict; LangGraph merges it into the state (default reducer:
overwrite the key). Nodes never mutate the state they receive; list
fields are replaced with new lists, never appended to in place.

AgentContext carries request-scoped dependencies (the SQLAlchemy session)
that must NOT live in state: state is plain data, while a session is a
live, non-serializable resource owned by the FastAPI request.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, TypedDict

from sqlalchemy.orm import Session


class AgentState(TypedDict):

    # Original user question; never modified by any node. Used for
    # context evaluation, generation, and citation grounding.
    question: str

    # Query sent to hybrid retrieval. Starts as the question; only the
    # rewrite node changes it.
    search_query: str

    # Chunks from the LATEST retrieval attempt (replaced, not accumulated).
    retrieved_documents: List[Dict[str, Any]]

    # Evaluator decision and its (internal, diagnostic) explanation.
    context_sufficient: bool
    evaluation_reason: Optional[str]

    # Bounded recovery loop.
    retry_count: int             # additional retrievals scheduled so far
    previous_queries: List[str]  # queries actually executed, in order
    rewrite_exhausted: bool      # rewriter could not produce a new query
    last_chunk_ids: List[int]    # chunk ids returned by the latest retrieval
    retrieval_unchanged: bool    # latest retry returned the same chunk set

    # Public response fields.
    answer: str
    sources: List[Dict[str, Any]]

    # Answer validation.
    citations_valid: bool
    citation_errors: List[str]
    generation_abstained: bool   # generator returned the no-answer token


def initial_state(question: str) -> AgentState:
    """Fresh state for one request (new list objects on every call)."""
    return {
        "question": question,
        "search_query": question,
        "retrieved_documents": [],
        "context_sufficient": False,
        "evaluation_reason": None,
        "retry_count": 0,
        "previous_queries": [],
        "rewrite_exhausted": False,
        "last_chunk_ids": [],
        "retrieval_unchanged": False,
        "answer": "",
        "sources": [],
        "citations_valid": False,
        "citation_errors": [],
        "generation_abstained": False,
    }


@dataclass(frozen=True)
class AgentContext:
    """Request-scoped dependencies, passed via graph.invoke(context=...)."""

    db: Session

    # Short correlation id included in every node log line.
    run_id: str

    # time.monotonic() value after which no new graph step may start.
    # None disables the check (used by direct graph tests).
    deadline: Optional[float] = None

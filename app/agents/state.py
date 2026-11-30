"""Graph state and per-invocation runtime context.

AgentState is the data that flows between nodes. Each node returns a
*partial* dict; LangGraph merges it into the state (default reducer:
overwrite the key). Nodes never mutate the state they receive.

AgentContext carries request-scoped dependencies (the SQLAlchemy session)
that must NOT live in state: state is plain data, while a session is a
live, non-serializable resource owned by the FastAPI request.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, TypedDict

from sqlalchemy.orm import Session


class AgentState(TypedDict):

    # Original user question; never modified by any node.
    question: str

    # Final reranked chunks from hybrid retrieval.
    retrieved_documents: List[Dict[str, Any]]

    # Evaluator decision and its (internal, diagnostic) explanation.
    context_sufficient: bool
    evaluation_reason: Optional[str]

    # Public response fields.
    answer: str
    sources: List[Dict[str, Any]]


def initial_state(question: str) -> AgentState:
    """Fresh state for one request (new list objects on every call)."""
    return {
        "question": question,
        "retrieved_documents": [],
        "context_sufficient": False,
        "evaluation_reason": None,
        "answer": "",
        "sources": [],
    }


@dataclass(frozen=True)
class AgentContext:
    """Request-scoped dependencies, passed via graph.invoke(context=...)."""

    db: Session

    # Short correlation id included in every node log line.
    run_id: str

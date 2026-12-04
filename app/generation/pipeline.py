"""Baseline (deterministic) RAG pipeline: retrieve -> generate.

Kept alongside the agentic LangGraph workflow (app/agents/graph.py) so the
two can be compared in evaluations. Select it with RAG_MODE=baseline.

execute_rag_pipeline() is the internal entry point: it returns the
retrieved documents and the raw generation outcome, which offline
evaluation (app/evaluation/adapters.py) needs. run_rag_pipeline() is the
public API contract and returns only {answer, sources}.

The retriever is pluggable so the same code path serves both evaluated
baselines: hybrid retrieval (default, production) and semantic-only
retrieval (app.retrieval.vector_search.retrieve_documents).
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy.orm import Session

from app.retrieval.hybrid_search import hybrid_search

from app.generation.llm import generate_answer

from app.generation.context import format_context, format_sources

from app.generation.prompts import is_no_answer

# Public message when the pipeline cannot answer.
NO_DOCUMENTS_MESSAGE = "No relevant documents are available."

Retriever = Callable[[str, Session], List[Dict[str, Any]]]


@dataclass
class PipelineResult:
    """Internal outcome of one baseline execution (not an API schema)."""

    documents: List[Dict[str, Any]] = field(default_factory=list)
    # Exactly what the generator returned; None when generation was skipped.
    raw_answer: Optional[str] = None
    abstained: bool = False
    answer: str = ""
    sources: List[Dict[str, Any]] = field(default_factory=list)

    def public(self) -> Dict[str, Any]:
        return {"answer": self.answer, "sources": self.sources}


def execute_rag_pipeline(

    question: str,

    db: Session,

    retriever: Optional[Retriever] = None

) -> PipelineResult:

    # Step 1: Retrieve relevant documents. Default: hybrid search
    # (semantic + keyword -> RRF -> cross-encoder rerank). Looked up at call
    # time so tests can monkeypatch pipeline.hybrid_search.

    retrieve = retriever or (lambda query, session: hybrid_search(
        query=query, db=session
    ))

    documents = retrieve(question, db)

    # Step 2: Handle empty retrieval (no generation call)

    if not documents:

        return PipelineResult(
            documents=[], abstained=True, answer=NO_DOCUMENTS_MESSAGE
        )

    # Step 3: Construct context

    context = format_context(documents)

    # Step 4: Generate answer

    answer = generate_answer(

        question=question,

        context=context

    )

    # The model signals "cannot answer from this context" with an exact
    # token; never show the raw token to users.

    if is_no_answer(answer):

        return PipelineResult(
            documents=documents, raw_answer=answer, abstained=True,
            answer=NO_DOCUMENTS_MESSAGE
        )

    # Step 5: Format sources (source_id matches the [Source n] labels)

    return PipelineResult(
        documents=documents, raw_answer=answer, abstained=False,
        answer=answer, sources=format_sources(documents)
    )


def run_rag_pipeline(

    question: str,

    db: Session

) -> dict:

    return execute_rag_pipeline(question, db).public()

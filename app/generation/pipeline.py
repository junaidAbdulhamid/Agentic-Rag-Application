"""Baseline (deterministic) hybrid RAG pipeline.

Kept alongside the agentic LangGraph workflow (app/agents/graph.py) so the
two can be compared in evaluations. Select it with RAG_MODE=baseline.
"""

from sqlalchemy.orm import Session

from app.retrieval.hybrid_search import hybrid_search

from app.generation.llm import generate_answer

from app.generation.context import format_context, format_sources

from app.generation.prompts import is_no_answer

def run_rag_pipeline(

    question: str,

    db: Session

) -> dict:

    # Step 1: Retrieve relevant documents
    # (semantic + keyword -> RRF -> cross-encoder rerank).
    # The semantic-only baseline remains available as
    # app.retrieval.vector_search.retrieve_documents for evaluations.

    documents = hybrid_search(

        query=question,

        db=db

    )

    # Step 2: Handle empty retrieval

    if not documents:

        return {

            "answer": "No relevant documents are available.",

            "sources": []

        }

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

        return {

            "answer": "No relevant documents are available.",

            "sources": []

        }

    # Step 5: Format sources (source_id matches the [Source n] labels)

    sources = format_sources(documents)

    # Step 6: Return result

    return {

        "answer": answer,

        "sources": sources

    }

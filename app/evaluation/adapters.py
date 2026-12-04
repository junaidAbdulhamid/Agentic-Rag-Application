"""One execution interface for the three architectures under test.

    adapter.run(question_id, question, db) -> EvaluationOutput

Adapters receive ONLY the question text (never the reference answer or
evidence), call the existing production code paths, and translate what
happened into the standardized EvaluationOutput:

    vector   execute_rag_pipeline(retriever = semantic top-K)
    hybrid   execute_rag_pipeline(retriever = hybrid_search)  [= baseline]
    agentic  execute_agentic_rag(trace=True)                  [= LangGraph]

Operational failures are captured as EvaluationOutput.error (with the
latency up to the failure) instead of propagating, so one failing
question never aborts a benchmark run. They are never turned into
abstentions.
"""

import logging
import time
from typing import Any, Callable, Dict, List, Optional, Protocol

from sqlalchemy.orm import Session

from app.agents import graph as agent_graph
from app.agents import nodes
from app.agents.citation_validator import extract_citations, validate_citations
from app.core.config import get_settings
from app.evaluation.schemas import (
    CitationOutcome,
    ContextDecision,
    ErrorInfo,
    EvaluationOutput,
    RetrievalAttempt,
    RetrievedChunk,
    UsageStats,
)
from app.evaluation.telemetry import UsageTracker, track_usage
from app.generation import pipeline
from app.generation.context import format_sources
from app.retrieval.vector_search import retrieve_documents

logger = logging.getLogger(__name__)

MAX_ERROR_CHARS = 300


class SystemAdapter(Protocol):
    name: str

    def run(self, question_id: str, question: str, db: Session) -> EvaluationOutput:
        ...


def to_chunks(documents: List[Dict[str, Any]]) -> List[RetrievedChunk]:
    return [
        RetrievedChunk(
            rank=rank,
            chunk_id=document["chunk_id"],
            document_id=document.get("document_id"),
            filename=document.get("filename"),
            page_number=document.get("page_number"),
            content=document.get("content") or "",
            similarity=document.get("similarity"),
            keyword_score=document.get("keyword_score"),
            rrf_score=document.get("rrf_score"),
            rerank_score=document.get("rerank_score"),
        )
        for rank, document in enumerate(documents, start=1)
    ]


def error_info(error: BaseException) -> ErrorInfo:
    # Type + truncated message only; no tracebacks or request payloads.
    return ErrorInfo(type=type(error).__name__,
                     message=str(error)[:MAX_ERROR_CHARS])


def usage_stats(tracker: UsageTracker, llm_calls: int,
                embedding_calls: int) -> UsageStats:
    totals = tracker.totals(expected_calls=llm_calls)
    return UsageStats(
        llm_calls=llm_calls,
        input_tokens=totals["input_tokens"],
        output_tokens=totals["output_tokens"],
        usage_complete=totals["usage_complete"],
        by_model=totals["by_model"],
        embedding_calls=embedding_calls,
    )


def failed_usage(tracker: UsageTracker) -> UsageStats:
    """Usage of an execution that raised: how many calls ran before the
    failure is not known from app-level telemetry, so tokens are unknown."""
    totals = tracker.totals()
    return UsageStats(llm_calls=tracker.calls, usage_complete=False,
                      by_model=totals["by_model"])


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


# ---------------------------------------------------------------------------
# Baselines: vector and hybrid (same pipeline, different retriever)
# ---------------------------------------------------------------------------

class PipelineAdapter:
    """Retrieve once, generate once (no evaluation, retries, validation)."""

    def __init__(self, name: str, retriever: Optional[Callable] = None):
        self.name = name
        self._retriever = retriever

    def run(self, question_id: str, question: str, db: Session) -> EvaluationOutput:
        output = EvaluationOutput(system=self.name, question_id=question_id)
        start = time.perf_counter()
        with track_usage() as tracker:
            try:
                result = pipeline.execute_rag_pipeline(
                    question, db, retriever=self._retriever
                )
            except Exception as error:  # operational failure, recorded
                output.error = error_info(error)
                output.latency_ms = _elapsed_ms(start)
                output.usage = failed_usage(tracker)
                return output
        output.latency_ms = _elapsed_ms(start)

        generated = result.raw_answer is not None
        output.attempts = [RetrievalAttempt(
            attempt=1, query=question, documents=to_chunks(result.documents)
        )]
        output.answer = result.answer
        output.abstained = result.abstained
        if result.abstained:
            output.abstention_reason = (
                "no_documents" if not result.documents
                else "generation_abstained"
            )
        output.generated_answer = result.raw_answer
        output.returned_sources = result.sources
        if not result.abstained:
            valid_ids = {s["source_id"] for s in result.sources}
            output.cited_source_ids = sorted(
                extract_citations(result.answer) & valid_ids
            )
        output.usage = usage_stats(
            tracker, llm_calls=1 if generated else 0, embedding_calls=1
        )
        return output


def vector_retriever(question: str, db: Session) -> List[Dict[str, Any]]:
    """Semantic-only baseline: pgvector cosine top-K (TOP_K)."""
    return retrieve_documents(query=question, db=db,
                              top_k=get_settings().TOP_K)


def make_vector_adapter() -> PipelineAdapter:
    return PipelineAdapter("vector", retriever=vector_retriever)


def make_hybrid_adapter() -> PipelineAdapter:
    # retriever=None -> execute_rag_pipeline's default hybrid_search, i.e.
    # exactly the production baseline (RAG_MODE=baseline).
    return PipelineAdapter("hybrid", retriever=None)


# ---------------------------------------------------------------------------
# Agentic (LangGraph)
# ---------------------------------------------------------------------------

class AgenticAdapter:
    name = "agentic"

    def run(self, question_id: str, question: str, db: Session) -> EvaluationOutput:
        output = EvaluationOutput(system=self.name, question_id=question_id)
        start = time.perf_counter()
        with track_usage() as tracker:
            try:
                run = agent_graph.execute_agentic_rag(question, db, trace=True)
            except Exception as error:
                output.error = error_info(error)
                output.latency_ms = _elapsed_ms(start)
                output.usage = failed_usage(tracker)
                return output
        output.latency_ms = _elapsed_ms(start)
        return translate_agent_run(output, run.final_state, run.steps, tracker)


def translate_agent_run(output: EvaluationOutput, final_state: Dict[str, Any],
                        steps: List[Dict[str, Any]],
                        tracker: UsageTracker) -> EvaluationOutput:
    """Rebuild per-attempt telemetry from the ordered node updates."""
    attempts: List[RetrievalAttempt] = []
    decisions: List[ContextDecision] = []
    llm_calls = 0
    generated_answer: Optional[str] = None
    candidate_sources: List[Dict[str, Any]] = []
    citation: Optional[CitationOutcome] = None

    for step in steps:
        node, update = step["node"], step["update"]
        if node == "retrieve":
            documents = update.get("retrieved_documents", [])
            attempts.append(RetrievalAttempt(
                attempt=len(attempts) + 1,
                query=update["previous_queries"][-1],
                documents=to_chunks(documents),
                unchanged=bool(update.get("retrieval_unchanged")),
            ))
        elif node == "evaluate":
            last = attempts[-1] if attempts else None
            skipped = last is None or not last.documents or last.unchanged
            llm_calls += 0 if skipped else 1
            decisions.append(ContextDecision(
                attempt=len(attempts),
                sufficient=update.get("context_sufficient") is True,
                reason=update.get("evaluation_reason"),
                llm_skipped=skipped,
            ))
        elif node == "rewrite":
            # Routing only enters rewrite with budget left, and every such
            # entry calls the rewriter LLM (accepted or not).
            llm_calls += 1
        elif node == "generate":
            llm_calls += 1
            generated_answer = update.get("answer")
            candidate_sources = update.get("sources", [])
        elif node == "validate":
            if update.get("generation_abstained"):
                citation = CitationOutcome(checked=False,
                                           generation_abstained=True)
                continue
            structural = validate_citations(generated_answer or "",
                                            candidate_sources)
            semantic_ran = structural["valid"]
            llm_calls += 1 if semantic_ran else 0
            valid = update.get("citations_valid") is True
            citation = CitationOutcome(
                checked=True,
                valid=valid,
                failed_stage=None if valid else (
                    "semantic" if semantic_ran else "structural"),
                errors=list(update.get("citation_errors", [])),
            )

    answered = final_state.get("citations_valid") is True
    output.attempts = attempts
    output.context_decisions = decisions
    output.citation = citation
    output.retry_count = int(final_state.get("retry_count", 0))
    output.answer = final_state.get("answer", "")
    output.abstained = not answered
    output.abstention_reason = None if answered else \
        nodes._abstention_cause(final_state)  # same cause the agent logs
    output.generated_answer = generated_answer
    output.returned_sources = list(final_state.get("sources", []))
    if answered:
        output.cited_source_ids = sorted(
            s["source_id"] for s in output.returned_sources)
    output.usage = usage_stats(tracker, llm_calls=llm_calls,
                               embedding_calls=len(attempts))
    return output


ADAPTER_FACTORIES = {
    "vector": make_vector_adapter,
    "hybrid": make_hybrid_adapter,
    "agentic": AgenticAdapter,
}


def build_adapters(systems: List[str]) -> Dict[str, SystemAdapter]:
    unknown = [s for s in systems if s not in ADAPTER_FACTORIES]
    if unknown:
        raise ValueError(f"unknown systems: {unknown}")
    return {name: ADAPTER_FACTORIES[name]() for name in systems}


def candidate_sources_for(output: EvaluationOutput) -> List[Dict[str, Any]]:
    """Sources the generator could cite ([Source n] = final docs order)."""
    return format_sources([
        chunk.model_dump() for chunk in output.final_documents
    ])

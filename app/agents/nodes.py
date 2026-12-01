"""LangGraph node functions and routers for the agentic RAG workflow.

Every node:
- receives the current AgentState (read-only by convention),
- returns a partial dict with only the keys it changes (lists are
  replaced with new lists, never mutated in place),
- delegates real work to existing subsystems (hybrid_search,
  generate_answer) or to a structured LangChain chain.

Nodes are plain functions so they can be unit-tested without LangGraph.
The graph wiring (app/agents/graph.py) adapts them to LangGraph's
(state, runtime) signature and injects request-scoped dependencies.

Routers are pure functions of state (plus the retry budget from config):
no I/O, no LLM calls.

Logging: counts, booleans, and latencies only. Never question text,
search queries, document content, prompts, answers, or raw model output.
Evaluator reasons are logged at DEBUG only.
"""

import logging
import time
from functools import lru_cache
from typing import Any, Dict, Literal

from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.agents.citation_validator import (
    is_grounded,
    validate_citations,
    validate_grounding,
)
from app.agents.prompts import CONTEXT_EVALUATION_PROMPT
from app.agents.rewriter import normalize_query, rewrite_query
from app.agents.state import AgentState
from app.agents.structured import (
    StructuredOutputError,
    build_structured_chain,
    parse_structured,
)
from app.core.config import get_settings
from app.generation.context import format_context, format_sources
from app.generation.llm import generate_answer
from app.generation.prompts import is_no_answer
from app.retrieval.hybrid_search import hybrid_search

logger = logging.getLogger(__name__)

# Public abstention messages.
ABSTENTION_MESSAGE = (
    "The available documents do not contain "
    "sufficient information to answer your question."
)

GROUNDING_FAILURE_MESSAGE = (
    "I could not produce an answer that "
    "was adequately supported by the sources."
)

NO_DOCUMENTS_REASON = "No documents retrieved."

# Fed back to the rewriter when a rewrite brought back the same chunks.
UNCHANGED_DOCUMENTS_REASON = (
    "The rewritten query retrieved exactly the same documents as the "
    "previous attempt, which were already judged insufficient. Try a "
    "substantially different query."
)


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _max_retries() -> int:
    return get_settings().MAX_RETRIEVAL_RETRIES


# ---------------------------------------------------------------------------
# Structured context evaluation
# ---------------------------------------------------------------------------

class ContextEvaluation(BaseModel):

    sufficient: bool = Field(
        description="Whether the context can answer the question"
    )

    reason: str = Field(
        description="Brief explanation of the evaluation decision"
    )


class ContextEvaluationError(StructuredOutputError):
    """The evaluator ran but did not produce a valid ContextEvaluation.

    This is an operational failure (malformed output, refusal), not a
    judgment that the context is insufficient, so it must never be
    turned into an abstention.
    """


@lru_cache(maxsize=1)
def get_evaluation_chain() -> Runnable:
    """CONTEXT_EVALUATION_PROMPT | llm.with_structured_output(...), once.

    Uses OpenAI Structured Outputs (method="json_schema", the
    langchain-openai default).
    """
    return build_structured_chain(CONTEXT_EVALUATION_PROMPT, ContextEvaluation)


def _parse_evaluation(result: Any) -> ContextEvaluation:
    return parse_structured(
        result, ContextEvaluation, ContextEvaluationError, "Evaluator"
    )


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def retrieve_node(
    state: AgentState,
    db: Session,
    run_id: str = "-"
) -> Dict[str, Any]:
    """Run hybrid retrieval for the CURRENT search query.

    Replaces retrieved_documents with this attempt's results (evidence is
    not accumulated across attempts), records the executed query exactly
    once, and resets the evaluation fields for the new documents.
    """
    attempt = len(state["previous_queries"]) + 1
    start = time.perf_counter()

    documents = hybrid_search(query=state["search_query"], db=db)

    chunk_ids = sorted(document["chunk_id"] for document in documents)
    # Same evidence as the previous attempt (order ignored): the evaluator
    # already judged it insufficient, so it must not be re-judged.
    unchanged = bool(chunk_ids) and chunk_ids == state["last_chunk_ids"]

    logger.info(
        "agent run_id=%s node=retrieve attempt=%d documents=%d "
        "unchanged=%s latency_ms=%s",
        run_id, attempt, len(documents), unchanged, _elapsed_ms(start)
    )

    return {
        "retrieved_documents": documents,
        "previous_queries": [*state["previous_queries"], state["search_query"]],
        "last_chunk_ids": chunk_ids,
        "retrieval_unchanged": unchanged,
        "context_sufficient": False,
        "evaluation_reason": None,
    }


def evaluate_node(
    state: AgentState,
    run_id: str = "-"
) -> Dict[str, Any]:
    """Ask the LLM whether the context answers the ORIGINAL question."""
    documents = state["retrieved_documents"]

    # No context -> nothing to evaluate; skip the paid LLM call.
    if not documents:
        logger.info(
            "agent run_id=%s node=evaluate sufficient=False "
            "skipped_llm=True reason=no_documents",
            run_id
        )
        return {
            "context_sufficient": False,
            "evaluation_reason": NO_DOCUMENTS_REASON,
        }

    # Rewrite returned the documents already judged insufficient: keep that
    # verdict without another LLM call (and without letting a re-roll of
    # the same judgment count as a "successful" retry).
    if state["retrieval_unchanged"]:
        logger.info(
            "agent run_id=%s node=evaluate sufficient=False "
            "skipped_llm=True reason=unchanged_documents",
            run_id
        )
        return {
            "context_sufficient": False,
            "evaluation_reason": UNCHANGED_DOCUMENTS_REASON,
        }

    start = time.perf_counter()

    result = get_evaluation_chain().invoke({
        "question": state["question"],  # never the rewritten query
        "context": format_context(documents),
    })
    evaluation = _parse_evaluation(result)

    logger.info(
        "agent run_id=%s node=evaluate sufficient=%s latency_ms=%s",
        run_id, evaluation.sufficient, _elapsed_ms(start)
    )
    logger.debug(
        "agent run_id=%s evaluation_reason=%s", run_id, evaluation.reason
    )

    return {
        "context_sufficient": evaluation.sufficient,
        "evaluation_reason": evaluation.reason,
    }


def rewrite_node(
    state: AgentState,
    run_id: str = "-"
) -> Dict[str, Any]:
    """Propose a new retrieval query using the evaluator's feedback.

    Schedules a retry (retry_count + 1) only for a usable, previously
    unseen query; otherwise marks the rewriter exhausted. The new query is
    added to previous_queries by retrieve_node, when it actually runs.
    """
    max_retries = _max_retries()

    # Defensive: routing should never send us here without budget.
    if state["retry_count"] >= max_retries:
        logger.info(
            "agent run_id=%s node=rewrite accepted=False reason=no_budget",
            run_id
        )
        return {"rewrite_exhausted": True}

    start = time.perf_counter()

    new_query = rewrite_query(
        question=state["question"],
        search_query=state["search_query"],
        evaluation_reason=state["evaluation_reason"] or "",
        previous_queries=state["previous_queries"],
    )

    normalized = normalize_query(new_query)
    executed = {normalize_query(q) for q in state["previous_queries"]}

    if not normalized or normalized in executed:
        logger.info(
            "agent run_id=%s node=rewrite accepted=False reason=%s "
            "latency_ms=%s",
            run_id, "empty" if not normalized else "duplicate",
            _elapsed_ms(start)
        )
        return {"rewrite_exhausted": True}

    retry_count = state["retry_count"] + 1
    logger.info(
        "agent run_id=%s node=rewrite accepted=True retry=%d "
        "retries_remaining=%d query_chars=%d latency_ms=%s",
        run_id, retry_count, max_retries - retry_count, len(new_query),
        _elapsed_ms(start)
    )

    return {
        "search_query": new_query,
        "retry_count": retry_count,
        "rewrite_exhausted": False,
    }


def generate_node(
    state: AgentState,
    run_id: str = "-"
) -> Dict[str, Any]:
    """Generate an answer to the ORIGINAL question with the existing chain."""
    documents = state["retrieved_documents"]
    start = time.perf_counter()

    answer = generate_answer(
        question=state["question"],
        context=format_context(documents)
    )

    logger.info(
        "agent run_id=%s node=generate sources=%d latency_ms=%s",
        run_id, len(documents), _elapsed_ms(start)
    )

    # Candidate answer + all candidate sources; validate_citations_node
    # decides what (if anything) is returned to the user.
    return {
        "answer": answer,
        "sources": format_sources(documents),
    }


def validate_citations_node(
    state: AgentState,
    run_id: str = "-"
) -> Dict[str, Any]:
    """Structural citation check, then (only if it passes) LLM grounding."""
    answer = state["answer"]

    # Explicit generation-level abstention: a successful, sourceless outcome.
    if is_no_answer(answer):
        logger.info(
            "agent run_id=%s node=validate outcome=generation_abstained",
            run_id
        )
        return {
            "citations_valid": False,
            "citation_errors": [],
            "generation_abstained": True,
        }

    # 1. Structural (deterministic, free).
    start = time.perf_counter()
    structural = validate_citations(answer=answer, sources=state["sources"])
    structural_ms = _elapsed_ms(start)

    if not structural["valid"]:
        logger.info(
            "agent run_id=%s node=validate structural_valid=False "
            "errors=%d semantic_skipped=True structural_ms=%s",
            run_id, len(structural["errors"]), structural_ms
        )
        return {
            "citations_valid": False,
            "citation_errors": structural["errors"],
        }

    # 2. Semantic (LLM), against the exact context used for generation.
    start = time.perf_counter()
    semantic = validate_grounding(
        question=state["question"],
        answer=answer,
        context=format_context(state["retrieved_documents"]),
    )
    semantic_ms = _elapsed_ms(start)

    if not is_grounded(semantic):
        logger.info(
            "agent run_id=%s node=validate structural_valid=True "
            "semantic_valid=False problems=%d structural_ms=%s "
            "semantic_ms=%s",
            run_id, len(semantic.unsupported_claims), structural_ms,
            semantic_ms
        )
        return {
            "citations_valid": False,
            "citation_errors": (
                list(semantic.unsupported_claims)
                or ["Citation grounding check failed."]
            ),
        }

    cited_ids = set(structural["cited_ids"])
    cited_sources = [
        source for source in state["sources"]
        if source["source_id"] in cited_ids
    ]  # original source_ids kept; no renumbering

    logger.info(
        "agent run_id=%s node=validate structural_valid=True "
        "semantic_valid=True cited_sources=%d structural_ms=%s semantic_ms=%s",
        run_id, len(cited_sources), structural_ms, semantic_ms
    )

    return {
        "citations_valid": True,
        "citation_errors": [],
        "sources": cited_sources,
    }


def _abstention_cause(state: AgentState) -> str:
    if state["generation_abstained"]:
        return "generation_abstained"
    if state["citation_errors"]:
        return "citation_invalid"
    if not state["retrieved_documents"]:
        return "no_documents"
    if state["rewrite_exhausted"]:
        return "rewrite_exhausted"
    if state["retry_count"] >= _max_retries() and _max_retries() > 0:
        return "retries_exhausted"
    return "evaluator_insufficient"


def abstain_node(
    state: AgentState,
    run_id: str = "-"
) -> Dict[str, Any]:
    """Controlled response (no LLM, no retrieval). Replaces any rejected
    generated answer; internal diagnostics stay in state."""
    cause = _abstention_cause(state)
    message = (
        GROUNDING_FAILURE_MESSAGE if cause == "citation_invalid"
        else ABSTENTION_MESSAGE
    )

    logger.info(
        "agent run_id=%s node=abstain cause=%s retrievals=%d",
        run_id, cause, len(state["previous_queries"])
    )

    return {
        "answer": message,
        "sources": [],
    }


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def route_after_evaluation(
    state: AgentState
) -> Literal["generate", "rewrite", "abstain"]:
    """generate if sufficient; rewrite while budget remains; else abstain.

    Only an actual True reaches generation. No rewrite is attempted when
    retrieval returned nothing: semantic search returns candidates
    whenever the corpus has any chunks, so zero documents means an empty
    corpus, which no rewritten query can fix.
    """
    if state["context_sufficient"] is True:
        return "generate"

    if (
        state["retrieved_documents"]
        and not state["rewrite_exhausted"]
        and state["retry_count"] < _max_retries()
    ):
        return "rewrite"

    return "abstain"


def route_after_rewrite(
    state: AgentState
) -> Literal["retrieve", "abstain"]:
    if state["rewrite_exhausted"]:
        return "abstain"
    return "retrieve"


def route_after_validation(
    state: AgentState
) -> Literal["accept", "abstain"]:
    if state["citations_valid"] is True:
        return "accept"
    return "abstain"

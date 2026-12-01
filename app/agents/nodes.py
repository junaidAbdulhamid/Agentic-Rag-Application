"""LangGraph node functions for the agentic RAG workflow.

Every node:
- receives the current AgentState (read-only by convention),
- returns a partial dict with only the keys it changes,
- delegates real work to existing subsystems (hybrid_search,
  generate_answer) or to a LangChain chain (context evaluation).

Nodes are plain functions so they can be unit-tested without LangGraph.
The graph wiring (app/agents/graph.py) adapts them to LangGraph's
(state, runtime) signature and injects request-scoped dependencies.

Logging: counts, booleans, and latencies only, never question text,
document content, prompts, or raw model output (the evaluator's reason
is logged at DEBUG only).
"""

import logging
import time
from functools import lru_cache
from typing import Any, Dict, Literal

from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.agents.prompts import CONTEXT_EVALUATION_PROMPT
from app.agents.state import AgentState
from app.generation.context import format_context, format_sources
from app.generation.llm import generate_answer
from app.retrieval.hybrid_search import hybrid_search

logger = logging.getLogger(__name__)

ABSTENTION_MESSAGE = (
    "The available documents do not contain "
    "sufficient information to answer your question."
)

NO_DOCUMENTS_REASON = "No documents retrieved."


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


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


class ContextEvaluationError(RuntimeError):
    """The evaluator ran but did not produce a valid ContextEvaluation.

    This is an operational failure (malformed output, refusal), not a
    judgment that the context is insufficient, so it must never be
    turned into an abstention.
    """


@lru_cache(maxsize=1)
def get_evaluation_chain() -> Runnable:
    """prompt | llm.with_structured_output(ContextEvaluation), built once.

    Uses OpenAI Structured Outputs (method="json_schema", the
    langchain-openai default): the API constrains the model to emit JSON
    matching the ContextEvaluation schema. include_raw=True makes parse
    failures visible as `parsing_error` instead of raising deep inside
    the chain, so they can be reported explicitly.
    """
    from app.core.config import get_settings
    from app.generation.llm import llm as generation_llm

    settings = get_settings()
    model_name = settings.EVALUATOR_MODEL or settings.LLM_MODEL

    if model_name == settings.LLM_MODEL:
        evaluator_llm = generation_llm  # reuse the existing ChatOpenAI
    else:
        from langchain_openai import ChatOpenAI
        from pydantic import SecretStr

        evaluator_llm = ChatOpenAI(
            model=model_name,
            api_key=SecretStr(settings.OPENAI_API_KEY),
            temperature=0,
            timeout=settings.OPENAI_TIMEOUT_SECONDS,
            max_retries=settings.OPENAI_MAX_RETRIES
        )

    return CONTEXT_EVALUATION_PROMPT | evaluator_llm.with_structured_output(
        ContextEvaluation,
        include_raw=True
    )


def _parse_evaluation(result: Any) -> ContextEvaluation:
    """Validate the include_raw result dict; raise on anything unexpected."""
    if not isinstance(result, dict):
        raise ContextEvaluationError(
            f"Unexpected evaluator result type: {type(result).__name__}"
        )

    parsing_error = result.get("parsing_error")
    if parsing_error is not None:
        raise ContextEvaluationError(
            "Evaluator returned malformed structured output."
        ) from parsing_error

    parsed = result.get("parsed")
    if not isinstance(parsed, ContextEvaluation):
        raise ContextEvaluationError(
            "Evaluator returned no structured evaluation."
        )

    return parsed


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def retrieve_node(
    state: AgentState,
    db: Session,
    run_id: str = "-"
) -> Dict[str, Any]:
    """Run the existing hybrid retrieval subsystem for the question."""
    start = time.perf_counter()

    documents = hybrid_search(query=state["question"], db=db)

    logger.info(
        "agent run_id=%s node=retrieve documents=%d latency_ms=%s",
        run_id, len(documents), _elapsed_ms(start)
    )

    return {"retrieved_documents": documents}


def evaluate_node(
    state: AgentState,
    run_id: str = "-"
) -> Dict[str, Any]:
    """Ask the LLM whether the retrieved context can answer the question."""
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

    start = time.perf_counter()

    result = get_evaluation_chain().invoke({
        "question": state["question"],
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


def generate_node(
    state: AgentState,
    run_id: str = "-"
) -> Dict[str, Any]:
    """Generate a grounded answer with the existing LCEL generation chain."""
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

    return {
        "answer": answer,
        "sources": format_sources(documents),
    }


def abstain_node(
    state: AgentState,
    run_id: str = "-"
) -> Dict[str, Any]:
    """Return a controlled 'insufficient information' response (no LLM)."""
    cause = (
        "no_documents" if not state["retrieved_documents"]
        else "evaluator_insufficient"
    )

    logger.info("agent run_id=%s node=abstain cause=%s", run_id, cause)

    # evaluation_reason stays in state for diagnostics; it is not public.
    return {
        "answer": ABSTENTION_MESSAGE,
        "sources": [],
    }


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def route_after_evaluation(
    state: AgentState
) -> Literal["generate", "abstain"]:
    """Deterministic branch selection from the evaluator's boolean.

    Only an actual True reaches generation; anything else abstains.
    """
    if state["context_sufficient"] is True:
        return "generate"

    return "abstain"

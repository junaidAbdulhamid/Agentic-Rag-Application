"""LangGraph workflow: bounded retrieval recovery + citation validation.

    START
      │
    retrieve ◄──────────────────────┐   hybrid_search(search_query)
      │                             │
    evaluate                        │   structured LLM: context sufficient
      │                             │   for the ORIGINAL question?
      ├─ sufficient ─► generate     │
      │                  │          │
      │               validate      │   structural [Source N] check, then
      │                  │          │   LLM grounding (skipped if the
      │        ┌─ valid ─┴─ invalid │   structural check fails)
      │        ▼            │       │
      │       END           ▼       │
      ├─ retries left ─► rewrite ───┘   new search_query (structured LLM)
      │                    │
      │                    └─ duplicate / unusable ─┐
      └─ otherwise ─────────────────────────────────┴─► abstain ─► END

Termination
-----------
The business-level bound is MAX_RETRIEVAL_RETRIES: retry_count increases
by exactly one per accepted rewrite and routing stops rewriting once it
reaches the budget (or the rewriter repeats itself), so at most
MAX_RETRIEVAL_RETRIES + 1 retrievals run. LangGraph's recursion_limit is
a second, framework-level safeguard sized above the longest valid path;
hitting it is treated as an operational error.

Compilation and dependency injection
------------------------------------
Compiled ONCE per process (get_agent_graph). The request's SQLAlchemy
session is passed per call via runtime context:

    graph.invoke(state, config=..., context=AgentContext(db=db, run_id=...))

It never enters graph state and is never captured by the shared graph.
No checkpointer: every invocation starts from fresh state.

Request deadline
----------------
REQUEST_DEADLINE_SECONDS bounds wall-clock time: before every step that
does retrieval or LLM work, the adapter checks the deadline carried in
AgentContext and raises RequestDeadlineExceeded (HTTP 503) once it has
passed. Abstention (no I/O) is never blocked.
"""

import logging
import time
import uuid
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from sqlalchemy.orm import Session

from app.agents import nodes
from app.agents.state import AgentContext, AgentState, initial_state
from app.core.config import get_settings

logger = logging.getLogger(__name__)

# Supersteps on the longest valid path for R retries:
# retrieve, evaluate, R x (rewrite, retrieve, evaluate), generate,
# validate, abstain  ->  3R + 5. The limit adds headroom on top.
RECURSION_LIMIT_HEADROOM = 10


def recursion_limit_for(max_retries: int) -> int:
    return 3 * max_retries + RECURSION_LIMIT_HEADROOM


class RequestDeadlineExceeded(RuntimeError):
    """The request ran out of its wall-clock budget (operational, HTTP 503)."""


def _check_deadline(runtime: Runtime[AgentContext], step: str) -> None:
    deadline = runtime.context.deadline
    if deadline is not None and time.monotonic() >= deadline:
        logger.warning(
            "agent run_id=%s deadline_exceeded before_step=%s",
            runtime.context.run_id, step
        )
        raise RequestDeadlineExceeded(
            f"Request deadline exceeded before step '{step}'."
        )


# Adapters: LangGraph calls nodes as (state, runtime). They unpack the
# request-scoped context, enforce the request deadline, and delegate to the
# plain node functions. Nodes are looked up on the module at call time so
# tests can monkeypatch them.

def _retrieve(state: AgentState, runtime: Runtime[AgentContext]):
    _check_deadline(runtime, "retrieve")
    return nodes.retrieve_node(
        state, db=runtime.context.db, run_id=runtime.context.run_id
    )


def _evaluate(state: AgentState, runtime: Runtime[AgentContext]):
    _check_deadline(runtime, "evaluate")
    return nodes.evaluate_node(state, run_id=runtime.context.run_id)


def _rewrite(state: AgentState, runtime: Runtime[AgentContext]):
    _check_deadline(runtime, "rewrite")
    return nodes.rewrite_node(state, run_id=runtime.context.run_id)


def _generate(state: AgentState, runtime: Runtime[AgentContext]):
    _check_deadline(runtime, "generate")
    return nodes.generate_node(state, run_id=runtime.context.run_id)


def _validate(state: AgentState, runtime: Runtime[AgentContext]):
    _check_deadline(runtime, "validate")
    return nodes.validate_citations_node(state, run_id=runtime.context.run_id)


def _abstain(state: AgentState, runtime: Runtime[AgentContext]):
    return nodes.abstain_node(state, run_id=runtime.context.run_id)


def _route_after_evaluation(state: AgentState):
    return nodes.route_after_evaluation(state)


def _route_after_rewrite(state: AgentState):
    return nodes.route_after_rewrite(state)


def _route_after_validation(state: AgentState):
    return nodes.route_after_validation(state)


def build_graph():
    """Construct and compile the workflow (no checkpointer)."""
    workflow = StateGraph(AgentState, context_schema=AgentContext)

    workflow.add_node("retrieve", _retrieve)
    workflow.add_node("evaluate", _evaluate)
    workflow.add_node("rewrite", _rewrite)
    workflow.add_node("generate", _generate)
    workflow.add_node("validate", _validate)
    workflow.add_node("abstain", _abstain)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "evaluate")
    workflow.add_edge("generate", "validate")
    workflow.add_edge("abstain", END)

    # Each router returns a label; the explicit map is the complete set of
    # allowed destinations.
    workflow.add_conditional_edges(
        "evaluate",
        _route_after_evaluation,
        {"generate": "generate", "rewrite": "rewrite", "abstain": "abstain"}
    )
    workflow.add_conditional_edges(
        "rewrite",
        _route_after_rewrite,
        {"retrieve": "retrieve", "abstain": "abstain"}
    )
    workflow.add_conditional_edges(
        "validate",
        _route_after_validation,
        {"accept": END, "abstain": "abstain"}
    )

    return workflow.compile()


@lru_cache(maxsize=1)
def get_agent_graph():
    """Process-wide compiled graph (stateless; safe to share)."""
    return build_graph()


@dataclass
class AgentRun:
    """Internal result of one graph execution (never returned by the API).

    steps is filled only when tracing: one entry per executed node, in
    order, holding the node's partial state update. Offline evaluation uses
    it to recover per-attempt retrievals, evaluator decisions, and
    generated-but-rejected answers that the final state overwrites.
    """

    run_id: str
    final_state: AgentState
    latency_ms: float
    steps: List[Dict[str, Any]] = field(default_factory=list)


def execute_agentic_rag(
    question: str,
    db: Session,
    trace: bool = False
) -> AgentRun:
    """Execute the workflow once; optionally record per-node updates.

    trace=False uses graph.invoke (production path). trace=True uses
    graph.stream(stream_mode=["updates", "values"]), which runs the same
    compiled graph with the same routing, budget, deadline, and
    request-scoped context, and additionally yields each node's update.
    """
    run_id = uuid.uuid4().hex[:8]
    start = time.perf_counter()
    settings = get_settings()
    max_retries = settings.MAX_RETRIEVAL_RETRIES
    deadline = time.monotonic() + settings.REQUEST_DEADLINE_SECONDS

    logger.info(
        "agent run_id=%s started query_chars=%d max_retries=%d",
        run_id, len(question), max_retries
    )

    config = {"recursion_limit": recursion_limit_for(max_retries)}
    context = AgentContext(db=db, run_id=run_id, deadline=deadline)
    steps: List[Dict[str, Any]] = []

    try:
        if trace:
            final_state = None
            for mode, chunk in get_agent_graph().stream(
                initial_state(question),
                config=config,
                context=context,
                stream_mode=["updates", "values"]
            ):
                if mode == "updates":
                    for node, update in chunk.items():
                        steps.append({
                            "node": node,
                            "update": update or {},
                            "elapsed_ms": round(
                                (time.perf_counter() - start) * 1000, 1
                            ),
                        })
                else:
                    final_state = chunk
            if final_state is None:  # pragma: no cover - defensive
                raise RuntimeError("Graph produced no final state.")
        else:
            final_state = get_agent_graph().invoke(
                initial_state(question),
                config=config,
                context=context
            )
    except RequestDeadlineExceeded:
        # Expected operational timeout: already logged by _check_deadline;
        # no traceback needed.
        logger.warning(
            "agent run_id=%s failed reason=deadline latency_ms=%s",
            run_id, round((time.perf_counter() - start) * 1000, 1)
        )
        raise
    except Exception:
        # Includes GraphRecursionError: never expected on a valid path, so
        # it is an operational failure, not an abstention.
        logger.exception(
            "agent run_id=%s failed latency_ms=%s",
            run_id, round((time.perf_counter() - start) * 1000, 1)
        )
        raise

    latency_ms = round((time.perf_counter() - start) * 1000, 1)
    outcome = "answered" if final_state["citations_valid"] is True \
        else "abstained"

    logger.info(
        "agent run_id=%s finished outcome=%s retrievals=%d sources=%d "
        "latency_ms=%s",
        run_id, outcome, len(final_state["previous_queries"]),
        len(final_state["sources"]), latency_ms
    )

    return AgentRun(
        run_id=run_id, final_state=final_state, latency_ms=latency_ms,
        steps=steps
    )


def run_agentic_rag(question: str, db: Session) -> Dict[str, Any]:
    """Execute the agentic workflow and return the public response."""
    final_state = execute_agentic_rag(question, db).final_state

    # Only the public contract; internal fields stay inside the graph.
    return {
        "answer": final_state["answer"],
        "sources": final_state["sources"],
    }

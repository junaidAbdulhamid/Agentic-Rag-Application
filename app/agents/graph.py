"""LangGraph workflow: retrieve -> evaluate -> (generate | abstain).

    START
      │
    retrieve ── hybrid_search (semantic + keyword → RRF → rerank)
      │
    evaluate ── structured LLM judgment: is the context sufficient?
      │
      ├── sufficient=True  → generate ── existing LCEL generation chain
      └── otherwise        → abstain  ── fixed message, no LLM
      │
     END

Compilation and dependency injection
------------------------------------
The graph is compiled ONCE per process (get_agent_graph, lru_cache) and
contains no request-specific objects. The request's SQLAlchemy session is
passed on every call through LangGraph's runtime context:

    graph.invoke(state, context=AgentContext(db=db, run_id=...))

Nodes read it from `runtime.context`. The session therefore never enters
graph state and is never captured by the shared compiled graph, so
concurrent requests cannot see each other's sessions. No checkpointer is
configured: every invocation starts from a fresh state and nothing is
persisted between requests.
"""

import logging
import time
import uuid
from functools import lru_cache
from typing import Any, Dict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from sqlalchemy.orm import Session

from app.agents import nodes
from app.agents.state import AgentContext, AgentState, initial_state

logger = logging.getLogger(__name__)


# Adapters: LangGraph calls nodes as (state, runtime). They unpack the
# request-scoped context and delegate to the plain node functions. Nodes
# are looked up on the module at call time so tests can monkeypatch them.

def _retrieve(state: AgentState, runtime: Runtime[AgentContext]):
    return nodes.retrieve_node(
        state, db=runtime.context.db, run_id=runtime.context.run_id
    )


def _evaluate(state: AgentState, runtime: Runtime[AgentContext]):
    return nodes.evaluate_node(state, run_id=runtime.context.run_id)


def _generate(state: AgentState, runtime: Runtime[AgentContext]):
    return nodes.generate_node(state, run_id=runtime.context.run_id)


def _abstain(state: AgentState, runtime: Runtime[AgentContext]):
    return nodes.abstain_node(state, run_id=runtime.context.run_id)


def _route(state: AgentState):
    return nodes.route_after_evaluation(state)


def build_graph():
    """Construct and compile the workflow (no checkpointer)."""
    workflow = StateGraph(AgentState, context_schema=AgentContext)

    workflow.add_node("retrieve", _retrieve)
    workflow.add_node("evaluate", _evaluate)
    workflow.add_node("generate", _generate)
    workflow.add_node("abstain", _abstain)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "evaluate")

    # The router returns a label; the explicit map is the complete set of
    # allowed destinations.
    workflow.add_conditional_edges(
        "evaluate",
        _route,
        {"generate": "generate", "abstain": "abstain"}
    )

    workflow.add_edge("generate", END)
    workflow.add_edge("abstain", END)

    return workflow.compile()


@lru_cache(maxsize=1)
def get_agent_graph():
    """Process-wide compiled graph (stateless; safe to share)."""
    return build_graph()


def run_agentic_rag(question: str, db: Session) -> Dict[str, Any]:
    """Execute the agentic workflow and return the public response."""
    run_id = uuid.uuid4().hex[:8]
    start = time.perf_counter()

    logger.info(
        "agent run_id=%s started query_chars=%d", run_id, len(question)
    )

    try:
        final_state = get_agent_graph().invoke(
            initial_state(question),
            context=AgentContext(db=db, run_id=run_id)
        )
    except Exception:
        logger.exception(
            "agent run_id=%s failed latency_ms=%s",
            run_id, round((time.perf_counter() - start) * 1000, 1)
        )
        raise

    outcome = "generated" if final_state["context_sufficient"] is True \
        else "abstained"

    logger.info(
        "agent run_id=%s finished outcome=%s sources=%d latency_ms=%s",
        run_id, outcome, len(final_state["sources"]),
        round((time.perf_counter() - start) * 1000, 1)
    )

    # Only the public contract; internal fields (evaluation_reason,
    # retrieved_documents) stay inside the graph.
    return {
        "answer": final_state["answer"],
        "sources": final_state["sources"],
    }

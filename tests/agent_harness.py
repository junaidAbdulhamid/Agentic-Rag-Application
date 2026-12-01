"""Test harness that runs the REAL compiled LangGraph workflow.

Only the external calls made inside nodes are faked: hybrid_search, the
evaluator chain, the query rewriter, generate_answer, and the grounding
check. Graph wiring, routing, state merging, the retry budget, and
runtime-context injection are all real.

Every node execution is recorded in `trace`, every external call in
`calls`, so tests can assert exact paths and call budgets.
"""

from types import SimpleNamespace

from app.agents import graph as agent_graph
from app.agents import nodes
from app.agents.citation_validator import CitationEvaluation
from app.agents.nodes import ContextEvaluation
from app.agents.state import AgentContext, initial_state

NODE_FUNCTIONS = {
    "retrieve": "retrieve_node",
    "evaluate": "evaluate_node",
    "rewrite": "rewrite_node",
    "generate": "generate_node",
    "validate": "validate_citations_node",
    "abstain": "abstain_node",
}


def doc(chunk_id, content=None):
    return {"chunk_id": chunk_id, "document_id": 1, "filename": "f.pdf",
            "content": content or f"content {chunk_id}",
            "page_number": chunk_id, "similarity": 0.8, "keyword_score": None,
            "rrf_score": 0.02, "rerank_score": 5.0}


class Harness:

    def __init__(self, monkeypatch, *, documents=None, sufficient=(True,),
                 rewrites=None, answer="Grounded answer [Source 1].",
                 grounding=None, max_retries=2, same_documents=False,
                 deadline_seconds=120.0):
        self.trace = []
        self.calls = {"retrieve": [], "evaluate": [], "rewrite": [],
                      "generate": [], "grounding": []}
        self.dbs_seen = []
        self.documents = [doc(1), doc(2)] if documents is None else documents
        # Evaluator decisions per call; the last value repeats.
        self.sufficient = list(sufficient)
        self.rewrites = rewrites  # None -> distinct "rewrite N" queries
        self.answer = answer
        self.grounding = grounding or CitationEvaluation(
            valid=True, unsupported_claims=[])
        self.max_retries = max_retries
        # By default each retry returns different chunks (realistic
        # recovery). same_documents=True returns identical chunks.
        self.same_documents = same_documents
        self.deadline_seconds = deadline_seconds
        self._install(monkeypatch)

    def documents_for_attempt(self, attempt):
        if self.same_documents or attempt == 1:
            return self.documents
        return [dict(d, chunk_id=d["chunk_id"] + 1000 * (attempt - 1))
                for d in self.documents]

    # -- fakes -------------------------------------------------------------

    def _install(self, monkeypatch):
        h = self
        budget = SimpleNamespace(MAX_RETRIEVAL_RETRIES=self.max_retries,
                                 REQUEST_DEADLINE_SECONDS=self.deadline_seconds)
        monkeypatch.setattr(nodes, "get_settings", lambda: budget)
        monkeypatch.setattr(agent_graph, "get_settings", lambda: budget)

        def fake_hybrid_search(query, db):
            h.calls["retrieve"].append(query)
            h.dbs_seen.append(db)
            return h.documents_for_attempt(len(h.calls["retrieve"]))

        class FakeEvaluationChain:
            def invoke(self, inputs):
                h.calls["evaluate"].append(inputs)
                index = min(len(h.calls["evaluate"]), len(h.sufficient)) - 1
                return {"raw": None, "parsing_error": None,
                        "parsed": ContextEvaluation(
                            sufficient=h.sufficient[index],
                            reason=f"reason {len(h.calls['evaluate'])}")}

        def fake_rewrite_query(question, search_query, evaluation_reason,
                               previous_queries):
            h.calls["rewrite"].append({
                "question": question, "search_query": search_query,
                "evaluation_reason": evaluation_reason,
                "previous_queries": list(previous_queries)})
            n = len(h.calls["rewrite"])
            if h.rewrites is None:
                return f"rewrite {n}"
            return h.rewrites[n - 1]

        def fake_generate_answer(question, context):
            h.calls["generate"].append({"question": question,
                                        "context": context})
            return h.answer

        def fake_validate_grounding(question, answer, context):
            h.calls["grounding"].append({"question": question,
                                         "answer": answer})
            return h.grounding

        monkeypatch.setattr(nodes, "hybrid_search", fake_hybrid_search)
        monkeypatch.setattr(nodes, "get_evaluation_chain",
                            lambda: FakeEvaluationChain())
        monkeypatch.setattr(nodes, "rewrite_query", fake_rewrite_query)
        monkeypatch.setattr(nodes, "generate_answer", fake_generate_answer)
        monkeypatch.setattr(nodes, "validate_grounding",
                            fake_validate_grounding)

        # Record node execution order (graph adapters look nodes up on the
        # module at call time).
        for name, attr in NODE_FUNCTIONS.items():
            original = getattr(nodes, attr)

            def traced(*args, _name=name, _original=original, **kwargs):
                h.trace.append(_name)
                return _original(*args, **kwargs)

            monkeypatch.setattr(nodes, attr, traced)

    # -- helpers -----------------------------------------------------------

    def invoke(self, question="q", db="db"):
        """Invoke the compiled graph directly; returns the FULL final state."""
        return agent_graph.get_agent_graph().invoke(
            initial_state(question),
            config={"recursion_limit":
                    agent_graph.recursion_limit_for(self.max_retries)},
            context=AgentContext(db=db, run_id="test"),
        )

    @property
    def llm_calls(self):
        return (len(self.calls["evaluate"]) + len(self.calls["rewrite"])
                + len(self.calls["generate"]) + len(self.calls["grounding"]))

"""Shared fakes for evaluation tests (no OpenAI, no database)."""

from contextlib import contextmanager
from pathlib import Path

from app.evaluation.datasets import load_dataset, load_document_pages
from app.evaluation.judges import JudgeSuite
from app.evaluation.schemas import (
    EvaluationOutput,
    RetrievalAttempt,
    RetrievedChunk,
    UsageStats,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "eval_data" / "golden_dataset.json"

# Evaluation-DB documents.id assigned to each corpus doc in fakes.
DOC_NUMBERS = {"kestrel_manual": 1, "fleet_runbook": 2, "firmware_notes": 3,
               "layout_guide": 4}


def loaded():
    return load_dataset(DATASET)


def page_text(doc_id, page):
    data = loaded()
    doc = data.dataset.document(doc_id)
    pages = {p["page_number"]: p["content"]
             for p in load_document_pages(data.document_path(doc))}
    return pages[page]


def chunk(chunk_id, doc_id="kestrel_manual", page=1, content=None, rank=1):
    return RetrievedChunk(
        rank=rank, chunk_id=chunk_id, document_id=DOC_NUMBERS[doc_id],
        filename=f"{doc_id}.txt", page_number=page,
        content=content if content is not None else page_text(doc_id, page))


def raw_doc(chunk_id, doc_id="kestrel_manual", page=1, content=None):
    """Dict in the shape hybrid_search/retrieve_documents return."""
    return {"chunk_id": chunk_id, "document_id": DOC_NUMBERS[doc_id],
            "filename": f"{doc_id}.txt", "page_number": page,
            "content": content if content is not None else page_text(doc_id, page),
            "similarity": 0.5, "keyword_score": None, "rrf_score": 0.01,
            "rerank_score": 1.0}


def output(system="hybrid", qid="q", answer="Answer [Source 1].",
           abstained=False, chunks=None, error=None, latency=100.0,
           llm_calls=1, tokens=(10, 5), **extra):
    chunks = [chunk(1)] if chunks is None else chunks
    usage = UsageStats(
        llm_calls=llm_calls,
        input_tokens=None if tokens is None else tokens[0],
        output_tokens=None if tokens is None else tokens[1],
        usage_complete=tokens is not None,
        by_model={} if tokens is None else {
            "gpt-4.1-mini-2025-04-14": {"calls": llm_calls,
                                        "input_tokens": tokens[0],
                                        "output_tokens": tokens[1]}},
        embedding_calls=1)
    out = EvaluationOutput(
        system=system, question_id=qid, answer=answer, abstained=abstained,
        attempts=[RetrievalAttempt(attempt=1, query="q", documents=chunks)],
        latency_ms=latency, usage=usage, error=error, **extra)
    return out


class FakeJudgeChain:
    """Returns include_raw-style results; `result` may be a callable."""

    def __init__(self, schema, result):
        self.schema, self.result, self.inputs = schema, result, []

    def invoke(self, inputs):
        self.inputs.append(inputs)
        value = self.result(self.schema, inputs) if callable(self.result) \
            else self.result
        if isinstance(value, Exception):
            raise value
        return value


def good_judgment(schema, inputs):
    fields = {"explanation": "fine"}
    if "grounding_score" in schema.model_fields:
        fields.update(grounding_score=5, completeness_score=4)
    else:
        fields["score"] = 5
    if "unsupported_claims" in schema.model_fields:
        fields["unsupported_claims"] = []
    return {"raw": None, "parsing_error": None, "parsed": schema(**fields)}


def fake_suite(result=good_judgment):
    chains = {}

    def factory(model, schema, prompt):
        chains[schema.__name__] = FakeJudgeChain(schema, result)
        return chains[schema.__name__]

    suite = JudgeSuite("fake-judge", chain_factory=factory)
    suite.chains = chains
    return suite


class SessionFactory:
    """Counts sessions; each `with factory() as db` yields a new object."""

    def __init__(self):
        self.opened, self.closed, self.sessions = 0, 0, []

    def __call__(self):
        factory = self

        @contextmanager
        def session():
            factory.opened += 1
            db = object()
            factory.sessions.append(db)
            try:
                yield db
            finally:
                factory.closed += 1
        return session()

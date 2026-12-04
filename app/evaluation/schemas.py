"""Validated data contracts for offline evaluation.

Two groups of models live here:

1. The golden dataset (what we evaluate against): GoldenDataset,
   GoldenExample, EvidenceSpan, CorpusDocument.
2. The standardized system output (what each architecture produced):
   EvaluationOutput and its parts. Every adapter returns this same shape,
   so metric code never needs to know which architecture ran.

Evidence is annotated as text spans (doc_id + page + verbatim quote), not
database chunk ids. A span stays valid when the evaluation database is
rebuilt (chunk ids change) and can be re-checked when the chunking
configuration changes (see datasets.resolve_evidence_chunks).
"""

import hashlib
import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Slice = Literal[
    "direct", "paraphrase", "multi_hop", "technical_keyword", "no_answer",
    "adversarial",
]
SLICES = (
    "direct", "paraphrase", "multi_hop", "technical_keyword", "no_answer",
    "adversarial",
)

SystemName = Literal["vector", "hybrid", "agentic"]
SYSTEMS = ("vector", "hybrid", "agentic")

_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

# Evidence quotes shorter than this match too many chunks by accident.
MIN_EVIDENCE_CHARS = 12


def normalize_text(text: str) -> str:
    """Whitespace-insensitive comparison form (case is preserved)."""
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Golden dataset
# ---------------------------------------------------------------------------

class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CorpusDocument(_Strict):
    doc_id: str
    # Path relative to the dataset file's directory.
    path: str
    # SHA-256 of the file bytes; pins the exact text the evidence refers to.
    sha256: str
    title: Optional[str] = None

    @field_validator("doc_id")
    @classmethod
    def _doc_id(cls, value: str) -> str:
        if not _ID_PATTERN.match(value):
            raise ValueError(f"invalid doc_id {value!r}")
        return value

    @field_validator("sha256")
    @classmethod
    def _sha(cls, value: str) -> str:
        if not _SHA256_PATTERN.match(value):
            raise ValueError("sha256 must be 64 lowercase hex characters")
        return value


class CorpusManifest(_Strict):
    corpus_version: str = Field(min_length=1)
    documents: List[CorpusDocument] = Field(min_length=1)


class EvidenceSpan(_Strict):
    doc_id: str
    page: int = Field(ge=1)
    # Verbatim quote from that page (whitespace-insensitive).
    text: str

    @field_validator("text")
    @classmethod
    def _text(cls, value: str) -> str:
        if len(normalize_text(value)) < MIN_EVIDENCE_CHARS:
            raise ValueError(
                f"evidence text must have at least {MIN_EVIDENCE_CHARS} "
                "non-whitespace-collapsed characters"
            )
        return value

    @property
    def evidence_id(self) -> str:
        """Stable id: document, page, and a hash of the normalized quote."""
        digest = hashlib.sha256(
            normalize_text(self.text).encode("utf-8")
        ).hexdigest()[:12]
        return f"{self.doc_id}:p{self.page}:{digest}"


class GoldenExample(_Strict):
    id: str
    question: str = Field(min_length=1, max_length=2000)
    slice: Slice
    answerable: bool
    # Reference answer; None exactly when the question is unanswerable.
    expected_answer: Optional[str] = None
    evidence: List[EvidenceSpan] = Field(default_factory=list)
    # "reviewed" examples were checked by a person against the corpus.
    review_status: Literal["draft", "reviewed"] = "draft"
    notes: Optional[str] = None

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        if not _ID_PATTERN.match(value):
            raise ValueError(f"invalid example id {value!r}")
        return value

    @field_validator("question")
    @classmethod
    def _question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value

    @model_validator(mode="after")
    def _answerability(self) -> "GoldenExample":
        if self.answerable:
            if not (self.expected_answer and self.expected_answer.strip()):
                raise ValueError(
                    f"{self.id}: answerable examples need expected_answer"
                )
            if not self.evidence:
                raise ValueError(
                    f"{self.id}: answerable examples need at least one "
                    "evidence span"
                )
        else:
            if self.expected_answer is not None:
                raise ValueError(
                    f"{self.id}: unanswerable examples must have "
                    "expected_answer = null"
                )
            if self.evidence:
                raise ValueError(
                    f"{self.id}: unanswerable examples must not cite evidence"
                )
        if self.slice == "no_answer" and self.answerable:
            raise ValueError(f"{self.id}: slice no_answer must be unanswerable")
        ids = [span.evidence_id for span in self.evidence]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{self.id}: duplicate evidence spans")
        return self

    @property
    def relevant_evidence_ids(self) -> List[str]:
        return [span.evidence_id for span in self.evidence]


class GoldenDataset(_Strict):
    dataset_version: str = Field(min_length=1)
    description: Optional[str] = None
    corpus: CorpusManifest
    examples: List[GoldenExample] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistency(self) -> "GoldenDataset":
        doc_ids = [doc.doc_id for doc in self.corpus.documents]
        if len(doc_ids) != len(set(doc_ids)):
            raise ValueError("duplicate doc_id in corpus")
        hashes = [doc.sha256 for doc in self.corpus.documents]
        if len(hashes) != len(set(hashes)):
            raise ValueError("two corpus documents have identical bytes")

        ids = [example.id for example in self.examples]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate example ids: {duplicates}")

        known = set(doc_ids)
        for example in self.examples:
            for span in example.evidence:
                if span.doc_id not in known:
                    raise ValueError(
                        f"{example.id}: evidence references unknown doc_id "
                        f"{span.doc_id!r}"
                    )
        return self

    def document(self, doc_id: str) -> CorpusDocument:
        for doc in self.corpus.documents:
            if doc.doc_id == doc_id:
                return doc
        raise KeyError(doc_id)


# ---------------------------------------------------------------------------
# Standardized system output
# ---------------------------------------------------------------------------

class RetrievedChunk(BaseModel):
    rank: int                       # 1-based position in the returned list
    chunk_id: int
    document_id: Optional[int] = None
    filename: Optional[str] = None
    page_number: Optional[int] = None
    # Kept in memory for evidence matching and judges; dropped when
    # results are persisted (see EvaluationOutput.persisted()).
    content: str = ""
    similarity: Optional[float] = None
    keyword_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None


class RetrievalAttempt(BaseModel):
    attempt: int                    # 1-based
    query: str
    documents: List[RetrievedChunk] = Field(default_factory=list)
    # Agentic only: the retry returned exactly the previous chunk set.
    unchanged: bool = False


class ContextDecision(BaseModel):
    attempt: int
    sufficient: bool
    reason: Optional[str] = None
    # True when the node decided without an LLM call (no documents, or
    # documents unchanged since the last insufficient verdict).
    llm_skipped: bool = False


class CitationOutcome(BaseModel):
    """The agent's own citation validation (agentic only)."""

    # Whether a non-sentinel answer reached validation.
    checked: bool
    valid: Optional[bool] = None
    # Which check rejected the answer, if any.
    failed_stage: Optional[Literal["structural", "semantic"]] = None
    errors: List[str] = Field(default_factory=list)
    generation_abstained: bool = False


class UsageStats(BaseModel):
    """System-side model usage for one execution (judges are separate).

    llm_calls is the application-level count of chat model invocations.
    Token fields are None ("unknown") unless provider usage metadata was
    observed for every one of those calls; they are never filled with 0.
    """

    llm_calls: int = 0
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    usage_complete: bool = False
    by_model: Dict[str, Dict[str, int]] = Field(default_factory=dict)
    # One query embedding per retrieval attempt; provider usage for
    # embeddings is not reported through LangChain, so tokens are unknown.
    embedding_calls: int = 0
    embedding_tokens: Optional[int] = None


class ErrorInfo(BaseModel):
    type: str
    message: str


class EvaluationOutput(BaseModel):
    system: str
    question_id: str
    answer: str = ""
    abstained: bool = False
    abstention_reason: Optional[str] = None
    attempts: List[RetrievalAttempt] = Field(default_factory=list)
    # Exactly what the public API would return as sources.
    returned_sources: List[Dict[str, Any]] = Field(default_factory=list)
    # source_ids cited in the final answer (subset of returned/candidate).
    cited_source_ids: List[int] = Field(default_factory=list)
    retry_count: int = 0
    context_decisions: List[ContextDecision] = Field(default_factory=list)
    citation: Optional[CitationOutcome] = None
    # Internal: the generator's raw answer before validation/abstention
    # handling. Differs from `answer` when the agent rejected it. Never
    # exposed through the public API.
    generated_answer: Optional[str] = None
    latency_ms: Optional[float] = None
    usage: UsageStats = Field(default_factory=UsageStats)
    error: Optional[ErrorInfo] = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def search_queries(self) -> List[str]:
        return [attempt.query for attempt in self.attempts]

    @property
    def retrieval_attempts(self) -> int:
        return len(self.attempts)

    @property
    def initial_documents(self) -> List[RetrievedChunk]:
        return self.attempts[0].documents if self.attempts else []

    @property
    def final_documents(self) -> List[RetrievedChunk]:
        """The context the generator saw (latest attempt)."""
        return self.attempts[-1].documents if self.attempts else []

    def persisted(self) -> Dict[str, Any]:
        """JSON-safe form for results.jsonl: chunk text is omitted."""
        data = self.model_dump(mode="json", exclude={"attempts"})
        data["search_queries"] = self.search_queries
        data["retrieval_attempts"] = self.retrieval_attempts
        data["attempts"] = [
            {
                "attempt": attempt.attempt,
                "query": attempt.query,
                "unchanged": attempt.unchanged,
                "documents": [
                    chunk.model_dump(mode="json", exclude={"content"})
                    for chunk in attempt.documents
                ],
            }
            for attempt in self.attempts
        ]
        return data

"""Deterministic retrieval metrics over annotated evidence spans.

Granularity (identical for all architectures)
---------------------------------------------
- Relevant units are the example's evidence spans (EvidenceSpan ids).
- A retrieved chunk "covers" a span when it belongs to the span's document
  and its whitespace-normalized text contains the span's quote.
- The ranked list is the chunk list the system passed to generation,
  de-duplicated by chunk_id (first occurrence kept).

Definitions (k >= 1; `ranked` = de-duplicated list, `R` = relevant spans)
-------------------------------------------------------------------------
precision@k   |{i < k : ranked[i] covers some span in R}| / k
              Denominator is k even when fewer than k chunks were
              returned: unused slots count as non-relevant (a system that
              returns less evidence is not rewarded for it).
recall@k      |spans in R covered by ranked[:k]| / |R|
hit@k         1 if recall@k > 0 else 0
RR            1 / (1-based rank of the first covering chunk); 0 if none
MRR           mean RR over questions where RR is defined

Undefined cases
---------------
Every metric is None (undefined, excluded from means and reported as
"not applicable") when R is empty, i.e. for unanswerable questions. In
particular recall on an unanswerable question is never counted as 0.
Empty retrieval with non-empty R is defined: all metrics are 0.
"""

from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

from app.evaluation.schemas import (
    EvidenceSpan,
    GoldenExample,
    RetrievedChunk,
    normalize_text,
)

DEFAULT_KS = (1, 3, 5)

Ranked = Sequence[FrozenSet[str]]


def _check_k(k: int) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")


def dedupe_ranked(items: Sequence[Tuple[int, FrozenSet[str]]]) -> List[FrozenSet[str]]:
    """[(chunk_id, covered_ids)] -> covered sets, first occurrence kept."""
    seen: Set[int] = set()
    ranked: List[FrozenSet[str]] = []
    for chunk_id, covered in items:
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        ranked.append(frozenset(covered))
    return ranked


def precision_at_k(ranked: Ranked, relevant: Set[str], k: int) -> Optional[float]:
    _check_k(k)
    if not relevant:
        return None
    hits = sum(1 for covered in ranked[:k] if covered & relevant)
    return hits / k


def recall_at_k(ranked: Ranked, relevant: Set[str], k: int) -> Optional[float]:
    _check_k(k)
    if not relevant:
        return None
    found: Set[str] = set()
    for covered in ranked[:k]:
        found |= covered & relevant
    return len(found) / len(relevant)


def hit_rate_at_k(ranked: Ranked, relevant: Set[str], k: int) -> Optional[float]:
    recall = recall_at_k(ranked, relevant, k)
    if recall is None:
        return None
    return 1.0 if recall > 0 else 0.0


def reciprocal_rank(ranked: Ranked, relevant: Set[str]) -> Optional[float]:
    if not relevant:
        return None
    for index, covered in enumerate(ranked, start=1):
        if covered & relevant:
            return 1.0 / index
    return 0.0


def mean_reciprocal_rank(values: Sequence[Optional[float]]) -> Optional[float]:
    defined = [v for v in values if v is not None]
    return sum(defined) / len(defined) if defined else None


# ---------------------------------------------------------------------------
# Evidence matching
# ---------------------------------------------------------------------------

class EvidenceIndex:
    """Maps retrieved chunks to the evidence spans they cover.

    document_ids: evaluation-DB documents.id -> dataset doc_id. Chunks
    from unknown documents cover nothing.
    """

    def __init__(self, document_ids: Mapping[int, str]):
        self._doc_ids = dict(document_ids)

    def covered(self, chunk: RetrievedChunk,
                spans: Sequence[EvidenceSpan]) -> FrozenSet[str]:
        doc_id = self._doc_ids.get(chunk.document_id)  # type: ignore[arg-type]
        if doc_id is None:
            return frozenset()
        text = normalize_text(chunk.content)
        return frozenset(
            span.evidence_id for span in spans
            if span.doc_id == doc_id and normalize_text(span.text) in text
        )

    def ranked(self, chunks: Sequence[RetrievedChunk],
               spans: Sequence[EvidenceSpan]) -> List[FrozenSet[str]]:
        return dedupe_ranked([
            (chunk.chunk_id, self.covered(chunk, spans)) for chunk in chunks
        ])


def retrieval_metrics(ranked: Ranked, relevant: Set[str],
                      ks: Sequence[int] = DEFAULT_KS) -> Dict[str, Optional[float]]:
    metrics: Dict[str, Optional[float]] = {}
    for k in ks:
        metrics[f"precision@{k}"] = precision_at_k(ranked, relevant, k)
        metrics[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
        metrics[f"hit@{k}"] = hit_rate_at_k(ranked, relevant, k)
    metrics["rr"] = reciprocal_rank(ranked, relevant)
    return metrics


def evaluate_retrieval(example: GoldenExample, chunks: Sequence[RetrievedChunk],
                       index: EvidenceIndex,
                       ks: Sequence[int] = DEFAULT_KS) -> Dict[str, object]:
    ranked = index.ranked(chunks, example.evidence)
    relevant = set(example.relevant_evidence_ids)
    covered = sorted(set().union(*ranked) & relevant) if ranked else []
    return {
        "metrics": retrieval_metrics(ranked, relevant, ks),
        "retrieved": len(ranked),
        "covered_evidence": covered,
        # 1-based ranks of chunks covering any relevant span.
        "relevant_ranks": [i for i, c in enumerate(ranked, start=1)
                           if c & relevant],
    }

"""Dataset validation, retrieval/agent/answer metrics, and aggregation.

Pure functions only: no OpenAI, no database.
"""

import copy
import json

import pytest

from app.evaluation import agent_eval, reporting
from app.evaluation.datasets import (
    DatasetValidationError,
    load_dataset,
    resolve_evidence_chunks,
    select_examples,
    verify_corpus,
)
from app.evaluation.retrieval_eval import (
    EvidenceIndex,
    dedupe_ranked,
    evaluate_retrieval,
    hit_rate_at_k,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.evaluation.runner import evaluate_unit
from app.evaluation.schemas import EvidenceSpan, GoldenDataset, GoldenExample
from app.evaluation.stats import bootstrap_mean_ci, latency_summary, percentile, rate
from tests.eval_fakes import DATASET, DOC_NUMBERS, chunk, fake_suite, loaded, output

# ===========================================================================
# Dataset validation
# ===========================================================================


def raw_dataset():
    return json.loads(DATASET.read_text())


def write(tmp_path, data, docs=True):
    """Write a dataset next to copies of the corpus files."""
    if docs:
        (tmp_path / "documents").mkdir(exist_ok=True)
        for doc in data["corpus"]["documents"]:
            source = DATASET.parent / doc["path"]
            target = tmp_path / doc["path"]
            if not target.exists():
                target.write_bytes(source.read_bytes())
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(data))
    return path


def test_seed_dataset_is_fully_valid():
    data = loaded()
    verify_corpus(data)
    resolved = resolve_evidence_chunks(data)
    assert len(data.dataset.examples) == 20
    assert all(hits for hits in resolved.values())
    assert {e.slice for e in data.dataset.examples} == {
        "direct", "paraphrase", "multi_hop", "technical_keyword",
        "no_answer", "adversarial"}


def _example(**overrides):
    base = {"id": "x-1", "question": "Q?", "slice": "direct",
            "answerable": True, "expected_answer": "A",
            "evidence": [{"doc_id": "kestrel_manual", "page": 1,
                          "text": "rated payload of 1,150 kg"}]}
    base.update(overrides)
    return base


@pytest.mark.parametrize("overrides,message", [
    ({"expected_answer": None}, "need expected_answer"),
    ({"evidence": []}, "at least one evidence"),
    ({"answerable": False}, "expected_answer = null"),
    ({"answerable": False, "expected_answer": None}, "must not cite evidence"),
    ({"slice": "no_answer"}, "must be unanswerable"),
    ({"slice": "unknown"}, "slice"),
    ({"id": "Bad Id"}, "invalid example id"),
    ({"question": "   "}, "blank"),
    ({"evidence": [{"doc_id": "kestrel_manual", "page": 1, "text": "short"}]},
     "at least"),
    ({"evidence": [{"doc_id": "kestrel_manual", "page": 0,
                    "text": "rated payload of 1,150 kg"}]}, "page"),
    ({"evidence": [{"doc_id": "kestrel_manual", "page": 1,
                    "text": "rated payload of 1,150 kg"}] * 2}, "duplicate"),
])
def test_example_validation_rules(overrides, message):
    with pytest.raises(ValueError, match=message):
        GoldenExample.model_validate(_example(**overrides))


def test_valid_unanswerable_example():
    example = GoldenExample.model_validate(_example(
        answerable=False, expected_answer=None, evidence=[],
        slice="no_answer"))
    assert example.relevant_evidence_ids == []


def test_dataset_level_rules(tmp_path):
    data = raw_dataset()
    data["examples"].append(copy.deepcopy(data["examples"][0]))
    with pytest.raises(DatasetValidationError, match="duplicate example ids"):
        load_dataset(write(tmp_path, data, docs=False))

    data = raw_dataset()
    data["examples"][0]["evidence"][0]["doc_id"] = "missing_doc"
    with pytest.raises(DatasetValidationError, match="unknown doc_id"):
        load_dataset(write(tmp_path, data, docs=False))

    data = raw_dataset()
    data["examples"][0]["unexpected"] = 1
    with pytest.raises(DatasetValidationError):
        load_dataset(write(tmp_path, data, docs=False))


def test_invalid_json_is_a_validation_error(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json")
    with pytest.raises(DatasetValidationError, match="invalid JSON"):
        load_dataset(path)


def test_quote_must_appear_on_stated_page(tmp_path):
    data = raw_dataset()
    data["examples"][0]["evidence"][0]["page"] = 2   # quote is on page 1
    with pytest.raises(DatasetValidationError, match="not found on"):
        verify_corpus(load_dataset(write(tmp_path, data)))

    data = raw_dataset()
    data["examples"][0]["evidence"][0]["page"] = 9
    with pytest.raises(DatasetValidationError, match="has no page 9"):
        verify_corpus(load_dataset(write(tmp_path, data)))


def test_changed_corpus_file_is_detected(tmp_path):
    path = write(tmp_path, raw_dataset())
    target = tmp_path / "documents" / "kestrel_k200_manual.txt"
    target.write_text(target.read_text() + "\nedited")
    with pytest.raises(DatasetValidationError, match="sha256 mismatch"):
        verify_corpus(load_dataset(path))


def test_missing_corpus_file_is_detected(tmp_path):
    data = raw_dataset()
    path = write(tmp_path, data)
    (tmp_path / "documents" / "firmware_release_notes.txt").unlink()
    with pytest.raises(DatasetValidationError, match="file not found"):
        verify_corpus(load_dataset(path))


def test_evidence_split_across_chunks_is_reported():
    def tiny_chunker(pages):     # 40-char chunks without overlap
        chunks = []
        for page in pages:
            text = page["content"]
            for i in range(0, len(text), 40):
                chunks.append({"content": text[i:i + 40],
                               "page_number": page["page_number"],
                               "chunk_index": len(chunks)})
        return chunks

    with pytest.raises(DatasetValidationError,
                       match="not contained in any single chunk"):
        resolve_evidence_chunks(loaded(), chunker=tiny_chunker)


def test_evidence_id_is_whitespace_insensitive_and_stable():
    a = EvidenceSpan(doc_id="d", page=1, text="rated  payload\nof 1,150 kg")
    b = EvidenceSpan(doc_id="d", page=1, text="rated payload of 1,150 kg")
    c = EvidenceSpan(doc_id="d", page=2, text="rated payload of 1,150 kg")
    assert a.evidence_id == b.evidence_id != c.evidence_id
    assert a.evidence_id.startswith("d:p1:")


def test_select_examples_filters_and_limits():
    dataset = loaded().dataset
    assert [e.id for e in select_examples(dataset, ["no_answer"])] == [
        "noanswer-001", "noanswer-002", "noanswer-003"]
    assert len(select_examples(dataset, limit=4)) == 4
    with pytest.raises(ValueError):
        select_examples(dataset, limit=0)

    drafts = dataset.model_copy(update={"examples": [
        e.model_copy(update={"review_status": "draft"})
        for e in dataset.examples]})
    assert select_examples(drafts) == []
    assert len(select_examples(drafts, include_drafts=True)) == 20


# ===========================================================================
# Retrieval metrics
# ===========================================================================

A, B, C = "a", "b", "c"


def ranked(*sets):
    return [frozenset(s) for s in sets]


def test_metric_formulas():
    r = ranked({A}, set(), {B}, set(), set())
    relevant = {A, B, C}
    assert precision_at_k(r, relevant, 1) == 1.0
    assert precision_at_k(r, relevant, 3) == pytest.approx(2 / 3)
    assert recall_at_k(r, relevant, 1) == pytest.approx(1 / 3)
    assert recall_at_k(r, relevant, 5) == pytest.approx(2 / 3)
    assert hit_rate_at_k(r, relevant, 1) == 1.0
    assert reciprocal_rank(r, relevant) == 1.0
    assert reciprocal_rank(ranked(set(), set(), {C}), relevant) == pytest.approx(1 / 3)


def test_one_chunk_covering_several_spans():
    r = ranked({A, B})
    assert recall_at_k(r, {A, B}, 1) == 1.0
    assert precision_at_k(r, {A, B}, 1) == 1.0


def test_fewer_than_k_results_use_k_as_denominator():
    r = ranked({A})
    assert precision_at_k(r, {A}, 5) == pytest.approx(1 / 5)
    assert recall_at_k(r, {A}, 5) == 1.0


def test_empty_retrieval_is_zero_not_undefined():
    assert precision_at_k([], {A}, 3) == 0.0
    assert recall_at_k([], {A}, 3) == 0.0
    assert hit_rate_at_k([], {A}, 3) == 0.0
    assert reciprocal_rank([], {A}) == 0.0


def test_no_relevant_evidence_is_undefined_not_zero():
    r = ranked({A})
    for value in (precision_at_k(r, set(), 1), recall_at_k(r, set(), 1),
                  hit_rate_at_k(r, set(), 1), reciprocal_rank(r, set())):
        assert value is None


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        precision_at_k(ranked({A}), {A}, k)


def test_duplicate_chunks_are_counted_once():
    items = [(1, frozenset({A})), (1, frozenset({A})), (2, frozenset())]
    r = dedupe_ranked(items)
    assert len(r) == 2
    assert precision_at_k(r, {A}, 2) == 0.5   # not 2/2


def test_mrr_ignores_undefined():
    assert mean_reciprocal_rank([1.0, 0.5, None]) == pytest.approx(0.75)
    assert mean_reciprocal_rank([None]) is None


def test_evidence_index_matching():
    example = loaded().dataset.examples[0]          # direct-001, manual p1
    index = EvidenceIndex({v: k for k, v in DOC_NUMBERS.items()})
    relevant = chunk(1)
    assert index.covered(relevant, example.evidence) == frozenset(
        example.relevant_evidence_ids)
    # Same text but a different document covers nothing.
    other_doc = relevant.model_copy(update={"document_id": 2})
    assert index.covered(other_doc, example.evidence) == frozenset()
    # Unknown (non-corpus) document covers nothing.
    foreign = relevant.model_copy(update={"document_id": 999})
    assert index.covered(foreign, example.evidence) == frozenset()
    # Whitespace differences in chunk text do not matter.
    reflowed = relevant.model_copy(update={
        "content": relevant.content.replace(" ", "\n  ")})
    assert index.covered(reflowed, example.evidence)


def test_evaluate_retrieval_end_to_end():
    example = loaded().dataset.examples[0]
    index = EvidenceIndex({v: k for k, v in DOC_NUMBERS.items()})
    chunks = [chunk(9, "fleet_runbook", 1, rank=1), chunk(1, rank=2),
              chunk(1, rank=3)]
    result = evaluate_retrieval(example, chunks, index)
    assert result["retrieved"] == 2                  # duplicate removed
    assert result["relevant_ranks"] == [2]
    assert result["metrics"]["rr"] == 0.5
    assert result["metrics"]["precision@1"] == 0.0
    assert result["metrics"]["recall@3"] == 1.0
    assert result["metrics"]["precision@5"] == pytest.approx(1 / 5)


# ===========================================================================
# Stats
# ===========================================================================

def test_percentiles_match_linear_interpolation():
    data = [10, 20, 30, 40, 50]
    assert percentile(data, 50) == 30
    assert percentile(data, 95) == pytest.approx(48.0)
    assert percentile([7], 95) == 7
    assert percentile([], 50) is None
    with pytest.raises(ValueError):
        percentile(data, 101)


def test_latency_summary_ignores_unknown():
    summary = latency_summary([100.0, None, 300.0])
    assert summary["n"] == 2
    assert summary["p50_ms"] == 200.0
    assert summary["mean_ms"] == 200.0


def test_bootstrap_is_deterministic_and_brackets_mean():
    diffs = [0.1, 0.2, 0.0, 0.3, 0.1, 0.2, 0.15, 0.05, 0.25, 0.1]
    first, second = bootstrap_mean_ci(diffs), bootstrap_mean_ci(diffs)
    assert first == second
    assert first["ci_low"] <= first["mean_difference"] <= first["ci_high"]
    assert first["ci_low"] > 0
    assert bootstrap_mean_ci([0.5])["ci_low"] is None


def test_rate_without_population_is_none():
    assert rate(0, 0)["value"] is None
    assert rate(1, 4) == {"value": 0.25, "numerator": 1, "denominator": 4}


# ===========================================================================
# Records -> behaviour / agent metrics
# ===========================================================================

INDEX = EvidenceIndex({v: k for k, v in DOC_NUMBERS.items()})


def example_by_id(qid):
    return next(e for e in loaded().dataset.examples if e.id == qid)


def record(qid, out, suite=None):
    return evaluate_unit(example_by_id(qid), out, INDEX, suite, (1, 3, 5), "r")


def test_abstention_denominators_are_separate():
    records = [
        record("direct-001", output(qid="direct-001")),                 # answered
        record("direct-002", output(qid="direct-002", abstained=True)),  # false abst.
        record("noanswer-001", output(qid="noanswer-001", abstained=True)),
        record("noanswer-002", output(qid="noanswer-002")),             # hallucinated
        record("noanswer-003", output(qid="noanswer-003", abstained=True)),
    ]
    metrics = agent_eval.behaviour_metrics(records)
    assert metrics["false_abstention_rate"] == rate(1, 2)
    assert metrics["correct_abstention_rate"] == rate(2, 3)
    assert metrics["answered_unanswerable_rate"] == rate(1, 3)


def test_task_success_needs_correctness_judgment():
    records = [
        record("direct-001", output(qid="direct-001")),       # no judge
        record("noanswer-001", output(qid="noanswer-001", abstained=True)),
        record("direct-002", output(qid="direct-002", abstained=True)),
    ]
    metrics = agent_eval.behaviour_metrics(records)
    assert metrics["task_success_rate"]["numerator"] == 1
    assert metrics["task_success_rate"]["denominator"] == 2
    assert metrics["task_success_rate"]["undetermined"] == 1

    judged = record("direct-001", output(qid="direct-001"), fake_suite())
    assert agent_eval.success_of(judged) is True


def test_operational_errors_are_not_abstentions():
    from app.evaluation.schemas import ErrorInfo

    failed = record("direct-001", output(
        qid="direct-001", error=ErrorInfo(type="TimeoutError", message="x")))
    assert failed["status"] == "error"
    assert failed["retrieval"] is None
    assert all(j["skip_reason"] == "system_error"
               for j in failed["judges"].values())
    metrics = agent_eval.behaviour_metrics(
        [failed, record("noanswer-001", output(qid="noanswer-001",
                                               abstained=True))])
    assert metrics["operational_error_rate"] == rate(1, 2)
    assert metrics["false_abstention_rate"]["denominator"] == 0


def agent_output(qid, attempts_docs, decisions, *, abstained=False,
                 retry_count=None, citation=None):
    from app.evaluation.schemas import (
        CitationOutcome,
        ContextDecision,
        RetrievalAttempt,
    )

    out = output(system="agentic", qid=qid, abstained=abstained)
    out.attempts = [RetrievalAttempt(attempt=i, query=f"q{i}", documents=docs)
                    for i, docs in enumerate(attempts_docs, start=1)]
    out.context_decisions = [ContextDecision(attempt=i, sufficient=s)
                             for i, s in enumerate(decisions, start=1)]
    out.retry_count = len(attempts_docs) - 1 if retry_count is None \
        else retry_count
    out.citation = CitationOutcome(**citation) if citation else None
    return out


def test_internal_recovery_differs_from_ground_truth_improvement():
    wrong = [chunk(30, "layout_guide", 1)]
    right = [chunk(1)]
    records = [
        # Evaluator recovered AND ground-truth evidence appeared.
        record("direct-001", agent_output("direct-001", [wrong, right],
                                          [False, True])),
        # Evaluator "recovered" but still no evidence: internal != truth.
        record("direct-002", agent_output("direct-002", [wrong, wrong + []],
                                          [False, True])),
        # Retried without recovery.
        record("direct-003", agent_output("direct-003", [wrong, wrong],
                                          [False, False], abstained=True)),
        # No retry.
        record("paraphrase-001", agent_output("paraphrase-001", [right],
                                              [True])),
    ]
    metrics = agent_eval.agent_metrics(records, max_retries=2, k=5)
    assert metrics["retry_frequency"] == rate(3, 4)
    assert metrics["retry_recovery_rate"]["numerator"] == 2
    assert metrics["retry_recovery_rate"]["denominator"] == 3
    improvement = metrics["retrieval_improvement_after_retry"]
    assert improvement["improved"] == 1
    assert improvement["unchanged"] == 2
    assert improvement["mean_recall_delta"]["mean"] == pytest.approx(1 / 3)
    assert metrics["answered_after_retry_rate"] == rate(2, 3)


def test_retry_budget_compliance():
    docs = [chunk(1)]
    ok = record("direct-001", agent_output("direct-001", [docs] * 3,
                                           [False, False, True]))
    over = record("direct-002", agent_output("direct-002", [docs] * 4,
                                             [False] * 4))
    metrics = agent_eval.agent_metrics([ok, over], max_retries=2, k=5)
    assert metrics["retry_budget_compliance"] == rate(1, 2, max_retries=2)


def test_citation_rejection_rate_population():
    docs = [chunk(1)]
    records = [
        record("direct-001", agent_output("direct-001", [docs], [True],
               citation={"checked": True, "valid": True})),
        record("direct-002", agent_output("direct-002", [docs], [True],
               abstained=True, citation={"checked": True, "valid": False,
                                         "failed_stage": "structural"})),
        record("direct-003", agent_output("direct-003", [docs], [True],
               abstained=True, citation={"checked": True, "valid": False,
                                         "failed_stage": "semantic"})),
        # Generation abstained: never reached validation -> not in population.
        record("noanswer-001", agent_output("noanswer-001", [docs], [True],
               abstained=True, citation={"checked": False,
                                         "generation_abstained": True})),
    ]
    metrics = agent_eval.agent_metrics(records, max_retries=2, k=5)
    assert metrics["citation_rejection_rate"] == rate(
        2, 3, structural=1, semantic=1)


# ===========================================================================
# Deterministic citation checks
# ===========================================================================

def test_deterministic_citation_checks():
    rec = record("direct-001", output(
        qid="direct-001", answer="Payload is 1,150 kg [Source 2].",
        chunks=[chunk(9, "fleet_runbook", 1, rank=1), chunk(1, rank=2)]))
    cites = rec["citations"]
    assert cites["structural_valid"] is True
    assert cites["cited_source_ids"] == [2]
    assert cites["cited_evidence_precision"] == 1.0
    assert cites["evidence_citation_recall"] == 1.0

    wrong = record("direct-001", output(
        qid="direct-001", answer="Payload [Source 1] and [Source 7].",
        chunks=[chunk(9, "fleet_runbook", 1)]))
    assert wrong["citations"]["structural_valid"] is False
    assert wrong["citations"]["cited_evidence_precision"] == 0.0

    assert record("direct-001", output(qid="direct-001",
                                       abstained=True))["citations"] is None


# ===========================================================================
# Aggregation and reporting
# ===========================================================================

def test_slice_aggregation_and_latest_record_wins():
    records = [
        record("direct-001", output(qid="direct-001", latency=100)),
        record("noanswer-001", output(qid="noanswer-001", abstained=True,
                                      latency=300)),
    ]
    stale = copy.deepcopy(records[0])
    stale["status"] = "error"
    summary = reporting.aggregate([stale] + records, ["hybrid"], 2, (1, 3, 5))
    overall = summary["overall"]["hybrid"]
    assert overall["counts"]["completed"] == 2 and overall["counts"]["errors"] == 0
    assert overall["performance"]["latency"]["p50_ms"] == 200
    assert set(summary["by_slice"]) == {"direct", "no_answer"}
    direct = summary["by_slice"]["direct"]["hybrid"]
    assert direct["retrieval_final"]["recall@5"]["mean"] == 1.0
    no_answer = summary["by_slice"]["no_answer"]["hybrid"]
    assert no_answer["retrieval_final"]["recall@5"]["n"] == 0   # undefined
    assert no_answer["behaviour"]["correct_abstention_rate"]["value"] == 1.0


def test_judge_errors_are_missing_not_zero():
    def flaky(schema, inputs):
        if schema.__name__ == "CorrectnessJudgment":
            return {"raw": None, "parsed": None,
                    "parsing_error": ValueError("bad")}
        from tests.eval_fakes import good_judgment
        return good_judgment(schema, inputs)

    rec = record("direct-001", output(qid="direct-001"), fake_suite(flaky))
    assert rec["judges"]["correctness"]["status"] == "error"
    assert rec["judges"]["correctness"]["score"] is None
    summary = reporting.aggregate([rec], ["hybrid"], 2, (1, 3, 5))
    quality = summary["overall"]["hybrid"]["answer_quality"]
    assert quality["correctness"]["judge_errors"] == 1
    assert quality["correctness"]["mean_score"]["mean"] is None
    assert quality["correctness"]["mean_score"]["missing"] == 1
    assert quality["faithfulness"]["mean_score"]["mean"] == 5.0
    assert summary["overall"]["hybrid"]["behaviour"]["task_success_rate"][
        "undetermined"] == 1


def test_unknown_tokens_stay_unknown_and_cost_uses_pricing():
    pricing = {"models": {"gpt-4.1-mini": {"input_per_million": 1.0,
                                           "output_per_million": 2.0}}}
    known = record("direct-001", output(qid="direct-001",
                                        tokens=(1_000_000, 500_000)))
    unknown = record("direct-002", output(qid="direct-002", tokens=None))
    perf = reporting.aggregate([known, unknown], ["hybrid"], 2, (1, 3, 5),
                               pricing)["overall"]["hybrid"]["performance"]
    assert perf["input_tokens"] == {"total": 1_000_000, "known": 1,
                                    "unknown": 1}
    assert perf["cost_usd"]["total"] == pytest.approx(2.0)   # 1.0 + 1.0
    assert perf["cost_usd"]["unknown"] == 1

    no_pricing = reporting.aggregate([known], ["hybrid"], 2, (1, 3, 5))
    assert no_pricing["overall"]["hybrid"]["performance"]["cost_usd"][
        "total"] is None


def test_price_lookup_prefers_longest_prefix():
    pricing = {"models": {"gpt-4.1": {"input_per_million": 2,
                                      "output_per_million": 8},
                          "gpt-4.1-mini": {"input_per_million": 0.4,
                                           "output_per_million": 1.6}}}
    assert reporting.price_for("gpt-4.1-mini-2025-04-14", pricing)[
        "input_per_million"] == 0.4
    assert reporting.price_for("other-model", pricing) is None


def test_paired_comparison_uses_shared_questions_only():
    ids = ["direct-001", "direct-002", "direct-003", "paraphrase-001",
           "paraphrase-002", "paraphrase-003", "paraphrase-004",
           "keyword-001", "keyword-002", "keyword-003", "multihop-001"]
    records = []
    for i, qid in enumerate(ids):
        records.append(record(qid, output(system="vector", qid=qid,
                                          latency=100)))
        if i < 10:      # multihop-001 only evaluated for vector
            records.append(record(qid, output(system="hybrid", qid=qid,
                                              latency=150)))
    comparisons = reporting.paired_comparisons(records, ["vector", "hybrid"],
                                               (1, 3, 5))
    latency = next(c for c in comparisons if c["metric"] == "latency_ms")
    assert latency["n"] == 10
    assert latency["mean_difference"] == 50
    assert latency["b_better"] == 10      # b - a > 0 (higher latency)
    assert "significan" not in latency["reading"] or "not" in latency["reading"]


def test_paired_comparison_small_sample_is_flagged():
    records = [record("direct-001", output(system=s, qid="direct-001"))
               for s in ("vector", "hybrid")]
    comparisons = reporting.paired_comparisons(records, ["vector", "hybrid"],
                                               (1, 3, 5))
    assert all("insufficient sample" in c["reading"] for c in comparisons)


def test_pricing_file_validation(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"models": {"m": {"input_per_million": -1,
                                                 "output_per_million": 1}}}))
    with pytest.raises(ValueError):
        reporting.load_pricing(path)
    path.write_text(json.dumps({}))
    with pytest.raises(ValueError):
        reporting.load_pricing(path)


def test_seed_dataset_matches_schema_exports():
    # The committed dataset is the GoldenDataset contract, nothing extra.
    GoldenDataset.model_validate(raw_dataset())

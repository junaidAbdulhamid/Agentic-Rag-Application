"""Behavioural metrics: task success, abstention, and agent-loop metrics.

Every metric is returned as stats.rate(): value + numerator + denominator,
so a reader can always see the population behind a percentage. Records are
the per-(question, system) dicts produced by runner.evaluate_unit().

Definitions
-----------
Population "completed" = records whose system execution did not raise.

operational_error_rate     errors / executed records (completed + errors)
task_success_rate          successes / decidable completed records, where
                           success = unanswerable & abstained, or
                                     answerable & answered & correctness
                                     judge score >= PASS_THRESHOLD.
                           Answered answerable records without a valid
                           correctness judgment (judges off or failed) are
                           "undetermined" and excluded from the denominator.
correct_abstention_rate    abstained / completed unanswerable
false_abstention_rate      abstained / completed answerable
answered_unanswerable_rate answered / completed unanswerable (= 1 - correct
                           abstention; reported for clarity)

Agentic only (population: completed agentic records unless stated):
retry_frequency            records with retry_count >= 1 / completed
retry_recovery_rate        INTERNAL recovery: among retried records, those
                           whose final evaluator decision was "sufficient".
                           This is the agent's own judgment, not ground
                           truth.
answered_after_retry_rate  among retried records, those finally answered
retrieval_improvement      GROUND-TRUTH change after retries, among retried
                           answerable records: final recall@K - initial
                           recall@K (mean), plus improved / unchanged /
                           worsened counts.
citation_rejection_rate    rejected / records whose generated (non-
                           sentinel) answer reached citation validation;
                           split into structural and semantic rejections.
retry_budget_compliance    records with attempts <= MAX_RETRIEVAL_RETRIES+1
                           and retry_count <= MAX_RETRIEVAL_RETRIES
"""

from typing import Any, Dict, List, Optional

from app.evaluation.judges import PASS_THRESHOLD
from app.evaluation.stats import mean_of, rate


def completed(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in records if r["status"] == "completed"]


def success_of(record: Dict[str, Any]) -> Optional[bool]:
    """True/False, or None when it cannot be decided without a judge."""
    output = record["output"]
    if not record["answerable"]:
        return bool(output["abstained"])
    if output["abstained"]:
        return False
    correctness = record.get("judges", {}).get("correctness", {})
    if correctness.get("status") != "ok":
        return None
    return correctness["score"] >= PASS_THRESHOLD


def behaviour_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    executed = [r for r in records if r["status"] in ("completed", "error")]
    done = completed(records)
    errors = [r for r in records if r["status"] == "error"]

    decisions = [success_of(r) for r in done]
    decidable = [d for d in decisions if d is not None]

    unanswerable = [r for r in done if not r["answerable"]]
    answerable = [r for r in done if r["answerable"]]
    abstained_u = sum(1 for r in unanswerable if r["output"]["abstained"])
    abstained_a = sum(1 for r in answerable if r["output"]["abstained"])

    return {
        "operational_error_rate": rate(len(errors), len(executed)),
        "task_success_rate": rate(
            sum(1 for d in decidable if d), len(decidable),
            undetermined=len(decisions) - len(decidable)),
        "correct_abstention_rate": rate(abstained_u, len(unanswerable)),
        "answered_unanswerable_rate": rate(
            len(unanswerable) - abstained_u, len(unanswerable)),
        "false_abstention_rate": rate(abstained_a, len(answerable)),
    }


def agent_metrics(records: List[Dict[str, Any]], max_retries: int,
                  k: int) -> Dict[str, Any]:
    done = completed(records)
    retried = [r for r in done if r["output"]["retry_count"] >= 1]

    recovered = sum(
        1 for r in retried
        if r["output"]["context_decisions"]
        and r["output"]["context_decisions"][-1]["sufficient"] is True
    )
    answered_after = sum(1 for r in retried if not r["output"]["abstained"])

    deltas: List[float] = []
    for r in retried:
        if not r["answerable"]:
            continue
        initial = r["retrieval"]["initial"]["metrics"].get(f"recall@{k}")
        final = r["retrieval"]["final"]["metrics"].get(f"recall@{k}")
        if initial is not None and final is not None:
            deltas.append(final - initial)

    reached = [r for r in done
               if (r["output"].get("citation") or {}).get("checked")]
    rejected = [r for r in reached if r["output"]["citation"]["valid"] is False]
    structural = sum(1 for r in rejected
                     if r["output"]["citation"]["failed_stage"] == "structural")

    compliant = sum(
        1 for r in done
        if r["output"]["retrieval_attempts"] <= max_retries + 1
        and r["output"]["retry_count"] <= max_retries
    )

    return {
        "retry_frequency": rate(len(retried), len(done)),
        "retry_recovery_rate": rate(recovered, len(retried),
                                    note="internal evaluator judgment"),
        "answered_after_retry_rate": rate(answered_after, len(retried)),
        "retrieval_improvement_after_retry": {
            "k": k,
            "mean_recall_delta": mean_of(deltas),
            "improved": sum(1 for d in deltas if d > 0),
            "unchanged": sum(1 for d in deltas if d == 0),
            "worsened": sum(1 for d in deltas if d < 0),
            "note": "ground truth: final vs initial recall@k on retried "
                    "answerable questions",
        },
        "citation_rejection_rate": rate(
            len(rejected), len(reached),
            structural=structural, semantic=len(rejected) - structural),
        "retry_budget_compliance": rate(compliant, len(done),
                                        max_retries=max_retries),
        "mean_retrieval_attempts": mean_of(
            [r["output"]["retrieval_attempts"] for r in done]),
    }

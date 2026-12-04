"""Answer-level evaluation: deterministic checks + optional LLM judges.

Populations (kept separate on purpose)
--------------------------------------
- Answer QUALITY (correctness, faithfulness, relevance, citation) is
  measured only on outputs that actually answered (not abstained).
- ABSTENTION behaviour is measured separately (agent_eval.py): correct
  abstention on unanswerable questions, false abstention on answerable
  ones. An abstention is never scored as a "bad answer", and a quality
  score is never computed for an abstention.

Deterministic citation checks (free, always run on answered outputs)
--------------------------------------------------------------------
- structural: the repository's own validate_citations() applied to the
  final answer and the sources the generator could cite.
- cited_evidence_precision: fraction of cited sources whose chunk covers
  at least one annotated evidence span (answerable questions only).
- evidence_citation_recall: fraction of evidence spans covered by the
  cited chunks (answerable questions only).
"""

from typing import Any, Dict, Optional

from app.agents.citation_validator import validate_citations
from app.evaluation.adapters import candidate_sources_for
from app.evaluation.judges import JudgeResult, JudgeSuite
from app.evaluation.retrieval_eval import EvidenceIndex
from app.evaluation.schemas import EvaluationOutput, GoldenExample
from app.generation.context import format_context

JUDGES = ("correctness", "faithfulness", "relevance", "citation")


def deterministic_citations(example: GoldenExample, output: EvaluationOutput,
                            index: EvidenceIndex) -> Optional[Dict[str, Any]]:
    if not output.ok or output.abstained:
        return None
    candidates = candidate_sources_for(output)
    structural = validate_citations(output.answer, candidates)
    cited = set(structural["cited_ids"])
    result: Dict[str, Any] = {
        "structural_valid": structural["valid"],
        "structural_errors": structural["errors"],
        "cited_source_ids": sorted(cited),
        "cited_evidence_precision": None,
        "evidence_citation_recall": None,
    }
    if example.answerable:
        by_id = {rank: chunk for rank, chunk in
                 enumerate(output.final_documents, start=1)}
        cited_chunks = [by_id[i] for i in sorted(cited) if i in by_id]
        relevant = set(example.relevant_evidence_ids)
        covering = [index.covered(c, example.evidence) & relevant
                    for c in cited_chunks]
        if cited_chunks:
            result["cited_evidence_precision"] = (
                sum(1 for c in covering if c) / len(cited_chunks))
        found = set().union(*covering) if covering else set()
        result["evidence_citation_recall"] = len(found) / len(relevant)
    return result


def run_judges(example: GoldenExample, output: EvaluationOutput,
               suite: Optional[JudgeSuite]) -> Dict[str, JudgeResult]:
    """Run applicable judges; every judge gets an explicit status."""
    if not output.ok:
        return {name: JudgeResult.skipped(name, "system_error")
                for name in JUDGES}
    if suite is None:
        return {name: JudgeResult.skipped(name, "judges_disabled")
                for name in JUDGES}
    if output.abstained:
        results = {name: JudgeResult.skipped(name, "abstained")
                   for name in JUDGES}
        rejected = rejected_answer(output)
        if rejected is not None and output.final_documents:
            # Validator diagnostics: was the answer the agent rejected
            # actually unfaithful? Internal only, never shown to users.
            results["rejected_answer_faithfulness"] = suite.judge(
                "faithfulness", question=example.question,
                context=_context(output), answer=rejected)
        return results

    results: Dict[str, JudgeResult] = {}
    if example.answerable and example.expected_answer:
        results["correctness"] = suite.judge(
            "correctness", question=example.question,
            reference_answer=example.expected_answer, answer=output.answer)
    else:
        results["correctness"] = JudgeResult.skipped(
            "correctness", "no_reference_answer")

    if output.final_documents:
        context = _context(output)
        results["faithfulness"] = suite.judge(
            "faithfulness", question=example.question, context=context,
            answer=output.answer)
        results["citation"] = suite.judge(
            "citation", context=context, answer=output.answer)
    else:
        results["faithfulness"] = JudgeResult.skipped("faithfulness",
                                                      "no_context")
        results["citation"] = JudgeResult.skipped("citation", "no_context")

    results["relevance"] = suite.judge(
        "relevance", question=example.question, answer=output.answer)
    return results


def rejected_answer(output: EvaluationOutput) -> Optional[str]:
    """The generated answer the agent's citation validation rejected."""
    if (output.citation is not None and output.citation.checked
            and output.citation.valid is False and output.generated_answer):
        return output.generated_answer
    return None


def _context(output: EvaluationOutput) -> str:
    # Exactly the context format the generator saw.
    return format_context([c.model_dump() for c in output.final_documents])


def max_judge_calls(system: str) -> int:
    """Upper bound on judge LLM calls for one (question, system) unit."""
    return len(JUDGES)  # rejected-answer judge only replaces skipped ones

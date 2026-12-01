"""Citation validation: deterministic structure, LLM grounding (mocked),
and the validate_citations_node that combines them.

Mocked semantic tests verify application behaviour, not the real model's
ability to judge grounding.
"""

import copy

import pytest

from app.agents import citation_validator as cv
from app.agents import nodes
from app.agents.citation_validator import (
    CitationEvaluation,
    CitationValidationError,
    extract_citations,
    is_grounded,
    validate_citations,
    validate_grounding,
)
from app.agents.state import initial_state
from app.generation.context import format_context, format_sources
from app.generation.prompts import NO_ANSWER_TOKEN


def sources(*ids):
    return [{"source_id": i, "chunk_id": 100 + i, "filename": "f.pdf",
             "page_number": i} for i in ids]


def errors_for(answer, srcs=None):
    return validate_citations(answer, sources(1, 2, 3) if srcs is None
                              else srcs)["errors"]


# ---------------------------------------------------------------- extraction

def test_extract_citations():
    assert extract_citations("A [Source 1]. B [Source 3] [Source 1].") == {1, 3}
    assert extract_citations("no citations") == set()
    assert extract_citations("[Source 12]") == {12}


# ---------------------------------------------------------------- structural

def test_one_valid_citation():
    result = validate_citations("KD transfers knowledge [Source 1].",
                                sources(1, 2))
    assert result == {"valid": True, "errors": [], "cited_ids": [1]}


def test_multiple_and_repeated_valid_citations():
    result = validate_citations(
        "A [Source 1]. B [Source 3] [Source 1]. C [Source 1].", sources(1, 2, 3))
    assert result["valid"] is True
    assert result["cited_ids"] == [1, 3]


def test_missing_citations():
    assert errors_for("A plain factual answer.") == [
        "The answer contains no source citations."]


@pytest.mark.parametrize("answer", ["", "   \n"])
def test_empty_answer(answer):
    assert errors_for(answer) == ["The answer is empty."]


def test_nonexistent_source():
    assert errors_for("Claim [Source 99].") == ["Source 99 does not exist."]


@pytest.mark.parametrize("marker", [
    "[Source 0]", "[Source -1]", "[Source 01]", "[Source 1, 2]",
    "[Sources 1-3]", "[source 1]", "[SOURCE 1]", "[Source one]",
    "[Source  1]", "[Source 1a]", "[ Source 1 ]", "[Source]",
])
def test_malformed_markers_reject_answer(marker):
    errors = errors_for(f"Valid [Source 1]. Bad {marker}.")
    assert f"Malformed citation marker: {marker!r}." in errors


def test_unclosed_marker_rejects_answer():
    errors = errors_for("Valid [Source 1]. Broken [Source 2 and more text")
    assert any("Malformed citation marker" in e for e in errors)


def test_mixed_valid_and_invalid_ids():
    assert errors_for("A [Source 1]. B [Source 7]. C [Source 2].") == [
        "Source 7 does not exist."]


def test_invalid_markers_are_not_silently_removed():
    # One good citation does not rescue an answer with a bad one.
    assert validate_citations("A [Source 1]. B [Source 0].",
                              sources(1))["valid"] is False


def test_empty_source_list():
    assert errors_for("Claim [Source 1].", srcs=[]) == [
        "No sources are available to cite.", "Source 1 does not exist."]


def test_duplicate_source_ids_in_metadata():
    errors = errors_for("Claim [Source 1].", srcs=sources(1, 1))
    assert "Duplicate source_id 1 in source metadata." in errors


@pytest.mark.parametrize("bad_sources", [
    "not a list",
    [{"chunk_id": 1}],
    [{"source_id": "1"}],
    [{"source_id": True}],
    [{"source_id": 0}],
    ["not a dict"],
])
def test_unexpected_source_metadata(bad_sources):
    assert validate_citations("Claim [Source 1].", bad_sources)["valid"] is False


def test_structural_validation_does_not_mutate_sources():
    srcs = sources(1, 2)
    before = copy.deepcopy(srcs)
    validate_citations("A [Source 2].", srcs)
    assert srcs == before


# ---------------------------------------------------------------- semantic

class FakeChain:
    def __init__(self, result=None, error=None):
        self.result, self.error, self.inputs = result, error, []

    def invoke(self, inputs):
        self.inputs.append(inputs)
        if self.error:
            raise self.error
        return self.result


def grounding(valid, claims=()):
    return {"raw": None, "parsing_error": None,
            "parsed": CitationEvaluation(valid=valid,
                                         unsupported_claims=list(claims))}


@pytest.fixture
def citation_chain(monkeypatch):
    fake = FakeChain(result=grounding(True))
    monkeypatch.setattr(cv, "get_citation_chain", lambda: fake)
    return fake


def test_validate_grounding_passes_inputs(citation_chain):
    validate_grounding("Q?", "Answer [Source 1].", "[Source 1]\n...")
    assert citation_chain.inputs == [{"question": "Q?",
                                      "answer": "Answer [Source 1].",
                                      "context": "[Source 1]\n..."}]


def test_supported_claims_accepted(citation_chain):
    assert is_grounded(validate_grounding("Q", "A [Source 1].", "ctx"))


@pytest.mark.parametrize("claims", [
    ["Claim cites Source 2 but Source 2 discusses pruning."],     # wrong source
    ["'reduces costs' has no citation."],                         # missing
    ["'exactly 90%' is not supported by Source 1."],              # numerical
    ["Source 1 contradicts the claim."],                          # contradiction
])
def test_unsupported_claims_rejected(citation_chain, claims):
    citation_chain.result = grounding(False, claims)
    evaluation = validate_grounding("Q", "A [Source 1].", "ctx")
    assert not is_grounded(evaluation)
    assert evaluation.unsupported_claims == claims


@pytest.mark.parametrize("valid,claims", [(True, ["listed problem"]),
                                          (False, [])])
def test_inconsistent_results_rejected(valid, claims):
    assert is_grounded(CitationEvaluation(valid=valid,
                                          unsupported_claims=claims)) is False


@pytest.mark.parametrize("result", [
    {"raw": None, "parsed": None, "parsing_error": ValueError("bad")},
    {"raw": None, "parsed": None, "parsing_error": None},
    "not a dict",
])
def test_malformed_grounding_output_raises(citation_chain, result):
    citation_chain.result = result
    with pytest.raises(CitationValidationError):
        validate_grounding("Q", "A", "ctx")


def test_grounding_api_failure_propagates(citation_chain):
    citation_chain.error = ConnectionError("OpenAI down")
    with pytest.raises(ConnectionError):
        validate_grounding("Q", "A", "ctx")


# ---------------------------------------------------------------- node

def docs(*ids):
    return [{"chunk_id": 100 + i, "document_id": 1, "filename": "f.pdf",
             "content": f"content {i}", "page_number": i, "similarity": 0.5,
             "keyword_score": None, "rrf_score": 0.01, "rerank_score": 1.0}
            for i in ids]


def node_state(answer, n_docs=3):
    documents = docs(*range(1, n_docs + 1))
    state = initial_state("What is KD?")
    state.update(retrieved_documents=documents, answer=answer,
                 sources=format_sources(documents), context_sufficient=True,
                 previous_queries=["What is KD?"])
    return state


@pytest.fixture
def grounding_calls(monkeypatch):
    class Calls(list):
        """Recorded grounding calls; .result sets the next evaluation."""

    calls = Calls()
    calls.result = {
        "value": CitationEvaluation(valid=True, unsupported_claims=[])}

    def fake(question, answer, context):
        calls.append({"question": question, "answer": answer,
                      "context": context})
        return calls.result["value"]

    monkeypatch.setattr(nodes, "validate_grounding", fake)
    return calls


def test_node_structural_failure_skips_semantic(grounding_calls):
    update = nodes.validate_citations_node(
        node_state("KD reduces complexity [Source 99]."))
    assert update == {"citations_valid": False,
                      "citation_errors": ["Source 99 does not exist."]}
    assert grounding_calls == []


def test_node_semantic_uses_original_question_and_exact_context(
        grounding_calls):
    state = node_state("A [Source 2].")
    state["search_query"] = "rewritten query"
    nodes.validate_citations_node(state)
    assert grounding_calls == [{
        "question": "What is KD?",
        "answer": "A [Source 2].",
        "context": format_context(state["retrieved_documents"]),
    }]


def test_node_semantic_failure_rejects(grounding_calls):
    grounding_calls.result["value"] = CitationEvaluation(
        valid=False, unsupported_claims=["'exactly 90%' unsupported"])
    update = nodes.validate_citations_node(
        node_state("KD cuts costs by exactly 90% [Source 1]."))
    assert update == {"citations_valid": False,
                      "citation_errors": ["'exactly 90%' unsupported"]}


def test_node_semantic_failure_without_claims_gets_generic_error(
        grounding_calls):
    grounding_calls.result["value"] = CitationEvaluation(
        valid=False, unsupported_claims=[])
    update = nodes.validate_citations_node(node_state("A [Source 1]."))
    assert update["citation_errors"] == ["Citation grounding check failed."]


def test_node_success_filters_uncited_sources_without_renumbering(
        grounding_calls):
    state = node_state("A [Source 2]. B [Source 5]. C [Source 2].", n_docs=5)
    before = copy.deepcopy(state)
    update = nodes.validate_citations_node(state)
    assert update["citations_valid"] is True
    assert update["citation_errors"] == []
    assert [s["source_id"] for s in update["sources"]] == [2, 5]
    assert update["sources"] == [state["sources"][1], state["sources"][4]]
    assert state == before


@pytest.mark.parametrize("answer", [NO_ANSWER_TOKEN, f"  {NO_ANSWER_TOKEN}\n"])
def test_node_generation_abstention_is_safe(grounding_calls, answer):
    update = nodes.validate_citations_node(node_state(answer))
    assert update == {"citations_valid": False, "citation_errors": [],
                      "generation_abstained": True}
    assert grounding_calls == []


def test_node_token_inside_text_is_not_an_abstention(grounding_calls):
    update = nodes.validate_citations_node(
        node_state(f"Some text {NO_ANSWER_TOKEN} without citations"))
    assert "generation_abstained" not in update
    assert update["citations_valid"] is False


def test_node_semantic_operational_failure_propagates(monkeypatch):
    def broken(question, answer, context):
        raise CitationValidationError("malformed")

    monkeypatch.setattr(nodes, "validate_grounding", broken)
    with pytest.raises(CitationValidationError):
        nodes.validate_citations_node(node_state("A [Source 1]."))


@pytest.mark.parametrize("state_update,expected", [
    ({"citations_valid": True}, "accept"),
    ({"citations_valid": False}, "abstain"),
    ({"citations_valid": "yes"}, "abstain"),
])
def test_route_after_validation(state_update, expected):
    state = node_state("x")
    state.update(state_update)
    assert nodes.route_after_validation(state) == expected


def test_abstain_messages_distinguish_causes():
    grounded_fail = node_state("A [Source 1].")
    grounded_fail["citation_errors"] = ["unsupported"]
    assert nodes.abstain_node(grounded_fail) == {
        "answer": nodes.GROUNDING_FAILURE_MESSAGE, "sources": []}

    generation_abstained = node_state(NO_ANSWER_TOKEN)
    generation_abstained["generation_abstained"] = True
    assert nodes.abstain_node(generation_abstained) == {
        "answer": nodes.ABSTENTION_MESSAGE, "sources": []}

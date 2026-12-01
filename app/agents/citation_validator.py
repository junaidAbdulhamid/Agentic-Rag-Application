"""Citation validation: deterministic structure first, then LLM grounding.

Supported citation syntax (exactly):

    [Source N]     N is a positive integer without leading zeros,
                   e.g. [Source 1], [Source 12]

One marker per source; cite several sources with several markers:
"... [Source 1] [Source 3]". Anything else that looks like a citation,
e.g. [Source 1, 2], [Sources 1-3], [source 1], [Source one], [Source 0],
[Source -1], [Source 01], [Source], or an unclosed "[Source 2", is
MALFORMED and rejects the answer. Invalid markers are never silently
removed.

"Looks like a citation" means a bracket starting with Source/Sources whose
remainder is empty, contains a digit, or starts with a number word.
Ordinary bracketed prose such as "[source code]" or "[Sources and
Methods]" is not a citation and is left alone.

Structural validation only proves that citations are well-formed and
refer to sources that exist. It is not factual verification. Semantic
validation (an LLM judgment) checks claim-to-source support; it is also
not a guarantee of factual correctness.
"""

import re
from functools import lru_cache
from typing import Any, Dict, List, Set

from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from app.agents.prompts import CITATION_VALIDATION_PROMPT
from app.agents.structured import (
    StructuredOutputError,
    build_structured_chain,
    parse_structured,
)

# Well-formed citation.
CITATION_PATTERN = re.compile(r"\[Source ([1-9]\d*)\]")

# A bracket starting with "Source"/"Sources" (any case); group 1 is the
# text after that word. Candidates are then filtered by
# _looks_like_citation so ordinary prose is not flagged.
CITATION_LIKE_PATTERN = re.compile(
    r"\[\s*sources?\b([^\[\]]*)\]", re.IGNORECASE
)

# An opening "[Source..." with no closing bracket before the next "[" or
# the end of the answer.
UNCLOSED_PATTERN = re.compile(
    r"\[\s*sources?\b([^\[\]]*)(?=\[|$)", re.IGNORECASE
)

NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve",
}


def _looks_like_citation(remainder: str) -> bool:
    """Is the text after "Source(s)" a (possibly broken) reference?"""
    text = remainder.strip(" \t\n:#.,;-")
    if not text:
        return True                       # [Source], [Source:]
    if any(ch.isdigit() for ch in text):
        return True                       # [Source 0], [Sources 1-3], [Source 1a]
    first_word = text.split()[0].strip(",;:.").casefold()
    return first_word in NUMBER_WORDS     # [Source one]


# ---------------------------------------------------------------------------
# Structural validation (deterministic, no LLM)
# ---------------------------------------------------------------------------

def extract_citations(answer: str) -> Set[int]:
    """Source ids from well-formed [Source N] markers (duplicates merged)."""
    return {int(source_id) for source_id in CITATION_PATTERN.findall(answer)}


def _malformed_markers(answer: str) -> List[str]:
    markers = [
        match.group(0)
        for match in CITATION_LIKE_PATTERN.finditer(answer)
        if not CITATION_PATTERN.fullmatch(match.group(0))
        and _looks_like_citation(match.group(1))
    ]
    markers += [
        match.group(0).strip()
        for match in UNCLOSED_PATTERN.finditer(answer)
        if _looks_like_citation(match.group(1))
    ]
    return markers


def _source_ids(sources: Any, errors: List[str]) -> Set[int]:
    """Validate source metadata shape; collect valid ids, record problems."""
    if not isinstance(sources, list):
        errors.append("Source metadata is not a list.")
        return set()

    ids: Set[int] = set()
    for position, source in enumerate(sources):
        source_id = source.get("source_id") if isinstance(source, dict) \
            else None
        # bool is a subclass of int; reject it explicitly.
        if isinstance(source_id, bool) or not isinstance(source_id, int) \
                or source_id < 1:
            errors.append(
                f"Source metadata entry {position} has an invalid source_id."
            )
            continue
        if source_id in ids:
            errors.append(f"Duplicate source_id {source_id} in source metadata.")
        ids.add(source_id)
    return ids


def validate_citations(answer: str, sources: List[Dict[str, Any]]) -> Dict:
    """Deterministically check citation structure against source metadata.

    Returns {"valid": bool, "errors": [str], "cited_ids": [int, ...]}.
    """
    errors: List[str] = []

    if not isinstance(answer, str) or not answer.strip():
        return {"valid": False, "errors": ["The answer is empty."],
                "cited_ids": []}

    available_ids = _source_ids(sources, errors)
    if not available_ids and not errors:
        errors.append("No sources are available to cite.")

    for marker in _malformed_markers(answer):
        errors.append(f"Malformed citation marker: {marker!r}.")

    cited_ids = extract_citations(answer)
    if not cited_ids:
        errors.append("The answer contains no source citations.")

    for source_id in sorted(cited_ids - available_ids):
        errors.append(f"Source {source_id} does not exist.")

    return {
        "valid": not errors,
        "errors": errors,
        "cited_ids": sorted(cited_ids),
    }


# ---------------------------------------------------------------------------
# Semantic validation (structured LLM judgment)
# ---------------------------------------------------------------------------

class CitationEvaluation(BaseModel):

    valid: bool = Field(
        description="True only if every substantive claim is supported by "
                    "its cited sources"
    )

    unsupported_claims: List[str] = Field(
        description="Each unsupported claim or citation problem; empty "
                    "when valid"
    )


class CitationValidationError(StructuredOutputError):
    """The grounding evaluator ran but returned no valid structured result."""


@lru_cache(maxsize=1)
def get_citation_chain() -> Runnable:
    return build_structured_chain(CITATION_VALIDATION_PROMPT, CitationEvaluation)


def validate_grounding(
    question: str,
    answer: str,
    context: str
) -> CitationEvaluation:
    """Ask the LLM whether cited sources support the answer's claims."""
    result = get_citation_chain().invoke({
        "question": question,
        "answer": answer,
        "context": context,
    })
    return parse_structured(
        result, CitationEvaluation, CitationValidationError,
        "Citation validator"
    )


def is_grounded(evaluation: CitationEvaluation) -> bool:
    """Conservative: inconsistent results (valid=True with listed
    problems) count as NOT grounded."""
    return evaluation.valid is True and not evaluation.unsupported_claims

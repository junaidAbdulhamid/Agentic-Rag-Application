"""Shared formatting of retrieved chunks for prompts and API responses.

Used by both the baseline pipeline (app/generation/pipeline.py) and the
agentic graph (app/agents/nodes.py), so the "[Source n]" labels the LLM
sees always line up with the source_id values the API returns.
"""

from typing import Any, Dict, List

# Retrieval scores surfaced in the API. Any may be None (e.g. similarity
# for a keyword-only chunk). They are ranking signals, not confidence.
SCORE_FIELDS = ("similarity", "keyword_score", "rrf_score", "rerank_score")


def format_context(documents: List[Dict[str, Any]]) -> str:
    """Render documents as numbered source blocks, in the given order."""
    return "\n\n".join(
        f"[Source {index}]\n"
        f"Document: {document['filename']}\n"
        f"Page: {document['page_number']}\n"
        f"Content: {document['content']}"
        for index, document in enumerate(documents, start=1)
    )


def format_sources(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build API source metadata; source_id matches format_context numbering."""
    sources = []
    for index, document in enumerate(documents, start=1):
        source = {
            "source_id": index,
            "chunk_id": document["chunk_id"],
            "filename": document["filename"],
            "page_number": document["page_number"],
        }
        for field in SCORE_FIELDS:
            source[field] = document.get(field)
        sources.append(source)
    return sources

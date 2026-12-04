"""Golden dataset loading and offline verification (no network, no DB).

Verification layers, cheapest first:

1. Schema (pydantic): ids, required fields, answerability consistency,
   evidence doc_ids exist.            -> load_dataset()
2. Corpus integrity: every document file exists, its SHA-256 matches the
   manifest, and every evidence quote occurs verbatim (whitespace-
   insensitive) on the stated page.   -> verify_corpus()
3. Chunk resolution: under the CURRENT chunking configuration, every
   evidence quote is contained in at least one chunk; otherwise retrieval
   metrics could never credit it.     -> resolve_evidence_chunks()

All three are free and deterministic, so they run before any paid call.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from pydantic import ValidationError

from app.evaluation.schemas import (
    CorpusDocument,
    GoldenDataset,
    GoldenExample,
    normalize_text,
)

PAGE_SEPARATOR = "\f"


class DatasetValidationError(ValueError):
    """The dataset or its corpus failed validation (details in .errors)."""

    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)
        super().__init__(
            f"{len(self.errors)} dataset problem(s): " + "; ".join(self.errors)
        )


@dataclass(frozen=True)
class LoadedDataset:
    dataset: GoldenDataset
    path: Path
    sha256: str              # hash of the dataset file bytes

    @property
    def base_dir(self) -> Path:
        return self.path.parent

    def document_path(self, doc: CorpusDocument) -> Path:
        return (self.base_dir / doc.path).resolve()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_dataset(path: Path) -> LoadedDataset:
    path = Path(path)
    raw = path.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DatasetValidationError([f"invalid JSON: {error}"]) from error
    try:
        dataset = GoldenDataset.model_validate(data)
    except ValidationError as error:
        raise DatasetValidationError([
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
            for e in error.errors()
        ]) from error
    return LoadedDataset(
        dataset=dataset, path=path.resolve(),
        sha256=hashlib.sha256(raw).hexdigest()
    )


def load_document_pages(path: Path) -> List[Dict[str, object]]:
    """Text corpus file -> pages in the shape app.ingestion.loader returns.

    Pages are separated by form feeds; numbering starts at 1 and blank
    pages are skipped (exactly like load_pdf), so page numbers stay aligned
    with the evidence annotations.
    """
    text = path.read_text(encoding="utf-8").replace("\x00", "")
    return [
        {"page_number": number, "content": content}
        for number, content in enumerate(text.split(PAGE_SEPARATOR), start=1)
        if content.strip()
    ]


def verify_corpus(loaded: LoadedDataset) -> None:
    """Check files, hashes, and that each quote is on its stated page."""
    errors: List[str] = []
    pages_by_doc: Dict[str, Dict[int, str]] = {}

    for doc in loaded.dataset.corpus.documents:
        path = loaded.document_path(doc)
        if not path.is_file():
            errors.append(f"{doc.doc_id}: file not found: {doc.path}")
            continue
        actual = sha256_file(path)
        if actual != doc.sha256:
            errors.append(
                f"{doc.doc_id}: sha256 mismatch (file changed; re-review "
                "its evidence and update the manifest)"
            )
            continue
        pages_by_doc[doc.doc_id] = {
            page["page_number"]: normalize_text(str(page["content"]))
            for page in load_document_pages(path)
        }

    for example in loaded.dataset.examples:
        for span in example.evidence:
            pages = pages_by_doc.get(span.doc_id)
            if pages is None:
                continue  # document problem already reported
            if span.page not in pages:
                errors.append(
                    f"{example.id}: {span.doc_id} has no page {span.page}"
                )
            elif normalize_text(span.text) not in pages[span.page]:
                errors.append(
                    f"{example.id}: evidence quote not found on "
                    f"{span.doc_id} page {span.page}"
                )

    if errors:
        raise DatasetValidationError(errors)


def resolve_evidence_chunks(
    loaded: LoadedDataset,
    chunker=None,
) -> Dict[str, List[int]]:
    """evidence_id -> chunk_index values (current chunker) containing it.

    Raises DatasetValidationError listing every span that no chunk fully
    contains (e.g. a quote longer than the chunk overlap that straddles a
    chunk boundary). Fix by shortening the quote or splitting it into two
    spans.
    """
    if chunker is None:
        from app.ingestion.chunker import chunk_documents as chunker

    chunks_by_doc: Dict[str, List[Dict[str, object]]] = {}
    for doc in loaded.dataset.corpus.documents:
        pages = load_document_pages(loaded.document_path(doc))
        chunks_by_doc[doc.doc_id] = chunker(pages)

    resolved: Dict[str, List[int]] = {}
    errors: List[str] = []
    for example in loaded.dataset.examples:
        for span in example.evidence:
            quote = normalize_text(span.text)
            hits = [
                int(chunk["chunk_index"])  # type: ignore[arg-type]
                for chunk in chunks_by_doc[span.doc_id]
                if chunk["page_number"] == span.page
                and quote in normalize_text(str(chunk["content"]))
            ]
            if not hits:
                errors.append(
                    f"{example.id}: evidence on {span.doc_id} page "
                    f"{span.page} is not contained in any single chunk"
                )
            resolved[span.evidence_id] = hits
    if errors:
        raise DatasetValidationError(errors)
    return resolved


def select_examples(
    dataset: GoldenDataset,
    slices: Optional[Iterable[str]] = None,
    limit: Optional[int] = None,
    include_drafts: bool = False,
) -> List[GoldenExample]:
    """Deterministic selection: dataset order, filtered, then truncated."""
    wanted = set(slices) if slices else None
    selected = [
        example for example in dataset.examples
        if (wanted is None or example.slice in wanted)
        and (include_drafts or example.review_status == "reviewed")
    ]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        selected = selected[:limit]
    return selected


def corpus_fingerprint(dataset: GoldenDataset, settings) -> str:
    """Hash of corpus bytes + everything that changes how it is indexed."""
    payload = {
        "corpus_version": dataset.corpus.corpus_version,
        "documents": sorted(
            (doc.doc_id, doc.sha256) for doc in dataset.corpus.documents
        ),
        "chunk_size": settings.CHUNK_SIZE,
        "chunk_overlap": settings.CHUNK_OVERLAP,
        "embedding_model": settings.EMBEDDING_MODEL,
        "embedding_dimensions": settings.EMBEDDING_DIMENSIONS,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()

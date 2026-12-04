import hashlib

from sqlalchemy.exc import IntegrityError

from sqlalchemy.orm import Session

from app.core.config import get_settings

from app.ingestion.loader import load_pdf

from app.ingestion.chunker import chunk_documents

from app.ingestion.embeddings import generate_embeddings

from app.db.models import Document, DocumentChunk

def ingest_document(

    filename: str,

    file_content: bytes,

    db: Session

):

    # Stage 0: Skip re-uploads of identical bytes (before any paid
    # embedding call)

    content_hash = hashlib.sha256(file_content).hexdigest()

    existing = _find_by_hash(db, content_hash)

    if existing is not None:

        return _duplicate_result(existing)

    # Stage 1: Extract text

    pages = load_pdf(file_content)

    return store_pages(filename, content_hash, pages, db)


def store_pages(

    filename: str,

    content_hash: str,

    pages: list[dict],

    db: Session

) -> dict:

    """Chunk, embed, and persist already-extracted pages.

    Shared by PDF uploads (ingest_document) and the offline evaluation
    corpus loader (app/evaluation/datasets.py), so both use the same
    chunking, size limit, embedding model, and storage path. The caller is
    responsible for the duplicate-hash check.
    """

    if not pages:

        raise ValueError("No extractable text found.")

    # Stage 2: Create chunks

    chunks = chunk_documents(pages)

    if not chunks:

        raise ValueError("No document chunks created.")

    max_chunks = get_settings().MAX_CHUNKS_PER_DOCUMENT

    if len(chunks) > max_chunks:

        raise ValueError(

            f"Document is too large: {len(chunks)} chunks "

            f"(limit {max_chunks})."

        )

    # Stage 3: Generate embeddings

    vectors = generate_embeddings(chunks)

    if len(vectors) != len(chunks):

        raise RuntimeError("Embedding count mismatch.")

    try:

        # Stage 4: Create document record

        document = Document(

            filename=filename,

            content_hash=content_hash

        )

        db.add(document)

        db.flush()

        # Stage 5: Create chunk records

        records = []

        for chunk, vector in zip(chunks, vectors):

            record = DocumentChunk(

                document_id=document.id,

                content=chunk["content"],

                page_number=chunk["page_number"],

                chunk_index=chunk["chunk_index"],

                embedding=vector

            )

            records.append(record)

        db.add_all(records)

        result = {

            "document_id": document.id,

            "filename": filename,

            "chunks_created": len(records),

            "status": "completed"

        }

        # Stage 6: Persist everything

        db.commit()

        return result

    except IntegrityError:

        # A concurrent upload of the same bytes won the unique-hash race.

        db.rollback()

        existing = _find_by_hash(db, content_hash)

        if existing is None:

            raise

        return _duplicate_result(existing)

    except Exception:

        db.rollback()

        raise


def _find_by_hash(db: Session, content_hash: str):

    return (

        db.query(Document)

        .filter(Document.content_hash == content_hash)

        .first()

    )


def _duplicate_result(document: Document) -> dict:

    return {

        "document_id": document.id,

        "filename": document.filename,

        "chunks_created": 0,

        "status": "duplicate"

    }
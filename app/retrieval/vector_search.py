from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Document, DocumentChunk
from app.ingestion.embeddings import generate_query_embedding


def retrieve_documents(
    query: str,
    db: Session,
    top_k: int = 5
) -> list[dict]:

    # Step 1: Generate query embedding
    query_vector = generate_query_embedding(query)

    # Step 2: Define cosine distance
    distance = DocumentChunk.embedding.cosine_distance(
        query_vector
    )

    # Step 3: Construct SQL query
    statement = (
        select(
            DocumentChunk,
            Document.filename,
            distance.label("distance")
        )
        .join(
            Document,
            DocumentChunk.document_id == Document.id
        )
        .order_by(distance)
        .limit(top_k)
    )

    # Step 4: Execute query
    results = db.execute(statement).all()

    # Step 5: Format retrieved documents
    documents = []

    for chunk, filename, score in results:

        documents.append({
            "chunk_id": chunk.id,
            "document_id": chunk.document_id,
            "filename": filename,
            "content": chunk.content,
            "page_number": chunk.page_number,
            "similarity": 1 - float(score)
        })

    return documents
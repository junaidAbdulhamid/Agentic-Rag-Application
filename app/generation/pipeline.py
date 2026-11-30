from sqlalchemy.orm import Session

from app.retrieval.hybrid_search import hybrid_search

from app.generation.llm import generate_answer

def run_rag_pipeline(

    question: str,

    db: Session

) -> dict:

    # Step 1: Retrieve relevant documents
    # (semantic + keyword -> RRF -> cross-encoder rerank).
    # The semantic-only baseline remains available as
    # app.retrieval.vector_search.retrieve_documents for evaluations.

    documents = hybrid_search(

        query=question,

        db=db

    )

    # Step 2: Handle empty retrieval

    if not documents:

        return {

            "answer": "No relevant documents are available.",

            "sources": []

        }

    # Step 3: Construct context

    context_parts = []

    for index, document in enumerate(documents, start=1):

        context_parts.append(

            f"[Source {index}]\n"

            f"Document: {document['filename']}\n"

            f"Page: {document['page_number']}\n"

            f"Content: {document['content']}"

        )

    context = "\n\n".join(context_parts)

    # Step 4: Generate answer

    answer = generate_answer(

        question=question,

        context=context

    )

    # Step 5: Format sources

    sources = []

    for index, document in enumerate(documents, start=1):

        sources.append({

            "source_id": index,

            "chunk_id": document["chunk_id"],

            "filename": document["filename"],

            "page_number": document["page_number"],

            # None when the chunk came from only one retriever
            "similarity": document.get("similarity"),

            "keyword_score": document.get("keyword_score"),

            "rrf_score": document.get("rrf_score"),

            "rerank_score": document.get("rerank_score")

        })

    # Step 6: Return result

    return {

        "answer": answer,

        "sources": sources

    }
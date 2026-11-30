from sqlalchemy.orm import Session

from app.core.config import get_settings

from app.retrieval.vector_search import retrieve_documents

from app.generation.llm import generate_answer

settings = get_settings()

def run_rag_pipeline(

    question: str,

    db: Session

) -> dict:

    # Step 1: Retrieve relevant documents

    documents = retrieve_documents(

        query=question,

        db=db,

        top_k=settings.TOP_K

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

            "similarity": document["similarity"]

        })

    # Step 6: Return result

    return {

        "answer": answer,

        "sources": sources

    }
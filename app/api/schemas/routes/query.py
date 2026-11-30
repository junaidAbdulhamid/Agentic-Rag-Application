import logging

from fastapi import APIRouter, Depends, HTTPException

from sqlalchemy.orm import Session

from app.db.session import get_db

from app.api.schemas.query import QueryRequest, QueryResponse

from app.generation.pipeline import run_rag_pipeline

logger = logging.getLogger(__name__)

router = APIRouter(

    prefix="/query",

    tags=["Query"]

)

@router.post("", response_model=QueryResponse)

def query_documents(

    request: QueryRequest,

    db: Session = Depends(get_db)

):

    question = request.question.strip()

    if not question:

        raise HTTPException(

            status_code=422,

            detail="Question cannot be empty."

        )

    try:

        return run_rag_pipeline(

            question=question,

            db=db

        )

    except Exception:

        logger.exception("RAG pipeline failed")

        raise HTTPException(

            status_code=500,

            detail="Failed to process question."

        )
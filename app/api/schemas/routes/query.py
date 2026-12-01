import logging

from fastapi import APIRouter, Depends, HTTPException

from sqlalchemy.orm import Session

from app.db.session import get_db

from app.api.schemas.query import QueryRequest, QueryResponse

from app.core.config import get_settings

from app.api.security import query_rate_limit, require_api_key

from app.generation.pipeline import run_rag_pipeline

from app.agents.graph import RequestDeadlineExceeded, run_agentic_rag

logger = logging.getLogger(__name__)

router = APIRouter(

    prefix="/query",

    tags=["Query"]

)

@router.post(

    "",

    response_model=QueryResponse,

    dependencies=[Depends(require_api_key), Depends(query_rate_limit)]

)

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

        # RAG_MODE=agentic (default): LangGraph retrieve -> evaluate ->
        # generate | abstain. RAG_MODE=baseline: deterministic pipeline,
        # kept for evaluation comparisons.

        if get_settings().RAG_MODE == "baseline":

            return run_rag_pipeline(question=question, db=db)

        return run_agentic_rag(question=question, db=db)

    except RequestDeadlineExceeded:

        # Out of time: an operational timeout, not an abstention.

        logger.warning("Agentic request exceeded its deadline")

        raise HTTPException(

            status_code=503,

            detail="The request took too long to process. Please try again.",

            headers={"Retry-After": "5"}

        )

    except Exception:

        # Operational failures (retrieval, evaluator, generation) surface
        # as 500. Abstention is a normal 200 response, never an error.

        logger.exception("RAG pipeline failed")

        raise HTTPException(

            status_code=500,

            detail="Failed to process question."

        )
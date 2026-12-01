import logging

from fastapi import (

    APIRouter,

    UploadFile,

    File,

    Depends,

    HTTPException

)

from sqlalchemy.orm import Session

from app.db.session import get_db

from app.api.security import require_api_key, upload_rate_limit

from app.ingestion.pipeline import ingest_document

from app.api.schemas.document import DocumentUploadResponse

logger = logging.getLogger(__name__)

router = APIRouter(

    prefix="/documents",

    tags=["Documents"]

)

MAX_FILE_SIZE = 10 * 1024 * 1024

@router.post(

    "/upload",

    response_model=DocumentUploadResponse,

    dependencies=[Depends(require_api_key), Depends(upload_rate_limit)]

)

def upload_document(

    file: UploadFile = File(...),

    db: Session = Depends(get_db)

):

    # NUL bytes cannot be stored in PostgreSQL text columns.

    filename = (file.filename or "").replace("\x00", "")

    if not filename.lower().endswith(".pdf"):

        raise HTTPException(

            status_code=400,

            detail="Only PDF files are supported."

        )

    content = file.file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:

        raise HTTPException(

            status_code=413,

            detail="File exceeds the 10 MB limit."

        )

    if not content.startswith(b"%PDF-"):

        raise HTTPException(

            status_code=400,

            detail="Invalid PDF file."

        )

    try:

        return ingest_document(

            filename=filename,

            file_content=content,

            db=db

        )

    except ValueError as error:

        raise HTTPException(

            status_code=422,

            detail=str(error)

        )

    except Exception:

        logger.exception("Document ingestion failed")

        raise HTTPException(

            status_code=500,

            detail="Document ingestion failed."

        )
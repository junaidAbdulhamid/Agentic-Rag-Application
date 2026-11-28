from pydantic import BaseModel

class DocumentUploadResponse(BaseModel):

    document_id: int

    filename: str

    chunks_created: int

    status: str
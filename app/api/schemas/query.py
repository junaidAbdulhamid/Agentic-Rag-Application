from pydantic import BaseModel, Field

class QueryRequest(BaseModel):

    question: str = Field(

        min_length=1,

        max_length=2000

    )

class Source(BaseModel):

    source_id: int

    chunk_id: int

    filename: str

    page_number: int

    similarity: float

class QueryResponse(BaseModel):

    answer: str

    sources: list[Source]
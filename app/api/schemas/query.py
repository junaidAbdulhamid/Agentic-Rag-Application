from typing import Optional

from pydantic import BaseModel, Field, field_validator

class QueryRequest(BaseModel):

    question: str = Field(

        min_length=1,

        max_length=2000

    )

    @field_validator("question")
    @classmethod
    def reject_nul_bytes(cls, value: str) -> str:

        # PostgreSQL text parameters cannot contain NUL bytes.

        if "\x00" in value:

            raise ValueError("Question must not contain NUL characters.")

        return value

class Source(BaseModel):

    source_id: int

    chunk_id: int

    filename: str

    page_number: int

    # Retrieval scores. similarity / keyword_score are None when the chunk
    # was found by only one retriever. These are ranking signals, not
    # calibrated confidence values.

    similarity: Optional[float] = None

    keyword_score: Optional[float] = None

    rrf_score: Optional[float] = None

    rerank_score: Optional[float] = None

class QueryResponse(BaseModel):

    answer: str

    sources: list[Source]
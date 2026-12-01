from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from app.core.config import get_settings

settings = get_settings()

embedding_model = OpenAIEmbeddings(

    model=settings.EMBEDDING_MODEL,

    dimensions=settings.EMBEDDING_DIMENSIONS,

    api_key=SecretStr(settings.OPENAI_API_KEY),

    # Bound how long a slow/hung OpenAI call can hold a request worker.
    timeout=settings.OPENAI_TIMEOUT_SECONDS,

    max_retries=settings.OPENAI_MAX_RETRIES

)

def generate_embeddings(

    chunks: list[dict]

) -> list[list[float]]:

    texts = [

        chunk["content"]

        for chunk in chunks

    ]

    vectors = embedding_model.embed_documents(texts)

    return vectors

def generate_query_embedding(

    query: str

) -> list[float]:

    return embedding_model.embed_query(query)
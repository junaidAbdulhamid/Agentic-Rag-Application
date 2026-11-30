from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from langchain_core.output_parsers import StrOutputParser

from app.core.config import get_settings

from app.generation.prompts import RAG_PROMPT

settings = get_settings()

llm = ChatOpenAI(

    model=settings.LLM_MODEL,

    api_key=SecretStr(settings.OPENAI_API_KEY),

    temperature=0

)

rag_chain = RAG_PROMPT | llm | StrOutputParser()

def generate_answer(

    question: str,

    context: str

) -> str:

    response = rag_chain.invoke({

        "question": question,

        "context": context

    })

    return response
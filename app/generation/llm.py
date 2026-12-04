from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from langchain_core.output_parsers import StrOutputParser

from app.core.config import get_settings

from app.generation.prompts import RAG_PROMPT

settings = get_settings()


def create_chat_model(model_name: str) -> "ChatOpenAI":
    """Deterministic OpenAI chat client with this app's timeout/retry limits.

    Single place where chat clients are configured: generation, agent
    judgments (app/agents/structured.py) and offline evaluation judges
    (app/evaluation/judges.py) all build their clients here.
    """
    # Resolved at call time (not import time) so configuration overrides
    # and test doubles apply to clients created later.
    import langchain_openai

    from app.core import config

    current = config.get_settings()

    return langchain_openai.ChatOpenAI(

        model=model_name,

        api_key=SecretStr(current.OPENAI_API_KEY),

        temperature=0,

        # Bound how long a slow/hung OpenAI call can hold a request worker.
        timeout=current.OPENAI_TIMEOUT_SECONDS,

        max_retries=current.OPENAI_MAX_RETRIES

    )


llm = create_chat_model(settings.LLM_MODEL)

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

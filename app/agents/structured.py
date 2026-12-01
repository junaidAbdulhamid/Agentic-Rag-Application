"""Shared helpers for structured LLM judgments inside graph nodes.

Three nodes ask the LLM for a typed decision (context evaluation, query
rewriting, citation grounding). They all follow the same contract:

    chain = PROMPT | llm.with_structured_output(Schema, include_raw=True)
    parsed = parse_structured(chain.invoke(...), Schema, SomeError)

`include_raw=True` makes LangChain return {"raw", "parsed",
"parsing_error"} instead of raising deep inside the chain, so malformed
output is surfaced explicitly as an operational error (HTTP 500), never
silently converted into a "valid" workflow decision.
"""

from typing import Any, Type, TypeVar

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """An LLM judgment step ran but produced no valid structured result."""


def get_agent_llm():
    """ChatOpenAI used for agent judgments (EVALUATOR_MODEL or LLM_MODEL).

    Reuses the generation client when the model is the same, so all
    timeout/retry settings come from one place.
    """
    from app.core.config import get_settings
    from app.generation.llm import llm as generation_llm

    settings = get_settings()
    model_name = settings.EVALUATOR_MODEL or settings.LLM_MODEL

    if model_name == settings.LLM_MODEL:
        return generation_llm

    from langchain_openai import ChatOpenAI
    from pydantic import SecretStr

    return ChatOpenAI(
        model=model_name,
        api_key=SecretStr(settings.OPENAI_API_KEY),
        temperature=0,
        timeout=settings.OPENAI_TIMEOUT_SECONDS,
        max_retries=settings.OPENAI_MAX_RETRIES
    )


def build_structured_chain(
    prompt: ChatPromptTemplate,
    schema: Type[BaseModel]
) -> Runnable:
    """prompt | llm.with_structured_output(schema, include_raw=True)."""
    return prompt | get_agent_llm().with_structured_output(
        schema,
        include_raw=True
    )


def parse_structured(
    result: Any,
    schema: Type[T],
    error_cls: Type[StructuredOutputError],
    step: str
) -> T:
    """Validate an include_raw result; raise error_cls on anything else."""
    if not isinstance(result, dict):
        raise error_cls(
            f"{step} returned an unexpected result type: "
            f"{type(result).__name__}"
        )

    parsing_error = result.get("parsing_error")
    if parsing_error is not None:
        raise error_cls(
            f"{step} returned malformed structured output."
        ) from parsing_error

    parsed = result.get("parsed")
    if not isinstance(parsed, schema):
        raise error_cls(f"{step} returned no structured result.")

    return parsed

from typing import Optional, TypeVar

from pydantic import BaseModel

from app.services.llm_providers.provider_factory import get_llm_provider


T = TypeVar("T", bound=BaseModel)


# =========================================================
# NORMAL TEXT GENERATION
# =========================================================

def generate_answer(
    prompt: str,
    provider_name: Optional[str] = None,
) -> str:
    """
    Generate a plain-text response using the configured LLM provider.
    """
    provider = get_llm_provider(provider_name=provider_name)
    return provider.generate_answer(prompt)


# =========================================================
# STRUCTURED JSON GENERATION
# =========================================================

def generate_structured_answer(
    prompt: str,
    response_schema: type[T],
    provider_name: Optional[str] = None,
) -> T:
    """
    Generate structured JSON output using a Pydantic response schema
    via the configured LLM provider.
    """
    provider = get_llm_provider(provider_name=provider_name)
    return provider.generate_structured_answer(
        prompt=prompt,
        response_schema=response_schema,
    )

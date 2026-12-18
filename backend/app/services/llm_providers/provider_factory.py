from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import httpx
from dotenv import load_dotenv

from app.services.llm_providers.base_provider import (
    BaseLLMProvider,
    LLMConfigurationError,
)
from app.services.llm_providers.gemini_provider import GeminiProvider
from app.services.llm_providers.grok_provider import GrokProvider
from app.services.llm_providers.huggingface_provider import HuggingFaceProvider
from app.services.llm_providers.openrouter_provider import OpenRouterProvider


SUPPORTED_PROVIDERS = ("gemini", "openrouter", "huggingface", "grok")
BACKEND_ENV_PATH = Path(__file__).resolve().parents[3] / ".env"


def get_llm_provider(
    provider_name: Optional[str] = None,
    *,
    http_client: Optional[httpx.Client] = None,
    gemini_client: Optional[Any] = None,
    max_retries: int = 2,
    retry_delay: float = 0.5,
) -> BaseLLMProvider:
    """Instantiate the configured LLM provider from environment variables."""
    load_dotenv()
    if BACKEND_ENV_PATH.exists():
        load_dotenv(dotenv_path=BACKEND_ENV_PATH)

    selected = (
        provider_name
        if provider_name is not None
        else os.getenv("LLM_PROVIDER", "gemini")
    )
    normalized = (selected or "gemini").strip().lower()

    if normalized == "gemini":
        use_rest = os.getenv("GEMINI_USE_REST", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        return GeminiProvider(
            api_key=os.getenv("GEMINI_API_KEY"),
            model_name=os.getenv("GEMINI_MODEL"),
            base_url=os.getenv("GEMINI_BASE_URL"),
            client=gemini_client,
            http_client=http_client,
            use_rest=use_rest,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )

    if normalized == "openrouter":
        return OpenRouterProvider(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            model_name=os.getenv("OPENROUTER_MODEL"),
            base_url=os.getenv("OPENROUTER_BASE_URL"),
            max_retries=max_retries,
            retry_delay=retry_delay,
            http_client=http_client,
        )

    if normalized == "huggingface":
        return HuggingFaceProvider(
            api_key=os.getenv("HF_TOKEN"),
            model_name=os.getenv("HF_MODEL"),
            base_url=os.getenv("HF_BASE_URL"),
            max_retries=max_retries,
            retry_delay=retry_delay,
            http_client=http_client,
        )

    if normalized == "grok":
        return GrokProvider(
            api_key=os.getenv("XAI_API_KEY"),
            model_name=os.getenv("XAI_MODEL"),
            base_url=os.getenv("XAI_BASE_URL"),
            max_retries=max_retries,
            retry_delay=retry_delay,
            http_client=http_client,
        )

    raise LLMConfigurationError(
        f"Unsupported LLM_PROVIDER '{selected}'. "
        f"Supported providers: {', '.join(SUPPORTED_PROVIDERS)}."
    )

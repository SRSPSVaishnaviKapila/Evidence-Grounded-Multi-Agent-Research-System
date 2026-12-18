from __future__ import annotations

from typing import Optional

import httpx

from app.services.llm_providers.base_provider import (
    LLMConfigurationError,
    OpenAICompatibleProvider,
)


DEFAULT_XAI_BASE_URL = "https://api.x.ai/v1"


class GrokProvider(OpenAICompatibleProvider):
    """Optional xAI Grok provider using its OpenAI-compatible Chat Completions API."""

    def __init__(
        self,
        api_key: Optional[str],
        model_name: Optional[str],
        base_url: Optional[str] = None,
        *,
        timeout: float = 60.0,
        max_retries: int = 2,
        retry_delay: float = 0.5,
        http_client: Optional[httpx.Client] = None,
    ):
        cleaned_key = (api_key or "").strip()
        if not cleaned_key:
            raise LLMConfigurationError(
                "XAI_API_KEY is missing from environment configuration."
            )

        resolved_model = (model_name or "").strip()
        if not resolved_model:
            raise LLMConfigurationError(
                "XAI_MODEL is missing from environment configuration. "
                "Set XAI_MODEL to a valid xAI Grok model ID."
            )

        resolved_base = (base_url or "").strip() or DEFAULT_XAI_BASE_URL

        super().__init__(
            provider_name="Grok",
            api_key=cleaned_key,
            model_name=resolved_model,
            base_url=resolved_base,
            timeout=timeout,
            max_retries=max_retries,
            retry_delay=retry_delay,
            http_client=http_client,
        )

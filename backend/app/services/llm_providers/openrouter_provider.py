from __future__ import annotations

from typing import Optional

import httpx

from app.services.llm_providers.base_provider import (
    LLMConfigurationError,
    OpenAICompatibleProvider,
)


DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "openrouter/free"


class OpenRouterProvider(OpenAICompatibleProvider):
    """OpenRouter provider using its OpenAI-compatible Chat Completions API."""

    def __init__(
        self,
        api_key: Optional[str],
        model_name: Optional[str] = None,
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
                "OPENROUTER_API_KEY is missing from environment configuration."
            )

        resolved_model = (model_name or "").strip() or DEFAULT_OPENROUTER_MODEL
        resolved_base = (base_url or "").strip() or DEFAULT_OPENROUTER_BASE_URL

        super().__init__(
            provider_name="OpenRouter",
            api_key=cleaned_key,
            model_name=resolved_model,
            base_url=resolved_base,
            extra_headers={
                "HTTP-Referer": "https://github.com/SRSPSVaishnaviKapila/Evidence-Grounded-Multi-Agent-Research-System",
                "X-Title": "Evidence-Grounded Multi-Agent Research System",
            },
            timeout=timeout,
            max_retries=max_retries,
            retry_delay=retry_delay,
            http_client=http_client,
        )

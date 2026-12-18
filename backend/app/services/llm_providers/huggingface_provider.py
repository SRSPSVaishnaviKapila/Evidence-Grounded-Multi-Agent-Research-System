from __future__ import annotations

from typing import Optional

import httpx

from app.services.llm_providers.base_provider import (
    LLMConfigurationError,
    OpenAICompatibleProvider,
)


DEFAULT_HF_BASE_URL = "https://router.huggingface.co/v1"


class HuggingFaceProvider(OpenAICompatibleProvider):
    """Hugging Face Inference Providers chat-completion adapter."""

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
                "HF_TOKEN is missing from environment configuration."
            )

        resolved_model = (model_name or "").strip()
        if not resolved_model:
            raise LLMConfigurationError(
                "HF_MODEL is missing from environment configuration. "
                "Set HF_MODEL to a compatible instruction/chat model ID."
            )

        resolved_base = (base_url or "").strip() or DEFAULT_HF_BASE_URL

        super().__init__(
            provider_name="HuggingFace",
            api_key=cleaned_key,
            model_name=resolved_model,
            base_url=resolved_base,
            timeout=timeout,
            max_retries=max_retries,
            retry_delay=retry_delay,
            http_client=http_client,
        )

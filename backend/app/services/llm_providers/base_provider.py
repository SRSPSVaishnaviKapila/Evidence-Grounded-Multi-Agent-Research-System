from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Iterable, Optional, TypeVar

import httpx
from pydantic import BaseModel, ValidationError


T = TypeVar("T", bound=BaseModel)


class LLMConfigurationError(ValueError):
    """Raised when the selected LLM provider or its configuration is invalid."""


class LLMProviderError(RuntimeError):
    """Base runtime error for all LLM provider failures."""


class LLMAuthenticationError(LLMProviderError):
    """Raised when the provider rejects the configured API key or token."""


class LLMQuotaExceededError(LLMProviderError):
    """Raised when provider credits or quota have been exhausted."""


class LLMRateLimitError(LLMProviderError):
    """Raised when the provider returns HTTP 429 rate limiting."""


class LLMModelUnavailableError(LLMProviderError):
    """Raised when the configured model is unavailable or unsupported."""


class LLMTimeoutError(LLMProviderError):
    """Raised when an LLM API request times out."""


class LLMConnectionError(LLMProviderError):
    """Raised when an LLM API request fails due to network connectivity."""


class LLMInvalidResponseError(LLMProviderError):
    """Raised when the provider returns malformed or schema-invalid output."""


class LLMEmptyResponseError(LLMProviderError):
    """Raised when the provider returns an empty response."""


def sanitize_error_message(
    message: str,
    secrets: Iterable[Optional[str]] = ()
) -> str:
    """Redact API keys, bearer tokens, and key query parameters from errors."""
    cleaned = str(message or "")
    for secret in secrets:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = re.sub(
        r"(Bearer\s+)[A-Za-z0-9._\-+/=]+",
        r"\1[REDACTED]",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"([?&](?:key|api_key|token)=)[^&\s]+",
        r"\1[REDACTED]",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    fence_match = re.match(
        r"^```(?:json)?\s*\n?(.*?)\n?```$",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence_match:
        return fence_match.group(1).strip()
    return text


def _extract_json_substring(raw_text: str) -> Optional[str]:
    text = _strip_code_fences(raw_text)
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end != -1 and end > start:
            return text[start : end + 1]
    return None


def parse_structured_json(
    raw_text: Optional[str],
    response_schema: type[T],
    provider_name: str,
) -> T:
    """Parse and validate provider text output against a Pydantic schema."""
    if not raw_text or not raw_text.strip():
        raise LLMEmptyResponseError(
            f"{provider_name} returned an empty response."
        )

    candidates = [raw_text.strip(), _strip_code_fences(raw_text)]
    extracted = _extract_json_substring(raw_text)
    if extracted and extracted not in candidates:
        candidates.append(extracted)

    last_error: Optional[Exception] = None
    for candidate in candidates:
        try:
            return response_schema.model_validate_json(candidate)
        except ValidationError as exc:
            last_error = exc
            try:
                parsed_obj = json.loads(candidate)
                return response_schema.model_validate(parsed_obj)
            except (ValueError, ValidationError) as inner_exc:
                last_error = inner_exc

    raise LLMInvalidResponseError(
        f"{provider_name} returned invalid structured JSON: {last_error}"
    )


def build_structured_json_messages(
    prompt: str,
    response_schema: type[BaseModel],
) -> list[dict[str, str]]:
    """Build chat messages enforcing JSON output without altering the prompt."""
    schema_json = json.dumps(
        response_schema.model_json_schema(),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    system_instruction = (
        "You must respond with ONLY valid JSON that conforms strictly to the "
        "following JSON Schema. Do not wrap the response in markdown code "
        "fences and do not include any explanatory text outside the JSON.\n"
        f"JSON Schema: {schema_json}"
    )
    return [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": prompt},
    ]


class BaseLLMProvider(ABC):
    """Common interface implemented by all LLM API providers."""

    provider_name: str = "base"

    def __init__(self, model_name: str):
        self.model_name = model_name

    @abstractmethod
    def generate_answer(self, prompt: str) -> str:
        """Generate a plain-text response for the given prompt."""

    @abstractmethod
    def generate_structured_answer(
        self,
        prompt: str,
        response_schema: type[T],
    ) -> T:
        """Generate a response validated against a Pydantic response schema."""


class OpenAICompatibleProvider(BaseLLMProvider):
    """Shared Chat Completions client for OpenAI-compatible LLM APIs."""

    def __init__(
        self,
        *,
        provider_name: str,
        api_key: str,
        model_name: str,
        base_url: str,
        extra_headers: Optional[dict[str, str]] = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        retry_delay: float = 0.5,
        http_client: Optional[httpx.Client] = None,
    ):
        super().__init__(model_name=model_name)
        self.provider_name = provider_name
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.extra_headers = extra_headers or {}
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._external_client = http_client

    def _endpoint_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.extra_headers,
        }

    def _extract_error_detail(self, response: httpx.Response) -> str:
        try:
            payload = response.json()
            if isinstance(payload, dict):
                error_obj = payload.get("error")
                if isinstance(error_obj, dict):
                    msg = error_obj.get("message") or error_obj.get("code")
                    if msg:
                        return sanitize_error_message(str(msg), [self.api_key])
                elif error_obj:
                    return sanitize_error_message(
                        str(error_obj), [self.api_key]
                    )
                if payload.get("message"):
                    return sanitize_error_message(
                        str(payload["message"]), [self.api_key]
                    )
        except ValueError:
            pass
        text = (response.text or "").strip()
        if text:
            return sanitize_error_message(text[:300], [self.api_key])
        return f"HTTP {response.status_code}"

    def _raise_for_status(self, response: httpx.Response) -> None:
        status = response.status_code
        detail = self._extract_error_detail(response)
        lowered = detail.lower()

        if status == 401:
            raise LLMAuthenticationError(
                f"{self.provider_name} API key invalid or rejected (HTTP 401): "
                f"{detail}"
            )
        if status == 403:
            raise LLMAuthenticationError(
                f"{self.provider_name} API access restricted (HTTP 403): "
                f"{detail}"
            )
        if status == 402:
            raise LLMQuotaExceededError(
                f"{self.provider_name} insufficient credits or quota: {detail}"
            )
        if status == 429:
            raise LLMRateLimitError(
                f"{self.provider_name} API quota or rate limit exceeded "
                f"(HTTP 429): {detail}"
            )
        if status == 404:
            raise LLMModelUnavailableError(
                f"{self.provider_name} model or endpoint unavailable "
                f"(HTTP 404) for '{self.model_name}': {detail}"
            )
        if status in (400, 422):
            if any(
                token in lowered
                for token in (
                    "model",
                    "not found",
                    "does not exist",
                    "no endpoints",
                    "unavailable",
                    "unsupported",
                )
            ):
                raise LLMModelUnavailableError(
                    f"{self.provider_name} model error for '{self.model_name}': "
                    f"{detail}"
                )
            raise LLMProviderError(
                f"{self.provider_name} rejected request ({status}): {detail}"
            )
        if status >= 500:
            raise LLMProviderError(
                f"{self.provider_name} service unavailable ({status}): {detail}"
            )
        raise LLMProviderError(
            f"{self.provider_name} request failed ({status}): {detail}"
        )

    def _sleep_before_retry(
        self,
        attempt: int,
        response: Optional[httpx.Response] = None,
    ) -> None:
        if self.retry_delay <= 0:
            return
        delay = self.retry_delay * (2 ** attempt)
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    delay = min(float(retry_after), 2.0)
                except ValueError:
                    pass
        time.sleep(delay)

    def _post_chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = self._endpoint_url()
        headers = self._headers()
        owns_client = self._external_client is None
        client = self._external_client or httpx.Client(
            timeout=httpx.Timeout(self.timeout)
        )

        try:
            for attempt in range(self.max_retries + 1):
                try:
                    response = client.post(url, headers=headers, json=payload)
                except httpx.TimeoutException as exc:
                    if attempt < self.max_retries:
                        self._sleep_before_retry(attempt)
                        continue
                    safe = sanitize_error_message(str(exc), [self.api_key])
                    raise LLMTimeoutError(
                        f"{self.provider_name} request timed out: {safe}"
                    ) from exc
                except httpx.HTTPError as exc:
                    if attempt < self.max_retries:
                        self._sleep_before_retry(attempt)
                        continue
                    safe = sanitize_error_message(str(exc), [self.api_key])
                    raise LLMConnectionError(
                        f"Unable to connect to {self.provider_name} provider: "
                        f"{safe}"
                    ) from exc

                if response.status_code in (429, 500, 502, 503, 504):
                    if attempt < self.max_retries:
                        self._sleep_before_retry(attempt, response=response)
                        continue
                if response.status_code >= 400:
                    self._raise_for_status(response)

                try:
                    data = response.json()
                except ValueError as exc:
                    raise LLMInvalidResponseError(
                        f"{self.provider_name} returned non-JSON response."
                    ) from exc

                if not isinstance(data, dict):
                    raise LLMInvalidResponseError(
                        f"{self.provider_name} returned unexpected payload type."
                    )
                if "error" in data and data["error"]:
                    err_msg = sanitize_error_message(
                        str(data["error"]), [self.api_key]
                    )
                    raise LLMProviderError(
                        f"{self.provider_name} returned error: {err_msg}"
                    )
                return data
        finally:
            if owns_client:
                client.close()

        raise LLMProviderError(
            f"{self.provider_name} request failed after retries."
        )

    def _extract_message_text(self, data: dict[str, Any]) -> str:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMEmptyResponseError(
                f"{self.provider_name} returned no choices."
            )
        first = choices[0]
        if not isinstance(first, dict):
            raise LLMInvalidResponseError(
                f"{self.provider_name} returned an invalid choice structure."
            )
        message = first.get("message")
        if not isinstance(message, dict):
            raise LLMInvalidResponseError(
                f"{self.provider_name} choice is missing message."
            )
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(str(part.get("text") or ""))
                elif isinstance(part, str):
                    parts.append(part)
            content = "\n".join(parts)

        if not isinstance(content, str) or not content.strip():
            raise LLMEmptyResponseError(
                f"{self.provider_name} returned an empty response."
            )
        return content.strip()

    def generate_answer(self, prompt: str) -> str:
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
        }
        data = self._post_chat_completions(payload)
        return self._extract_message_text(data)

    def generate_structured_answer(
        self,
        prompt: str,
        response_schema: type[T],
    ) -> T:
        messages = build_structured_json_messages(prompt, response_schema)
        base_payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.1,
        }

        payload_attempts: list[dict[str, Any]] = [
            {
                **base_payload,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_schema.__name__,
                        "schema": response_schema.model_json_schema(),
                    },
                },
            },
            {
                **base_payload,
                "response_format": {"type": "json_object"},
            },
            base_payload,
        ]

        last_error: Optional[Exception] = None
        for index, payload in enumerate(payload_attempts):
            try:
                data = self._post_chat_completions(payload)
                text = self._extract_message_text(data)
                return parse_structured_json(
                    text, response_schema, self.provider_name
                )
            except LLMProviderError as exc:
                # Fall back only when the provider explicitly rejects
                # response_format / json_schema capabilities on this model.
                is_format_rejection = (
                    index < len(payload_attempts) - 1
                    and isinstance(exc, (LLMProviderError,))
                    and not isinstance(
                        exc,
                        (
                            LLMAuthenticationError,
                            LLMQuotaExceededError,
                            LLMRateLimitError,
                            LLMTimeoutError,
                            LLMConnectionError,
                            LLMEmptyResponseError,
                            LLMInvalidResponseError,
                        ),
                    )
                    and any(
                        token in str(exc).lower()
                        for token in (
                            "response_format",
                            "json_schema",
                            "json_object",
                            "structured",
                            "schema",
                        )
                    )
                )
                if is_format_rejection:
                    last_error = exc
                    continue
                raise

        if last_error:
            raise last_error
        raise LLMProviderError(
            f"{self.provider_name} failed to generate structured output."
        )

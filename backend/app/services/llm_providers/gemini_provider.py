from __future__ import annotations

import json
import time
from typing import Any, Callable, Optional, TypeVar

import httpx
from google import genai
from google.genai import _transformers, errors, types
from pydantic import BaseModel

from app.services.llm_providers.base_provider import (
    BaseLLMProvider,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMConnectionError,
    LLMEmptyResponseError,
    LLMInvalidResponseError,
    LLMModelUnavailableError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    parse_structured_json,
    sanitize_error_message,
)


T = TypeVar("T", bound=BaseModel)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


def _clean_api_key(raw_key: Optional[str]) -> str:
    cleaned = (raw_key or "").strip()
    if (
        len(cleaned) >= 2
        and cleaned[0] == cleaned[-1]
        and cleaned[0] in ('"', "'")
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _build_gemini_response_schema(
    response_schema: type[BaseModel],
) -> Optional[dict[str, Any]]:
    """Convert a Pydantic model into Gemini REST generationConfig.responseSchema."""
    try:
        schema_obj = _transformers.t_schema(None, response_schema)
        if schema_obj is not None:
            return schema_obj.model_dump(by_alias=True, exclude_none=True)
    except Exception:
        return None
    return None


class GeminiProvider(BaseLLMProvider):
    """Google Gemini provider supporting the google-genai SDK and official REST API."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: Optional[str],
        model_name: Optional[str] = None,
        *,
        base_url: Optional[str] = None,
        client: Optional[Any] = None,
        http_client: Optional[httpx.Client] = None,
        use_rest: bool = False,
        timeout: float = 60.0,
        max_retries: int = 2,
        retry_delay: float = 0.5,
    ):
        cleaned_key = _clean_api_key(api_key)
        if not cleaned_key and client is None:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is missing from environment configuration."
            )
        if cleaned_key.startswith("{") and client is None:
            raise LLMConfigurationError(
                "GEMINI_API_KEY appears to be a JSON credential rather than "
                "a Gemini API key."
            )
        if cleaned_key.startswith("ya29.") and client is None:
            raise LLMConfigurationError(
                "GEMINI_API_KEY appears to be an OAuth access token ('ya29.') "
                "rather than a Gemini API key."
            )

        resolved_model = (model_name or "").strip() or DEFAULT_GEMINI_MODEL
        super().__init__(model_name=resolved_model)
        self.api_key = cleaned_key
        self.base_url = (base_url or "").strip().rstrip("/") or DEFAULT_GEMINI_BASE_URL
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._has_injected_sdk_client = client is not None
        self._external_http_client = http_client
        self.use_rest = bool(use_rest or http_client is not None)
        self.client = (
            client
            if client is not None
            else (None if self.use_rest else genai.Client(api_key=cleaned_key))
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

    def _map_client_error(self, error: errors.ClientError) -> LLMProviderError:
        code = getattr(error, "code", None)
        safe_msg = sanitize_error_message(str(error), [self.api_key])
        lowered = safe_msg.lower()

        if code == 401 or any(
            token in lowered
            for token in (
                "api_key_invalid",
                "api key not valid",
                "access_token_type_unsupported",
                "unauthenticated",
            )
        ):
            return LLMAuthenticationError(
                f"Gemini API key invalid or rejected (HTTP 401): {safe_msg}"
            )
        if code == 403 or "permission_denied" in lowered or "permission denied" in lowered:
            return LLMAuthenticationError(
                f"Gemini API access restricted (HTTP 403): {safe_msg}"
            )
        if code == 429 or "resource_exhausted" in lowered or "quota" in lowered:
            return LLMRateLimitError(
                f"Gemini API quota or rate limit exceeded (HTTP 429): {safe_msg}"
            )
        if code == 404 or "not found" in lowered or "unsupported" in lowered:
            return LLMModelUnavailableError(
                f"Gemini model or endpoint unavailable (HTTP 404) for "
                f"'{self.model_name}': {safe_msg}"
            )
        return LLMProviderError(f"Gemini request rejected: {safe_msg}")

    def _execute_sdk_with_retries(self, operation: Callable[[], Any]) -> Any:
        for attempt in range(self.max_retries + 1):
            try:
                return operation()
            except errors.ClientError as error:
                code = getattr(error, "code", None)
                if code == 429 and attempt < self.max_retries:
                    self._sleep_before_retry(attempt)
                    continue
                raise self._map_client_error(error) from error
            except errors.ServerError as error:
                if attempt < self.max_retries:
                    self._sleep_before_retry(attempt)
                    continue
                safe_msg = sanitize_error_message(str(error), [self.api_key])
                raise LLMProviderError(
                    f"Gemini service unavailable: {safe_msg}"
                ) from error
            except httpx.TimeoutException as error:
                if attempt < self.max_retries:
                    self._sleep_before_retry(attempt)
                    continue
                safe_msg = sanitize_error_message(str(error), [self.api_key])
                raise LLMTimeoutError(
                    f"Gemini request timed out: {safe_msg}"
                ) from error
            except httpx.HTTPError as error:
                if attempt < self.max_retries:
                    self._sleep_before_retry(attempt)
                    continue
                safe_msg = sanitize_error_message(str(error), [self.api_key])
                raise LLMConnectionError(
                    f"Unable to connect to Gemini provider: {safe_msg}"
                ) from error
            except OSError as error:
                if attempt < self.max_retries:
                    self._sleep_before_retry(attempt)
                    continue
                safe_msg = sanitize_error_message(str(error), [self.api_key])
                raise LLMConnectionError(
                    f"Unable to connect to Gemini provider: {safe_msg}"
                ) from error

        raise LLMProviderError("Gemini request failed after retries.")

    def _rest_endpoint_url(self) -> str:
        model_id = self.model_name.removeprefix("models/")
        return f"{self.base_url}/models/{model_id}:generateContent"

    def _rest_headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

    def _extract_rest_error_detail(self, response: httpx.Response) -> str:
        try:
            payload = response.json()
            if isinstance(payload, dict):
                error_obj = payload.get("error")
                if isinstance(error_obj, dict):
                    parts = [
                        str(error_obj.get(k))
                        for k in ("status", "message")
                        if error_obj.get(k)
                    ]
                    if parts:
                        return sanitize_error_message(
                            " - ".join(parts), [self.api_key]
                        )
        except ValueError:
            pass
        text = (response.text or "").strip()
        if text:
            return sanitize_error_message(text[:300], [self.api_key])
        return f"HTTP {response.status_code}"

    def _raise_for_rest_status(self, response: httpx.Response) -> None:
        status = response.status_code
        detail = self._extract_rest_error_detail(response)
        lowered = detail.lower()

        if status == 401:
            raise LLMAuthenticationError(
                f"Gemini API key invalid or rejected (HTTP 401): {detail}"
            )
        if status == 403:
            raise LLMAuthenticationError(
                f"Gemini API access restricted (HTTP 403): {detail}"
            )
        if status == 429:
            raise LLMRateLimitError(
                f"Gemini API quota or rate limit exceeded (HTTP 429): {detail}"
            )
        if status == 404:
            raise LLMModelUnavailableError(
                f"Gemini model or endpoint unavailable (HTTP 404) for "
                f"'{self.model_name}': {detail}"
            )
        if status in (400, 422):
            if any(
                token in lowered
                for token in ("model", "not found", "unsupported")
            ):
                raise LLMModelUnavailableError(
                    f"Gemini model '{self.model_name}' unavailable: {detail}"
                )
            raise LLMProviderError(
                f"Gemini rejected request ({status}): {detail}"
            )
        if status >= 500:
            raise LLMProviderError(
                f"Gemini service unavailable ({status}): {detail}"
            )
        raise LLMProviderError(
            f"Gemini request failed ({status}): {detail}"
        )

    def _post_rest_generate_content(
        self, payload: dict[str, Any]
    ) -> dict[str, Any]:
        url = self._rest_endpoint_url()
        headers = self._rest_headers()
        owns_client = self._external_http_client is None
        client = self._external_http_client or httpx.Client(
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
                        f"Gemini request timed out: {safe}"
                    ) from exc
                except httpx.HTTPError as exc:
                    if attempt < self.max_retries:
                        self._sleep_before_retry(attempt)
                        continue
                    safe = sanitize_error_message(str(exc), [self.api_key])
                    raise LLMConnectionError(
                        f"Unable to connect to Gemini provider: {safe}"
                    ) from exc

                if response.status_code in (429, 500, 502, 503, 504):
                    if attempt < self.max_retries:
                        self._sleep_before_retry(attempt, response=response)
                        continue
                if response.status_code >= 400:
                    self._raise_for_rest_status(response)

                try:
                    data = response.json()
                except ValueError as exc:
                    raise LLMInvalidResponseError(
                        "Gemini returned non-JSON response."
                    ) from exc

                if not isinstance(data, dict):
                    raise LLMInvalidResponseError(
                        "Gemini returned unexpected payload type."
                    )
                return data
        finally:
            if owns_client:
                client.close()

        raise LLMProviderError("Gemini request failed after retries.")

    @staticmethod
    def _extract_rest_text(data: dict[str, Any]) -> str:
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            return ""
        first = candidates[0]
        if not isinstance(first, dict):
            return ""
        content = first.get("content")
        if not isinstance(content, dict):
            return ""
        parts = content.get("parts")
        if not isinstance(parts, list):
            return ""
        texts = [
            str(part["text"])
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        return "".join(texts).strip()

    def _rest_generate_answer(self, prompt: str) -> str:
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}]
        }
        data = self._post_rest_generate_content(payload)
        text = self._extract_rest_text(data)
        return text if text else "No answer was generated."

    def _rest_generate_structured_answer(
        self,
        prompt: str,
        response_schema: type[T],
    ) -> T:
        base_contents = [{"role": "user", "parts": [{"text": prompt}]}]
        gemini_schema = _build_gemini_response_schema(response_schema)
        attempts: list[dict[str, Any]] = []

        if gemini_schema is not None:
            attempts.append({
                "contents": base_contents,
                "generationConfig": {
                    "temperature": 0.1,
                    "responseMimeType": "application/json",
                    "responseSchema": gemini_schema,
                },
            })

        schema_json = json.dumps(
            response_schema.model_json_schema(),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        attempts.append({
            "systemInstruction": {
                "parts": [{
                    "text": (
                        "Respond with ONLY valid JSON conforming strictly to "
                        f"this JSON Schema: {schema_json}"
                    )
                }]
            },
            "contents": base_contents,
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        })

        last_error: Optional[Exception] = None
        for index, payload in enumerate(attempts):
            try:
                data = self._post_rest_generate_content(payload)
                text = self._extract_rest_text(data)
                if not text:
                    raise LLMEmptyResponseError(
                        "Gemini returned an empty response."
                    )
                return parse_structured_json(text, response_schema, "Gemini")
            except LLMProviderError as exc:
                is_schema_rejection = (
                    index < len(attempts) - 1
                    and not isinstance(
                        exc,
                        (
                            LLMAuthenticationError,
                            LLMRateLimitError,
                            LLMTimeoutError,
                            LLMConnectionError,
                            LLMEmptyResponseError,
                            LLMInvalidResponseError,
                        ),
                    )
                    and "schema" in str(exc).lower()
                )
                if is_schema_rejection:
                    last_error = exc
                    continue
                raise

        if last_error:
            raise last_error
        raise LLMProviderError("Gemini REST structured generation failed.")

    @staticmethod
    def _should_fallback_to_rest(error: LLMAuthenticationError) -> bool:
        lowered = str(error).lower()
        return any(
            token in lowered
            for token in (
                "access_token_type_unsupported",
                "api_key_invalid",
                "api key not valid",
                "http 401",
            )
        )

    def generate_answer(self, prompt: str) -> str:
        if self.use_rest:
            return self._rest_generate_answer(prompt)

        try:
            response = self._execute_sdk_with_retries(
                lambda: self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                )
            )
        except LLMAuthenticationError as sdk_err:
            if (
                not self._has_injected_sdk_client
                and self._should_fallback_to_rest(sdk_err)
            ):
                return self._rest_generate_answer(prompt)
            raise

        if getattr(response, "text", None) and response.text.strip():
            return response.text.strip()

        return "No answer was generated."

    def generate_structured_answer(
        self,
        prompt: str,
        response_schema: type[T],
    ) -> T:
        if self.use_rest:
            return self._rest_generate_structured_answer(
                prompt, response_schema
            )

        try:
            response = self._execute_sdk_with_retries(
                lambda: self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        temperature=0.1,
                    ),
                )
            )
        except LLMAuthenticationError as sdk_err:
            if (
                not self._has_injected_sdk_client
                and self._should_fallback_to_rest(sdk_err)
            ):
                return self._rest_generate_structured_answer(
                    prompt, response_schema
                )
            raise

        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            if isinstance(parsed, response_schema):
                return parsed
            return response_schema.model_validate(parsed)

        raw_text = getattr(response, "text", None)
        if raw_text and raw_text.strip():
            return parse_structured_json(
                raw_text, response_schema, "Gemini"
            )

        raise LLMEmptyResponseError("Gemini returned an empty response.")

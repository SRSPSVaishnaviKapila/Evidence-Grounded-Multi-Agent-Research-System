import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from google.genai import errors as genai_errors
from pydantic import BaseModel

from app.agents.paper_analysis_agent import PaperAnalysisOutput
from app.services import llm_service
from app.services.llm_providers import (
    GeminiProvider,
    GrokProvider,
    HuggingFaceProvider,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMConnectionError,
    LLMEmptyResponseError,
    LLMInvalidResponseError,
    LLMModelUnavailableError,
    LLMQuotaExceededError,
    LLMRateLimitError,
    LLMTimeoutError,
    OpenRouterProvider,
    get_llm_provider,
)
from app.services.rag_service import answer_question


class SampleSchema(BaseModel):
    summary: str
    score: float


def _chat_completion_payload(content):
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


class ProviderFactoryTests(unittest.TestCase):
    def test_defaults_to_gemini_provider(self):
        env = {
            "LLM_PROVIDER": "",
            "GEMINI_API_KEY": "fake-gemini-key",
            "GEMINI_MODEL": "",
        }
        with patch.dict(os.environ, env, clear=False):
            with patch(
                "app.services.llm_providers.gemini_provider.genai.Client"
            ) as mock_client:
                provider = get_llm_provider()
        self.assertIsInstance(provider, GeminiProvider)
        self.assertEqual(provider.model_name, "gemini-2.5-flash")
        mock_client.assert_called_once_with(api_key="fake-gemini-key")

    def test_selects_openrouter_huggingface_and_grok(self):
        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "openrouter",
                "OPENROUTER_API_KEY": "sk-or-test",
                "OPENROUTER_MODEL": "",
            },
            clear=False,
        ):
            or_provider = get_llm_provider()
        self.assertIsInstance(or_provider, OpenRouterProvider)
        self.assertEqual(or_provider.model_name, "openrouter/free")

        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "HuggingFace",
                "HF_TOKEN": "hf_test_token",
                "HF_MODEL": "meta-llama/Llama-3.1-8B-Instruct",
                "HF_BASE_URL": "https://router.huggingface.co/v1",
            },
            clear=False,
        ):
            hf_provider = get_llm_provider()
        self.assertIsInstance(hf_provider, HuggingFaceProvider)
        self.assertEqual(
            hf_provider.model_name, "meta-llama/Llama-3.1-8B-Instruct"
        )

        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "grok",
                "XAI_API_KEY": "xai-test-key",
                "XAI_MODEL": "grok-3-mini",
            },
            clear=False,
        ):
            grok_provider = get_llm_provider()
        self.assertIsInstance(grok_provider, GrokProvider)
        self.assertEqual(grok_provider.model_name, "grok-3-mini")

    def test_unsupported_provider_raises_configuration_error(self):
        with patch.dict(
            os.environ, {"LLM_PROVIDER": "unknown_provider"}, clear=False
        ):
            with self.assertRaises(LLMConfigurationError):
                get_llm_provider()

    def test_missing_api_keys_raise_clear_configuration_errors(self):
        cases = [
            ("gemini", {"GEMINI_API_KEY": ""}),
            ("openrouter", {"OPENROUTER_API_KEY": ""}),
            (
                "huggingface",
                {"HF_TOKEN": "", "HF_MODEL": "meta-llama/Llama-3.1-8B-Instruct"},
            ),
            (
                "huggingface",
                {"HF_TOKEN": "hf_token", "HF_MODEL": ""},
            ),
            ("grok", {"XAI_API_KEY": "", "XAI_MODEL": "grok-3-mini"}),
            ("grok", {"XAI_API_KEY": "xai_key", "XAI_MODEL": ""}),
        ]
        for provider_name, env_overrides in cases:
            with self.subTest(provider=provider_name, env=env_overrides):
                with patch.dict(
                    os.environ,
                    {"LLM_PROVIDER": provider_name, **env_overrides},
                    clear=False,
                ):
                    with self.assertRaises(LLMConfigurationError):
                        get_llm_provider()

    def test_non_gemini_provider_does_not_initialize_gemini_or_mix_keys(self):
        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "openrouter",
                "GEMINI_API_KEY": "",
                "OPENROUTER_API_KEY": "sk-or-only-key",
                "OPENROUTER_MODEL": "openrouter/free",
            },
            clear=False,
        ):
            with patch(
                "app.services.llm_providers.gemini_provider.genai.Client"
            ) as mock_gemini:
                provider = get_llm_provider()
        mock_gemini.assert_not_called()
        self.assertIsInstance(provider, OpenRouterProvider)
        self.assertEqual(provider.api_key, "sk-or-only-key")

    def test_gemini_strips_quotes_and_ignores_stale_google_api_key(self):
        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "gemini",
                "GEMINI_API_KEY": '  "AIzaCleanKey123"\n',
                "GOOGLE_API_KEY": "stale-google-key",
                "GEMINI_MODEL": "gemini-2.5-flash",
            },
            clear=False,
        ):
            with patch(
                "app.services.llm_providers.gemini_provider.genai.Client"
            ) as mock_client:
                provider = get_llm_provider()
        mock_client.assert_called_once_with(api_key="AIzaCleanKey123")
        self.assertEqual(provider.api_key, "AIzaCleanKey123")


class GeminiProviderTests(unittest.TestCase):
    def test_generate_answer_and_empty_fallback(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(
            text="  Grounded answer [P1_C1].  "
        )
        provider = GeminiProvider(
            api_key="secret-gemini-key", client=mock_client, retry_delay=0.0
        )
        self.assertEqual(
            provider.generate_answer("What is the objective?"),
            "Grounded answer [P1_C1].",
        )

        mock_client.models.generate_content.return_value = SimpleNamespace(
            text=""
        )
        self.assertEqual(
            provider.generate_answer("Empty?"), "No answer was generated."
        )

    def test_generate_structured_answer_parsed_and_json_fallback(self):
        mock_client = MagicMock()
        expected = SampleSchema(summary="Detected pneumonia", score=0.92)
        mock_client.models.generate_content.return_value = SimpleNamespace(
            parsed=expected, text=None
        )
        provider = GeminiProvider(
            api_key="secret-gemini-key", client=mock_client, retry_delay=0.0
        )
        result = provider.generate_structured_answer("Analyze", SampleSchema)
        self.assertEqual(result, expected)

        mock_client.models.generate_content.return_value = SimpleNamespace(
            parsed=None,
            text='{"summary": "JSON fallback", "score": 0.75}',
        )
        fallback = provider.generate_structured_answer("Analyze", SampleSchema)
        self.assertEqual(fallback.summary, "JSON fallback")
        self.assertEqual(fallback.score, 0.75)

    def test_gemini_rejects_oauth_and_json_credentials_early(self):
        with self.assertRaises(LLMConfigurationError):
            GeminiProvider(api_key="ya29.a0AfH6SMFakeOAuthToken")
        with self.assertRaises(LLMConfigurationError):
            GeminiProvider(api_key='{"type": "service_account"}')

    def test_gemini_error_handling_and_redaction(self):
        mock_client = MagicMock()
        provider = GeminiProvider(
            api_key="AQ.FakeVertexToken12345",
            client=mock_client,
            max_retries=1,
            retry_delay=0.0,
        )

        # 401 with ACCESS_TOKEN_TYPE_UNSUPPORTED and key redaction
        mock_client.models.generate_content.side_effect = (
            genai_errors.ClientError(
                401,
                {
                    "error": {
                        "message": "API key not valid AQ.FakeVertexToken12345",
                        "details": [{"reason": "ACCESS_TOKEN_TYPE_UNSUPPORTED"}],
                    }
                },
                None,
            )
        )
        with self.assertRaises(LLMAuthenticationError) as ctx:
            provider.generate_answer("Hello")
        self.assertNotIn("AQ.FakeVertexToken12345", str(ctx.exception))
        self.assertIn("invalid or rejected", str(ctx.exception).lower())

        # 403 restricted access
        mock_client.models.generate_content.side_effect = (
            genai_errors.ClientError(
                403, {"error": {"status": "PERMISSION_DENIED"}}, None
            )
        )
        with self.assertRaises(LLMAuthenticationError) as ctx_403:
            provider.generate_answer("Hello")
        self.assertIn("access restricted", str(ctx_403.exception).lower())

        # 429 quota / rate limit
        mock_client.models.generate_content.side_effect = (
            genai_errors.ClientError(
                429, {"error": {"status": "RESOURCE_EXHAUSTED"}}, None
            )
        )
        with self.assertRaises(LLMRateLimitError) as ctx_429:
            provider.generate_answer("Hello")
        self.assertIn("quota or rate limit", str(ctx_429.exception).lower())

        # 404 model unavailable
        mock_client.models.generate_content.side_effect = (
            genai_errors.ClientError(
                404, {"error": {"message": "Model not found"}}, None
            )
        )
        with self.assertRaises(LLMModelUnavailableError):
            provider.generate_answer("Hello")

        # Network connection error
        mock_client.models.generate_content.side_effect = httpx.ConnectError(
            "connection refused"
        )
        with self.assertRaises(LLMConnectionError) as ctx_net:
            provider.generate_answer("Hello")
        self.assertIn("unable to connect", str(ctx_net.exception).lower())

        mock_client.models.generate_content.side_effect = None
        mock_client.models.generate_content.return_value = SimpleNamespace(
            parsed=None, text="   "
        )
        with self.assertRaises(LLMEmptyResponseError):
            provider.generate_structured_answer("Hello", SampleSchema)

    def test_gemini_rest_plain_text_and_headers(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["api_key"] = request.headers.get("x-goog-api-key")
            captured["auth_header"] = request.headers.get("Authorization")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [{"text": "  OK from REST  "}],
                                "role": "model",
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {"totalTokenCount": 12},
                },
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            provider = GeminiProvider(
                api_key="AQ.RestValidTestKey123",
                model_name="gemini-2.5-flash",
                http_client=client,
                use_rest=True,
                retry_delay=0.0,
            )
            answer = provider.generate_answer("Say OK")

        self.assertEqual(answer, "OK from REST")
        self.assertEqual(
            captured["url"],
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
        )
        self.assertEqual(captured["api_key"], "AQ.RestValidTestKey123")
        self.assertIsNone(captured["auth_header"])
        self.assertEqual(
            captured["body"]["contents"][0]["parts"][0]["text"], "Say OK"
        )

    def test_gemini_rest_structured_output_and_schema_fallback(self):
        captured_bodies = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured_bodies.append(body)
            if len(captured_bodies) == 1:
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "code": 400,
                            "message": "Invalid responseSchema field",
                            "status": "INVALID_ARGUMENT",
                        }
                    },
                )
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "summary": "REST structured ok",
                                                "score": 0.95,
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            provider = GeminiProvider(
                api_key="AQ.RestValidTestKey123",
                http_client=client,
                use_rest=True,
                retry_delay=0.0,
            )
            parsed = provider.generate_structured_answer("Analyze", SampleSchema)

        self.assertEqual(len(captured_bodies), 2)
        self.assertIn("responseSchema", captured_bodies[0]["generationConfig"])
        self.assertNotIn(
            "responseSchema", captured_bodies[1]["generationConfig"]
        )
        self.assertEqual(
            captured_bodies[1]["generationConfig"]["responseMimeType"],
            "application/json",
        )
        self.assertEqual(parsed.summary, "REST structured ok")
        self.assertEqual(parsed.score, 0.95)

    def test_gemini_sdk_401_falls_back_to_rest_automatically(self):
        mock_sdk_client = MagicMock()
        mock_sdk_client.models.generate_content.side_effect = (
            genai_errors.ClientError(
                401,
                {
                    "error": {
                        "message": "API key not valid.",
                        "details": [{"reason": "ACCESS_TOKEN_TYPE_UNSUPPORTED"}],
                    }
                },
                None,
            )
        )

        rest_calls = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            rest_calls["count"] += 1
            self.assertEqual(
                request.headers.get("x-goog-api-key"), "AQ.FallbackKey123"
            )
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [{"text": '{"summary":"Fallback REST","score":0.9}'}]
                            }
                        }
                    ]
                },
            )

        with patch(
            "app.services.llm_providers.gemini_provider.genai.Client",
            return_value=mock_sdk_client,
        ):
            provider = GeminiProvider(
                api_key="AQ.FallbackKey123",
                retry_delay=0.0,
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
            provider._external_http_client = http_client
            result = provider.generate_structured_answer("Analyze", SampleSchema)

        self.assertEqual(rest_calls["count"], 1)
        self.assertEqual(result.summary, "Fallback REST")
        self.assertEqual(result.score, 0.9)

    def test_gemini_rest_error_mapping_and_secret_redaction(self):
        def call_with_response(resp_or_exc):
            def handler(request: httpx.Request) -> httpx.Response:
                if isinstance(resp_or_exc, Exception):
                    raise resp_or_exc
                return resp_or_exc

            with httpx.Client(transport=httpx.MockTransport(handler)) as client:
                provider = GeminiProvider(
                    api_key="AQ.SuperSecretRestKey999",
                    http_client=client,
                    use_rest=True,
                    max_retries=1,
                    retry_delay=0.0,
                )
                return provider.generate_structured_answer("Test", SampleSchema)

        with self.assertRaises(LLMAuthenticationError) as ctx_401:
            call_with_response(
                httpx.Response(
                    401,
                    json={
                        "error": {
                            "status": "UNAUTHENTICATED",
                            "message": "Bad key AQ.SuperSecretRestKey999",
                        }
                    },
                )
            )
        self.assertNotIn("AQ.SuperSecretRestKey999", str(ctx_401.exception))

        with self.assertRaises(LLMAuthenticationError):
            call_with_response(
                httpx.Response(
                    403, json={"error": {"status": "PERMISSION_DENIED"}}
                )
            )

        with self.assertRaises(LLMRateLimitError):
            call_with_response(
                httpx.Response(
                    429, json={"error": {"status": "RESOURCE_EXHAUSTED"}}
                )
            )

        with self.assertRaises(LLMModelUnavailableError):
            call_with_response(
                httpx.Response(404, json={"error": {"status": "NOT_FOUND"}})
            )

        with self.assertRaises(LLMTimeoutError):
            call_with_response(httpx.ReadTimeout("timed out"))

        with self.assertRaises(LLMConnectionError):
            call_with_response(httpx.ConnectError("connection refused"))

        with self.assertRaises(LLMEmptyResponseError):
            call_with_response(httpx.Response(200, json={"candidates": []}))

        with self.assertRaises(LLMInvalidResponseError):
            call_with_response(
                httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {"content": {"parts": [{"text": "not-json"}]}}
                        ]
                    },
                )
            )


class OpenAICompatibleProvidersTests(unittest.TestCase):
    def test_openrouter_success_and_custom_model(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("Authorization")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json=_chat_completion_payload("OpenRouter text answer"),
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            provider = OpenRouterProvider(
                api_key="sk-or-secret-999",
                model_name="meta-llama/llama-3.3-70b-instruct:free",
                http_client=client,
                retry_delay=0.0,
            )
            answer = provider.generate_answer("Summarize paper")

        self.assertEqual(answer, "OpenRouter text answer")
        self.assertEqual(
            captured["url"], "https://openrouter.ai/api/v1/chat/completions"
        )
        self.assertEqual(captured["auth"], "Bearer sk-or-secret-999")
        self.assertEqual(
            captured["body"]["model"],
            "meta-llama/llama-3.3-70b-instruct:free",
        )

    def test_huggingface_success_with_configurable_endpoint(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("Authorization")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json=_chat_completion_payload(
                    '```json\n{"summary": "HF ok", "score": 0.88}\n```'
                ),
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            provider = HuggingFaceProvider(
                api_key="hf_secret_123",
                model_name="Qwen/Qwen2.5-7B-Instruct",
                base_url="https://router.huggingface.co/v1",
                http_client=client,
                retry_delay=0.0,
            )
            parsed = provider.generate_structured_answer(
                "Analyze", SampleSchema
            )

        self.assertEqual(
            captured["url"], "https://router.huggingface.co/v1/chat/completions"
        )
        self.assertEqual(captured["auth"], "Bearer hf_secret_123")
        self.assertEqual(parsed.summary, "HF ok")
        self.assertEqual(parsed.score, 0.88)

    def test_grok_success(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json=_chat_completion_payload(
                    '{"summary": "Grok ok", "score": 0.91}'
                ),
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            provider = GrokProvider(
                api_key="xai-secret-123",
                model_name="grok-3-mini",
                http_client=client,
                retry_delay=0.0,
            )
            parsed = provider.generate_structured_answer(
                "Analyze", SampleSchema
            )

        self.assertEqual(
            captured["url"], "https://api.x.ai/v1/chat/completions"
        )
        self.assertEqual(captured["body"]["model"], "grok-3-mini")
        self.assertEqual(parsed.summary, "Grok ok")

    def test_structured_output_falls_back_when_response_format_unsupported(self):
        attempts = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            attempts.append(body.get("response_format"))
            if len(attempts) == 1:
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "message": "response_format json_schema is not supported by this model"
                        }
                    },
                )
            return httpx.Response(
                200,
                json=_chat_completion_payload(
                    '{"summary": "Fallback worked", "score": 0.8}'
                ),
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            provider = OpenRouterProvider(
                api_key="sk-or-test",
                model_name="openrouter/free",
                http_client=client,
                retry_delay=0.0,
            )
            result = provider.generate_structured_answer(
                "Analyze", SampleSchema
            )

        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0]["type"], "json_schema")
        self.assertEqual(attempts[1]["type"], "json_object")
        self.assertEqual(result.summary, "Fallback worked")

    def test_error_handling_auth_quota_rate_limit_model_timeout_network(self):
        def make_provider(handler, max_retries=1):
            client = httpx.Client(transport=httpx.MockTransport(handler))
            return client, OpenRouterProvider(
                api_key="sk-or-supersecret",
                model_name="openrouter/free",
                http_client=client,
                max_retries=max_retries,
                retry_delay=0.0,
            )

        # Invalid API key (401) + secret redaction
        client, provider = make_provider(
            lambda req: httpx.Response(
                401,
                json={"error": {"message": "Invalid key sk-or-supersecret"}},
            )
        )
        with client:
            with self.assertRaises(LLMAuthenticationError) as ctx:
                provider.generate_answer("hi")
        self.assertNotIn("sk-or-supersecret", str(ctx.exception))

        # Insufficient credits (402)
        client, provider = make_provider(
            lambda req: httpx.Response(
                402, json={"error": {"message": "Insufficient credits"}}
            )
        )
        with client:
            with self.assertRaises(LLMQuotaExceededError):
                provider.generate_answer("hi")

        # HTTP 429 rate limit stops after bounded retries (no silent switch)
        call_count = {"n": 0}

        def rate_limit_handler(req):
            call_count["n"] += 1
            return httpx.Response(
                429, json={"error": {"message": "Rate limit exceeded"}}
            )

        client, provider = make_provider(rate_limit_handler, max_retries=2)
        with client:
            with self.assertRaises(LLMRateLimitError):
                provider.generate_answer("hi")
        self.assertEqual(call_count["n"], 3)

        # Model unavailable (404)
        client, provider = make_provider(
            lambda req: httpx.Response(
                404, json={"error": {"message": "Model not found"}}
            )
        )
        with client:
            with self.assertRaises(LLMModelUnavailableError):
                provider.generate_answer("hi")

        # Timeout error
        def timeout_handler(req):
            raise httpx.ReadTimeout("timed out")

        client, provider = make_provider(timeout_handler, max_retries=1)
        with client:
            with self.assertRaises(LLMTimeoutError):
                provider.generate_answer("hi")

        # Network connection error
        def network_handler(req):
            raise httpx.ConnectError("connection failed")

        client, provider = make_provider(network_handler, max_retries=1)
        with client:
            with self.assertRaises(LLMConnectionError):
                provider.generate_answer("hi")

    def test_empty_and_invalid_responses(self):
        # Empty choices
        with httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json={"choices": []})
            )
        ) as client:
            provider = OpenRouterProvider(
                api_key="sk-or-test", http_client=client, retry_delay=0.0
            )
            with self.assertRaises(LLMEmptyResponseError):
                provider.generate_answer("hi")

        # Whitespace message content
        with httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200, json=_chat_completion_payload("   ")
                )
            )
        ) as client:
            provider = OpenRouterProvider(
                api_key="sk-or-test", http_client=client, retry_delay=0.0
            )
            with self.assertRaises(LLMEmptyResponseError):
                provider.generate_structured_answer("hi", SampleSchema)

        # Invalid JSON for structured output
        with httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200, json=_chat_completion_payload("not json at all")
                )
            )
        ) as client:
            provider = OpenRouterProvider(
                api_key="sk-or-test", http_client=client, retry_delay=0.0
            )
            with self.assertRaises(LLMInvalidResponseError):
                provider.generate_structured_answer("hi", SampleSchema)


class LLMServiceCompatibilityTests(unittest.TestCase):
    def test_llm_service_delegates_structured_and_rag_calls(self):
        paper_analysis_json = json.dumps({
            field: {
                "value": f"Sample {field}",
                "evidence_text": f"Evidence for {field}",
                "page_number": 1,
                "chunk_id": "P1_C1",
            }
            for field in (
                "objective",
                "methodology",
                "dataset",
                "model",
                "evaluation_metrics",
                "main_results",
                "limitations",
                "future_work",
            )
        })

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if len(body["messages"]) == 1:
                return httpx.Response(
                    200,
                    json=_chat_completion_payload(
                        "Answer:\nTest RAG answer.\n\nSupporting Evidence:\n- P1_C1, Page 1"
                    ),
                )
            return httpx.Response(
                200, json=_chat_completion_payload(paper_analysis_json)
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            provider = OpenRouterProvider(
                api_key="sk-or-test",
                model_name="openrouter/free",
                http_client=client,
                retry_delay=0.0,
            )
            with patch(
                "app.services.llm_service.get_llm_provider",
                return_value=provider,
            ):
                structured = llm_service.generate_structured_answer(
                    "Analyze paper", PaperAnalysisOutput
                )
                self.assertIsInstance(structured, PaperAnalysisOutput)
                self.assertEqual(structured.objective.value, "Sample objective")

                with patch(
                    "app.services.rag_service.search_chunks",
                    return_value=[
                        {
                            "chunk_id": "P1_C1",
                            "paper_id": 1,
                            "page_number": 1,
                            "text": "Sample evidence text.",
                            "distance": 0.12,
                        }
                    ],
                ):
                    rag_result = answer_question(paper_id=1, question="Goal?")
                self.assertIn("Test RAG answer.", rag_result["answer"])
                self.assertEqual(len(rag_result["evidence"]), 1)


if __name__ == "__main__":
    unittest.main()

"""Azure OpenAI service with batch embedding, vision, structured output, and 429 retry logic."""

from openai import AsyncAzureOpenAI
from typing import Dict, Any, Optional
import asyncio
import random
import json
import base64
import logging
import time


class EmbedRateLimiter:
    """Proactive async token-bucket rate limiter for embedding calls.

    Tracks tokens-per-minute (TPM) and requests-per-minute (RPM) in a rolling
    60-second window. Sleeps at the window boundary when either limit would be
    exceeded, preventing 429 errors rather than recovering from them.
    """

    def __init__(self, tpm_limit: int = 900_000, rpm_limit: int = 2_800):
        self.tpm_limit = tpm_limit
        self.rpm_limit = rpm_limit
        self._lock = asyncio.Lock()
        self._window_start = time.monotonic()
        self._tokens_used = 0
        self._requests_used = 0
        self._logger = logging.getLogger(__name__)

    async def acquire(self, n_tokens: int) -> None:
        async with self._lock:
            now = time.monotonic()
            if now - self._window_start >= 60.0:
                self._window_start = now
                self._tokens_used = 0
                self._requests_used = 0

            if (self._tokens_used + n_tokens > self.tpm_limit or
                    self._requests_used + 1 > self.rpm_limit):
                sleep_for = 60.0 - (time.monotonic() - self._window_start) + 0.5
                if sleep_for > 0:
                    self._logger.info(f"Rate limiter sleeping {sleep_for:.1f}s to respect TPM/RPM limits")
                    await asyncio.sleep(sleep_for)
                self._window_start = time.monotonic()
                self._tokens_used = 0
                self._requests_used = 0

            self._tokens_used += n_tokens
            self._requests_used += 1


_embed_rate_limiter = EmbedRateLimiter()


class AzureOpenAIService:
    """Async Azure OpenAI service — singleton client, 429 retry, batched embeddings."""

    EMBED_SUB_BATCH = 2048  # Azure OpenAI max inputs per embedding request

    def __init__(
        self,
        resource_name: str,
        api_version: str,
        token_provider,
        default_model: Optional[str] = None,
    ):
        self.resource_name = resource_name
        self.api_version = api_version
        self.token_provider = token_provider
        self.default_model = default_model
        self._client: Optional[AsyncAzureOpenAI] = None
        self._logger = logging.getLogger(__name__)

    async def __aenter__(self):
        await self.initialize()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def initialize(self):
        """Initialize the singleton AsyncAzureOpenAI client."""
        if self._client is None:
            self._client = AsyncAzureOpenAI(
                azure_endpoint=f"https://{self.resource_name}.openai.azure.com/",
                api_version=self.api_version,
                azure_ad_token_provider=self.token_provider,
            )
            self._logger.info("AsyncAzureOpenAI client initialized")

    async def close(self):
        """Close the client."""
        if self._client:
            await self._client.close()
            self._client = None

    # ── Retry logic ──────────────────────────────────────────────────────────

    async def _execute_with_retry(
        self, coro_factory, max_retries: int = 10, base_delay: float = 5.0, max_delay: float = 300.0
    ):
        """Execute an async call with exponential backoff on HTTP 429."""
        attempt = 0
        while True:
            try:
                return await coro_factory()
            except Exception as e:
                status = getattr(e, 'status_code', None)
                if status == 429 or '429' in str(e):
                    if attempt >= max_retries:
                        self._logger.error(f"429 retry exhausted after {attempt} attempts")
                        raise
                    delay = min(base_delay * (2 ** attempt) + random.uniform(0, 2), max_delay)
                    self._logger.warning(f"429 received. Retrying in {delay:.1f}s (attempt {attempt+1}/{max_retries})")
                    await asyncio.sleep(delay)
                    attempt += 1
                    continue
                raise

    def _resolve_model(self, model: Optional[str]) -> str:
        m = model or self.default_model
        if not m:
            raise ValueError("No model specified and no default_model set")
        return m

    # ── Embeddings ───────────────────────────────────────────────────────────

    async def embed_batch(
        self, texts: list, model: Optional[str] = None
    ) -> list:
        """Embed a list of texts, auto sub-batching at 2048 items per request."""
        if not self._client:
            raise RuntimeError("Client not initialized")
        model = self._resolve_model(model)

        all_vectors = [None] * len(texts)

        for start in range(0, len(texts), self.EMBED_SUB_BATCH):
            sub = texts[start : start + self.EMBED_SUB_BATCH]
            n_tokens = sum(len(t) // 4 for t in sub)
            await _embed_rate_limiter.acquire(n_tokens)

            async def _run(batch=sub):
                return await self._client.embeddings.create(input=batch, model=model)

            response = await self._execute_with_retry(_run)
            for item in response.data:
                all_vectors[start + item.index] = item.embedding

        return all_vectors

    # ── Vision ───────────────────────────────────────────────────────────────

    async def query_vision(
        self,
        image_bytes: bytes,
        prompt: str,
        model: Optional[str] = None,
        max_tokens: int = 500,
        detail: str = "high",
    ) -> str:
        """Send an image (JPEG/PNG bytes) to a vision model and return the text response."""
        if not self._client:
            raise RuntimeError("Client not initialized")
        model = self._resolve_model(model)

        b64_image = base64.b64encode(image_bytes).decode("utf-8")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_image}",
                            "detail": detail,
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        async def _run():
            return await self._client.chat.completions.create(
                model=model, messages=messages, max_tokens=max_tokens
            )

        response = await self._execute_with_retry(_run)
        return response.choices[0].message.content

    # ── Structured (JSON schema) output ──────────────────────────────────────

    async def query_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_dict: Dict[str, Any],
        model: Optional[str] = None,
        temperature: Optional[float] = 0.2,
    ) -> Dict[str, Any]:
        """Chat completion with JSON schema response format."""
        if not self._client:
            raise RuntimeError("Client not initialized")
        model = self._resolve_model(model)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        request_kwargs = {"model": model, "messages": messages}

        ml = model.lower()
        is_reasoning = ml.startswith(("o3", "o4", "gpt-5"))
        if not is_reasoning and temperature is not None:
            request_kwargs["temperature"] = temperature

        if schema_dict:
            request_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "Result", "schema": schema_dict},
            }

        async def _run():
            return await self._client.chat.completions.create(**request_kwargs)

        response = await self._execute_with_retry(_run)
        return json.loads(response.choices[0].message.content)

    # ── Simple text completion ───────────────────────────────────────────────

    async def query_simple(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = 0.7,
    ) -> str:
        """Plain text chat completion."""
        if not self._client:
            raise RuntimeError("Client not initialized")
        model = self._resolve_model(model)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        request_kwargs = {"model": model, "messages": messages}

        ml = model.lower()
        is_reasoning = ml.startswith(("o3", "o4", "gpt-5"))
        if not is_reasoning and temperature is not None:
            request_kwargs["temperature"] = temperature

        async def _run():
            return await self._client.chat.completions.create(**request_kwargs)

        response = await self._execute_with_retry(_run)
        return response.choices[0].message.content

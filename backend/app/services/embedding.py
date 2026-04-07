from __future__ import annotations

import hashlib
import random
from typing import Protocol

import httpx

from app.config import settings
from app.models.deal import EMBEDDING_DIM


class EmbeddingProvider(Protocol):
    async def embed(self, text: str) -> list[float]:
        """Return a vector of EMBEDDING_DIM floats for the given text."""


class MockEmbeddingProvider:
    """Deterministic mock that hashes input text into a stable vector.

    Useful for local development and testing. The output is consistent
    for the same input, which makes search results reproducible.
    """

    async def embed(self, text: str) -> list[float]:
        # Seed a PRNG from the text hash so output is deterministic per input.
        seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)
        rng = random.Random(seed)
        values = [rng.gauss(0, 1) for _ in range(EMBEDDING_DIM)]
        norm = sum(v * v for v in values) ** 0.5 or 1.0
        return [v / norm for v in values]


class HttpEmbeddingProvider:
    """Embedding provider backed by an OpenAI-compatible embeddings API."""

    def __init__(
        self,
        *,
        api_key: str,
        api_base: str,
        model: str,
        timeout_seconds: int,
    ) -> None:
        self._api_key = api_key
        self._api_base = api_base.rstrip("/")
        self._model = model
        self._timeout_seconds = timeout_seconds

    async def embed(self, text: str) -> list[float]:
        payload = {"model": self._model, "input": text}
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
            response = await client.post(
                f"{self._api_base}/embeddings",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
        parsed = response.json()
        vector = parsed["data"][0]["embedding"]
        if len(vector) != EMBEDDING_DIM:
            raise ValueError(
                f"Embedding dimension mismatch: expected {EMBEDDING_DIM}, got {len(vector)}."
            )
        return [float(value) for value in vector]


def get_embedding_provider() -> EmbeddingProvider:
    """Factory for the configured embedding provider."""
    provider = settings.embedding_provider.lower().strip()
    has_api_key = bool(settings.extraction_api_key)

    if provider == "mock":
        return MockEmbeddingProvider()
    if provider in {"openai", "openai_compatible"}:
        if not has_api_key:
            raise ValueError(
                "EMBEDDING_PROVIDER is openai/openai_compatible but EXTRACTION_API_KEY is missing."
            )
        return HttpEmbeddingProvider(
            api_key=str(settings.extraction_api_key),
            api_base=settings.extraction_api_base,
            model=settings.embedding_model,
            timeout_seconds=settings.extraction_timeout_seconds,
        )
    if provider == "auto":
        if has_api_key:
            return HttpEmbeddingProvider(
                api_key=str(settings.extraction_api_key),
                api_base=settings.extraction_api_base,
                model=settings.embedding_model,
                timeout_seconds=settings.extraction_timeout_seconds,
            )
        return MockEmbeddingProvider()
    raise ValueError(
        "Unsupported EMBEDDING_PROVIDER. Use auto, mock, openai, or openai_compatible."
    )

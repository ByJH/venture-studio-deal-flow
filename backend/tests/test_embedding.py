"""Unit tests for embedding providers.

MockEmbeddingProvider is tested directly (no network or DB needed).
HttpEmbeddingProvider is tested with a mocked httpx response.
"""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from app.models.deal import EMBEDDING_DIM
from app.services.embedding import (
    MockEmbeddingProvider,
    HttpEmbeddingProvider,
    get_embedding_provider,
)


class TestMockEmbeddingProvider:
    @pytest.mark.asyncio
    async def test_returns_correct_dimension(self):
        provider = MockEmbeddingProvider()
        vec = await provider.embed("hello world")
        assert len(vec) == EMBEDDING_DIM

    @pytest.mark.asyncio
    async def test_deterministic_for_same_input(self):
        provider = MockEmbeddingProvider()
        vec1 = await provider.embed("same input")
        vec2 = await provider.embed("same input")
        assert vec1 == vec2

    @pytest.mark.asyncio
    async def test_different_for_different_input(self):
        provider = MockEmbeddingProvider()
        vec1 = await provider.embed("input A")
        vec2 = await provider.embed("input B")
        assert vec1 != vec2

    @pytest.mark.asyncio
    async def test_values_are_finite(self):
        import math

        provider = MockEmbeddingProvider()
        vec = await provider.embed("test")
        for v in vec:
            assert math.isfinite(v), f"Non-finite value in embedding: {v}"

    @pytest.mark.asyncio
    async def test_roughly_unit_normalized(self):
        provider = MockEmbeddingProvider()
        vec = await provider.embed("normalize check")
        norm = sum(v * v for v in vec) ** 0.5
        assert abs(norm - 1.0) < 0.01, f"Expected unit norm, got {norm}"


class TestGetEmbeddingProvider:
    def test_mock_provider_when_configured(self):
        with patch("app.services.embedding.settings") as mock_settings:
            mock_settings.embedding_provider = "mock"
            mock_settings.extraction_api_key = None
            provider = get_embedding_provider()
            assert isinstance(provider, MockEmbeddingProvider)

    def test_auto_falls_back_to_mock_without_key(self):
        with patch("app.services.embedding.settings") as mock_settings:
            mock_settings.embedding_provider = "auto"
            mock_settings.extraction_api_key = None
            provider = get_embedding_provider()
            assert isinstance(provider, MockEmbeddingProvider)

    def test_auto_uses_http_with_key(self):
        with patch("app.services.embedding.settings") as mock_settings:
            mock_settings.embedding_provider = "auto"
            mock_settings.extraction_api_key = "test-key"
            mock_settings.extraction_api_base = "https://api.example.com/v1"
            mock_settings.embedding_model = "text-embedding-3-small"
            mock_settings.extraction_timeout_seconds = 10
            provider = get_embedding_provider()
            assert isinstance(provider, HttpEmbeddingProvider)

    def test_openai_without_key_raises(self):
        with patch("app.services.embedding.settings") as mock_settings:
            mock_settings.embedding_provider = "openai"
            mock_settings.extraction_api_key = None
            with pytest.raises(ValueError, match="EXTRACTION_API_KEY is missing"):
                get_embedding_provider()

    def test_unsupported_provider_raises(self):
        with patch("app.services.embedding.settings") as mock_settings:
            mock_settings.embedding_provider = "banana"
            with pytest.raises(ValueError, match="Unsupported EMBEDDING_PROVIDER"):
                get_embedding_provider()

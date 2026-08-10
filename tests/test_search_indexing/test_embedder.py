from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from openai import APIError, RateLimitError

from src.config import Settings
from src.embeddings.embedder import Embedder


from src.config import Settings
from src.embeddings.embedder import Embedder, _normalize_v1_base_url


def test_normalize_v1_base_url_appends_suffix_when_missing():
    assert (
        _normalize_v1_base_url("https://analytos-foundry.openai.azure.com")
        == "https://analytos-foundry.openai.azure.com/openai/v1"
    )


def test_normalize_v1_base_url_does_not_duplicate_existing_suffix():
    assert (
        _normalize_v1_base_url("https://analytos-foundry.openai.azure.com/openai/v1")
        == "https://analytos-foundry.openai.azure.com/openai/v1"
    )


def test_normalize_v1_base_url_strips_trailing_slash():
    assert (
        _normalize_v1_base_url("https://analytos-foundry.openai.azure.com/openai/v1/")
        == "https://analytos-foundry.openai.azure.com/openai/v1"
    )


@patch("src.embeddings.embedder.OpenAI")
def test_embedder_uses_normalized_base_url(mock_openai_cls, dummy_settings: Settings):
    dummy_settings.openai_endpoint = "https://analytos-foundry.openai.azure.com/openai/v1"
    Embedder(dummy_settings)
    _, kwargs = mock_openai_cls.call_args
    assert kwargs["base_url"] == "https://analytos-foundry.openai.azure.com/openai/v1"
    assert kwargs["api_key"] == dummy_settings.openai_api_key


def _fake_response(vectors: list[list[float]]) -> SimpleNamespace:
    return SimpleNamespace(data=[SimpleNamespace(embedding=v) for v in vectors])


def _rate_limit_error() -> RateLimitError:
    resp = httpx.Response(status_code=429, request=httpx.Request("POST", "https://example.com"))
    return RateLimitError("rate limited", response=resp, body=None)


@patch("src.embeddings.embedder.OpenAI")
def test_embed_texts_batches_requests(mock_openai_cls, dummy_settings: Settings):
    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client
    # batch_size=2 (from dummy_settings) with 3 texts -> 2 calls (2 + 1)
    mock_client.embeddings.create.side_effect = [
        _fake_response([[0.1] * 3072, [0.2] * 3072]),
        _fake_response([[0.3] * 3072]),
    ]

    embedder = Embedder(dummy_settings)
    vectors = embedder.embed_texts(["a", "b", "c"])

    assert len(vectors) == 3
    assert vectors[2] == [0.3] * 3072
    assert mock_client.embeddings.create.call_count == 2


@patch("src.embeddings.embedder.OpenAI")
def test_embed_texts_retries_then_succeeds(mock_openai_cls, dummy_settings: Settings):
    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client
    mock_client.embeddings.create.side_effect = [
        _rate_limit_error(),
        _fake_response([[0.1] * 3072]),
    ]

    embedder = Embedder(dummy_settings)
    vectors = embedder.embed_texts(["a"])

    assert vectors == [[0.1] * 3072]
    assert mock_client.embeddings.create.call_count == 2


@patch("src.embeddings.embedder.OpenAI")
def test_embed_texts_raises_after_exhausting_retries(mock_openai_cls, dummy_settings: Settings):
    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client
    mock_client.embeddings.create.side_effect = _rate_limit_error()

    embedder = Embedder(dummy_settings)
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        embedder.embed_texts(["a"])

    assert mock_client.embeddings.create.call_count == dummy_settings.max_retries

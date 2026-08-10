"""Fixtures for generation tests."""

from unittest.mock import MagicMock, patch

import pytest

from src.config import Settings
from src.search.models import RetrievedChunk, RetrievalResult


@pytest.fixture
def mock_settings():
    """Create mock settings."""
    settings = MagicMock(spec=Settings)

    # Existing embedding configuration
    settings.openai_endpoint = "https://test.openai.azure.com/"
    settings.openai_api_key = "test-key"
    settings.openai_api_version = "2024-06-01"

    # Foundry chat configuration
    settings.chat_endpoint = "https://test-foundry.services.ai.azure.com/openai/v1/"
    settings.chat_api_key = "test-chat-key"
    settings.chat_deployment = "gpt-4.1-mini"

    # Retry configuration
    settings.max_retries = 3
    settings.retry_backoff_seconds = 1

    return settings


@pytest.fixture
def sample_chunks():
    """Create sample retrieved chunks."""

    chunks = []

    chunk1 = RetrievedChunk(
        chunk_id="chunk_1",
        content=(
            "The approval matrix requires signatures from the "
            "project manager and department head."
        ),
        score=0.95,
        document_name="approval_policy.pdf",
        section="7. Approval Matrix",
        page_number=1,
        sheet_name=None,
    )
    chunks.append(chunk1)

    chunk2 = RetrievedChunk(
        chunk_id="chunk_2",
        content=(
            "All expenses over $10,000 require CFO approval "
            "in addition to standard approvals."
        ),
        score=0.89,
        document_name="approval_policy.pdf",
        section="7. Approval Matrix",
        page_number=2,
        sheet_name=None,
    )
    chunks.append(chunk2)

    chunk3 = RetrievedChunk(
        chunk_id="chunk_3",
        content=(
            "The document review process takes 3-5 business "
            "days for standard approvals."
        ),
        score=0.78,
        document_name="workflow_guide.docx",
        section="Review Process",
        page_number=3,
        sheet_name=None,
    )
    chunks.append(chunk3)

    return chunks


@pytest.fixture
def retrieval_result(sample_chunks):
    """Create a retrieval result."""

    return RetrievalResult(
        query="What is the approval process?",
        results=sample_chunks,
        applied_filter=None,
        top_k=5,
    )


@pytest.fixture
def mock_openai_client():
    """Mock the OpenAI client used by RagGenerator."""

    with patch("src.generation.generator.OpenAI") as mock:
        client = MagicMock()
        mock.return_value = client
        yield client


@pytest.fixture
def mock_chat_completion():
    """Mock chat completion response."""

    mock_response = MagicMock()

    mock_response.choices = [
        MagicMock(
            message=MagicMock(
                content=(
                    "The approval matrix requires signatures from the "
                    "project manager and department head [1]. "
                    "Expenses over $10,000 need additional CFO approval [2]."
                )
            )
        )
    ]

    return mock_response
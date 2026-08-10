"""Tests for RagGenerator."""

import pytest
from unittest.mock import MagicMock, patch

from openai import APIError, RateLimitError

from src.generation.generator import RagGenerator
from src.generation.models import GeneratedAnswer
from src.search.models import RetrievalResult


class TestRagGenerator:
    """Tests for RagGenerator."""

    def test_empty_retrieval_short_circuit(self, mock_settings):
        """Test empty retrieval does not call the LLM."""
        generator = RagGenerator(mock_settings)

        empty_result = RetrievalResult(
            query="Test query?",
            results=[],
            applied_filter=None,
            top_k=5,
        )

        result = generator.generate(empty_result)

        assert isinstance(result, GeneratedAnswer)
        assert result.query == "Test query?"
        assert "I don't have enough context" in result.answer
        assert result.citations == []
        assert result.grounded is False
        assert result.model == mock_settings.chat_deployment

    def test_generate_with_valid_citations(
        self,
        mock_settings,
        retrieval_result,
        mock_openai_client,
        mock_chat_completion,
    ):
        """Test generation with valid citations."""
        mock_openai_client.chat.completions.create.return_value = (
            mock_chat_completion
        )

        generator = RagGenerator(mock_settings)
        result = generator.generate(retrieval_result)

        assert result.query == "What is the approval process?"
        assert "approval matrix" in result.answer
        assert result.grounded is True
        assert len(result.citations) == 2

        cit1 = result.citations[0]
        assert cit1.number == 1
        assert cit1.chunk_id == "chunk_1"
        assert cit1.document_name == "approval_policy.pdf"
        assert cit1.section == "7. Approval Matrix"
        assert cit1.page_number == 1

        cit2 = result.citations[1]
        assert cit2.number == 2
        assert cit2.chunk_id == "chunk_2"
        assert cit2.document_name == "approval_policy.pdf"

    def test_invalid_citations_filtered(
        self,
        mock_settings,
        retrieval_result,
        mock_openai_client,
    ):
        """Test invalid/out-of-range citations are filtered."""
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=(
                        "This uses [1] and [5] but [5] is out of range."
                    )
                )
            )
        ]

        mock_openai_client.chat.completions.create.return_value = (
            mock_response
        )

        generator = RagGenerator(mock_settings)
        result = generator.generate(retrieval_result)

        assert len(result.citations) == 1
        assert result.citations[0].number == 1
        assert result.grounded is True

    def test_duplicate_citations_deduplicated(
        self,
        mock_settings,
        retrieval_result,
        mock_openai_client,
    ):
        """Test duplicate citations are deduplicated in order."""
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=(
                        "This uses [2], then [1], then [2] again, "
                        "and [1] once more."
                    )
                )
            )
        ]

        mock_openai_client.chat.completions.create.return_value = (
            mock_response
        )

        generator = RagGenerator(mock_settings)
        result = generator.generate(retrieval_result)

        assert len(result.citations) == 2
        assert result.citations[0].number == 2
        assert result.citations[1].number == 1

    def test_no_citations_grounded_false(
        self,
        mock_settings,
        retrieval_result,
        mock_openai_client,
    ):
        """Test that an answer without citations is not grounded."""
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content="This answer has no citations at all."
                )
            )
        ]

        mock_openai_client.chat.completions.create.return_value = (
            mock_response
        )

        generator = RagGenerator(mock_settings)
        result = generator.generate(retrieval_result)

        assert result.citations == []
        assert result.grounded is False

    def test_retry_on_rate_limit_error(
        self,
        mock_settings,
        retrieval_result,
        mock_openai_client,
        mock_chat_completion,
    ):
        """Test retry logic for RateLimitError."""
        error1 = RateLimitError(
            "Rate limit exceeded",
            response=MagicMock(),
            body=None,
        )

        error2 = RateLimitError(
            "Rate limit exceeded",
            response=MagicMock(),
            body=None,
        )

        mock_openai_client.chat.completions.create.side_effect = [
            error1,
            error2,
            mock_chat_completion,
        ]

        with patch("src.generation.generator.time.sleep") as mock_sleep:
            generator = RagGenerator(mock_settings)
            result = generator.generate(retrieval_result)

            assert (
                mock_openai_client.chat.completions.create.call_count
                == 3
            )
            assert mock_sleep.call_count == 2
            assert result.grounded is True

    def test_retry_on_api_error(
        self,
        mock_settings,
        retrieval_result,
        mock_openai_client,
        mock_chat_completion,
    ):
        """Test retry logic for APIError."""
        error = APIError(
            "API error",
            request=MagicMock(),
            body=None,
        )

        mock_openai_client.chat.completions.create.side_effect = [
            error,
            mock_chat_completion,
        ]

        with patch("src.generation.generator.time.sleep") as mock_sleep:
            generator = RagGenerator(mock_settings)
            result = generator.generate(retrieval_result)

            assert (
                mock_openai_client.chat.completions.create.call_count
                == 2
            )
            assert mock_sleep.call_count == 1
            assert result.grounded is True

    def test_retry_final_error(
        self,
        mock_settings,
        retrieval_result,
        mock_openai_client,
    ):
        """Test that final retry failure raises RuntimeError."""
        error = RateLimitError(
            "Rate limit exceeded",
            response=MagicMock(),
            body=None,
        )

        mock_openai_client.chat.completions.create.side_effect = error

        with patch("src.generation.generator.time.sleep") as mock_sleep:
            generator = RagGenerator(mock_settings)

            with pytest.raises(RuntimeError) as exc_info:
                generator.generate(retrieval_result)

            expected_attempts = mock_settings.max_retries + 1

            assert (
                mock_openai_client.chat.completions.create.call_count
                == expected_attempts
            )
            assert "failed after" in str(exc_info.value)
            assert "Rate limit exceeded" in str(exc_info.value)

    def test_uses_correct_deployment(
        self,
        mock_settings,
        retrieval_result,
        mock_openai_client,
        mock_chat_completion,
    ):
        """Test that the configured chat deployment is used."""
        mock_openai_client.chat.completions.create.return_value = (
            mock_chat_completion
        )

        generator = RagGenerator(mock_settings)
        generator.generate(retrieval_result)

        call_kwargs = (
            mock_openai_client.chat.completions.create.call_args[1]
        )

        assert call_kwargs["model"] == mock_settings.chat_deployment

    def test_uses_correct_temperature(
        self,
        mock_settings,
        retrieval_result,
        mock_openai_client,
        mock_chat_completion,
    ):
        """Test that temperature is set to zero."""
        mock_openai_client.chat.completions.create.return_value = (
            mock_chat_completion
        )

        generator = RagGenerator(mock_settings)
        generator.generate(retrieval_result)

        call_kwargs = (
            mock_openai_client.chat.completions.create.call_args[1]
        )

        assert call_kwargs["temperature"] == 0

    def test_uses_max_tokens(
        self,
        mock_settings,
        retrieval_result,
        mock_openai_client,
        mock_chat_completion,
    ):
        """Test that max_tokens is set to 1000."""
        mock_openai_client.chat.completions.create.return_value = (
            mock_chat_completion
        )

        generator = RagGenerator(mock_settings)
        generator.generate(retrieval_result)

        call_kwargs = (
            mock_openai_client.chat.completions.create.call_args[1]
        )

        assert "max_tokens" in call_kwargs
        assert call_kwargs["max_tokens"] == 1000

    def test_parse_citations_ignores_non_numeric(
        self,
        mock_settings,
        retrieval_result,
        mock_openai_client,
    ):
        """Test that non-numeric citations are ignored."""
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=(
                        "This has [1] and [invalid] but not [abc]."
                    )
                )
            )
        ]

        mock_openai_client.chat.completions.create.return_value = (
            mock_response
        )

        generator = RagGenerator(mock_settings)
        result = generator.generate(retrieval_result)

        assert len(result.citations) == 1
        assert result.citations[0].number == 1

    def test_threshold_question_is_grounded(
        self,
        mock_settings,
        retrieval_result,
        mock_openai_client,
    ):
        """Test that threshold-style answers are grounded."""

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=(
                        "Expenses up to $500 fall under the Direct Manager "
                        "approval tier; above $500, approval escalates to "
                        "the Department Director or higher [1]."
                    )
                )
            )
        ]

        mock_openai_client.chat.completions.create.return_value = (
            mock_response
        )

        generator = RagGenerator(mock_settings)
        result = generator.generate(retrieval_result)

        assert result.grounded is True
        assert len(result.citations) == 1
        assert result.citations[0].number == 1
        assert result.citations[0].chunk_id == "chunk_1"

    def test_insufficient_context_has_no_citations(
        self,
        mock_settings,
        retrieval_result,
        mock_openai_client,
    ):
        """Test that insufficient-context answers are not grounded."""

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=(
                        "I don't have enough context to answer this question."
                    )
                )
            )
        ]

        mock_openai_client.chat.completions.create.return_value = (
            mock_response
        )

        generator = RagGenerator(mock_settings)
        result = generator.generate(retrieval_result)

        assert result.grounded is False
        assert result.citations == []
        assert (
            result.answer
            == "I don't have enough context to answer this question."
        )
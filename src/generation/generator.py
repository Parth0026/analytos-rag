"""RAG answer generator with citation grounding."""

import re
import time
from typing import Set

from openai import OpenAI, APIError, RateLimitError

from src.config import Settings
from src.generation.models import Citation, GeneratedAnswer
from src.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from src.ingestion.utils.logging_config import get_logger
from src.search.models import RetrievalResult


logger = get_logger(__name__)


class RagGenerator:
    """Generates grounded answers from retrieval results."""

    def __init__(self, settings: Settings):
        """Initialize the RAG generator."""

        self.settings = settings

        self.client = OpenAI(
            base_url=settings.chat_endpoint,
            api_key=settings.chat_api_key,
        )

        self.deployment = settings.chat_deployment
        self.max_tokens = 1000

    def generate(
        self,
        retrieval_result: RetrievalResult,
    ) -> GeneratedAnswer:
        """Generate a grounded answer from retrieval results."""

        # Short-circuit if no results.
        if not retrieval_result.results:
            logger.info(
                "No retrieval results, returning insufficient context answer"
            )

            return GeneratedAnswer(
                query=retrieval_result.query,
                answer="I don't have enough context to answer this question.",
                citations=[],
                model=self.deployment,
                grounded=False,
            )

        # Build prompt.
        user_prompt = build_user_prompt(
            retrieval_result.query,
            retrieval_result.results,
        )

        # Call LLM with retries.
        try:
            response = self._call_chat_completion_with_retry(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
        except RuntimeError as e:
            logger.error(f"LLM call failed after retries: {e}")
            raise

        # Validate response.
        if (
            not response.choices
            or not response.choices[0].message.content
        ):
            logger.error("Chat completion returned empty response")
            raise RuntimeError(
                "Chat completion returned empty response"
            )

        answer_text = response.choices[0].message.content

        # Parse citations from answer.
        citation_numbers = self._parse_citations(answer_text)

        # Convert citation numbers into Citation objects.
        citations = self._build_citations(
            citation_numbers,
            retrieval_result.results,
        )

        # Grounded only when the answer contains valid citations.
        grounded = len(citations) > 0

        return GeneratedAnswer(
            query=retrieval_result.query,
            answer=answer_text,
            citations=citations,
            model=self.deployment,
            grounded=grounded,
        )

    def _call_chat_completion_with_retry(
        self,
        system_prompt: str,
        user_prompt: str,
    ):
        """Call chat completion with exponential backoff retries."""

        last_exception = None
        retry_count = 0

        while retry_count <= self.settings.max_retries:
            try:
                logger.debug(
                    "Calling chat completion "
                    f"(attempt {retry_count + 1}/"
                    f"{self.settings.max_retries + 1})"
                )

                response = self.client.chat.completions.create(
                    model=self.deployment,
                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt,
                        },
                        {
                            "role": "user",
                            "content": user_prompt,
                        },
                    ],
                    temperature=0,
                    max_tokens=self.max_tokens,
                )

                logger.debug("Chat completion successful")

                return response

            except (RateLimitError, APIError) as e:
                last_exception = e
                retry_count += 1

                if retry_count > self.settings.max_retries:
                    break

                wait_time = (
                    self.settings.retry_backoff_seconds
                    * (2 ** (retry_count - 1))
                )

                logger.warning(
                    f"API error: {e}. "
                    f"Retrying in {wait_time:.2f}s "
                    f"(attempt {retry_count}/"
                    f"{self.settings.max_retries})"
                )

                time.sleep(wait_time)

            except Exception as e:
                logger.error(
                    f"Unexpected error in chat completion: {e}"
                )

                raise RuntimeError(
                    f"Chat completion failed: {e}"
                ) from e

        raise RuntimeError(
            "Chat completion failed after "
            f"{self.settings.max_retries + 1} attempts: "
            f"{last_exception}"
        ) from last_exception

    def _parse_citations(self, answer: str) -> list[int]:
        """Parse citation numbers from answer text."""

        pattern = re.compile(r"\[(\d+)\]")

        matches = pattern.findall(answer)

        citation_numbers = [
            int(num)
            for num in matches
        ]

        # Deduplicate while preserving order.
        seen: Set[int] = set()
        unique_numbers = []

        for num in citation_numbers:
            if num not in seen:
                seen.add(num)
                unique_numbers.append(num)

        return unique_numbers

    def _build_citations(
        self,
        citation_numbers: list[int],
        chunks: list,
    ) -> list[Citation]:
        """Build Citation objects from parsed citation numbers."""

        citations = []

        for num in citation_numbers:

            # Ignore invalid citation numbers.
            if num < 1 or num > len(chunks):
                logger.warning(
                    f"Invalid citation [{num}] ignored "
                    f"(out of range 1-{len(chunks)})"
                )
                continue

            # Citation [1] maps to chunks[0].
            chunk = chunks[num - 1]

            citation = Citation(
                number=num,
                chunk_id=chunk.chunk_id or "",
                document_name=chunk.document_name or "",
                section=chunk.section or "",
                page_number=chunk.page_number,
                sheet_name=chunk.sheet_name,
            )

            citations.append(citation)

        return citations
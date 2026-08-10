"""Tests for RAG prompt construction."""

from src.generation.prompts import (
    SYSTEM_PROMPT,
    build_context,
    build_user_prompt,
)
from src.search.models import RetrievedChunk


def test_build_context_with_full_metadata():
    """Test context formatting with all metadata fields."""

    chunks = [
        RetrievedChunk(
            chunk_id="chunk_1",
            content="This is test content.",
            score=0.95,
            document_name="test.pdf",
            section="Section 1",
            page_number=5,
            sheet_name="Sheet1",
        )
    ]

    context = build_context(chunks)

    assert "[1]" in context
    assert "This is test content." in context
    assert "Document: test.pdf" in context
    assert "Section: Section 1" in context
    assert "Page: 5" in context
    assert "Sheet: Sheet1" in context


def test_build_context_minimal_metadata():
    """Test context formatting with minimal metadata."""

    chunks = [
        RetrievedChunk(
            chunk_id="chunk_1",
            content="Minimal test content.",
            score=0.90,
        )
    ]

    context = build_context(chunks)

    assert "[1]" in context
    assert "Minimal test content." in context
    assert "Document:" not in context
    assert "Section:" not in context
    assert "Page:" not in context
    assert "Sheet:" not in context


def test_build_context_numbering():
    """Test that chunks are numbered in retrieval order."""

    chunks = [
        RetrievedChunk(
            chunk_id="chunk_1",
            content="First chunk.",
            score=0.95,
        ),
        RetrievedChunk(
            chunk_id="chunk_2",
            content="Second chunk.",
            score=0.90,
        ),
        RetrievedChunk(
            chunk_id="chunk_3",
            content="Third chunk.",
            score=0.85,
        ),
    ]

    context = build_context(chunks)

    assert "[1]" in context
    assert "[2]" in context
    assert "[3]" in context

    assert context.index("[1]") < context.index("[2]")
    assert context.index("[2]") < context.index("[3]")

    assert context.index("First chunk.") < context.index("Second chunk.")
    assert context.index("Second chunk.") < context.index("Third chunk.")


def test_build_user_prompt():
    """Test user prompt contains context and question."""

    chunks = [
        RetrievedChunk(
            chunk_id="chunk_1",
            content="The approval limit is $500.",
            score=0.95,
            document_name="policy.pdf",
            section="Approval Matrix",
            page_number=2,
        )
    ]

    query = "What is the approval limit?"

    prompt = build_user_prompt(query, chunks)

    assert "The approval limit is $500." in prompt
    assert "What is the approval limit?" in prompt
    assert "[1]" in prompt
    assert "policy.pdf" in prompt
    assert "Approval Matrix" in prompt

    # Current production prompt wording.
    assert "Answer directly using the context above." in prompt
    assert "Cite factual claims using [n]." in prompt
    assert "I don't have enough context to answer this question." in prompt


def test_system_prompt_has_key_instructions():
    """Test system prompt contains required grounding instructions."""

    assert "provided context" in SYSTEM_PROMPT

    # Current production prompt says "using only" in lowercase.
    assert "using only" in SYSTEM_PROMPT

    assert "Do not use outside knowledge" in SYSTEM_PROMPT
    assert "synthesize information" in SYSTEM_PROMPT
    assert "direct, factual" in SYSTEM_PROMPT or "directly answer" in SYSTEM_PROMPT
    assert "[n]" in SYSTEM_PROMPT
    assert "I don't have enough context" in SYSTEM_PROMPT
    assert "Never invent citation numbers" in SYSTEM_PROMPT
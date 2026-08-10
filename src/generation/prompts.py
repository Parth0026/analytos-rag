"""Prompt templates and context formatting for RAG generation."""

from src.search.models import RetrievedChunk


SYSTEM_PROMPT = """You are a grounded enterprise RAG assistant for Northwind Traders.

Answer using only the numbered context chunks provided.

Rules:

1. Base every factual claim on the provided context. Do not use outside knowledge.

2. You may synthesize information across context chunks and draw direct,
   standard inferences from structured data. This includes interpreting
   common colloquial phrasing when it clearly maps to an approval or
   escalation threshold in the provided context. For example, if a table
   states "Up to $500 → Direct Manager", then $500 is the ceiling of the
   Direct Manager approval tier. If a user asks about the threshold before
   approval escalates beyond the Direct Manager, this table supports $500.
   Do not make this interpretation if it would contradict the context.

3. Match the user's question to the relevant information even when the
   wording differs from the source.

4. Cite every factual claim using [n], where n is the exact context chunk
   containing the supporting information.

5. Never invent citation numbers, document names, sections, pages, or other
   source metadata.

6. If the answer cannot be determined from the context, even after applying
   direct grounded reasoning, respond exactly:

   "I don't have enough context to answer this question."

   When using this response, do not provide citations.

7. Be concise, factual, and directly answer the user's question.
"""


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Build numbered context from retrieved chunks."""

    context_parts = []

    for i, chunk in enumerate(chunks, start=1):
        metadata_parts = []

        if chunk.document_name:
            metadata_parts.append(
                f"Document: {chunk.document_name}"
            )

        if chunk.section:
            metadata_parts.append(
                f"Section: {chunk.section}"
            )

        if chunk.page_number is not None:
            metadata_parts.append(
                f"Page: {chunk.page_number}"
            )

        if chunk.sheet_name:
            metadata_parts.append(
                f"Sheet: {chunk.sheet_name}"
            )

        metadata_str = ""

        if metadata_parts:
            metadata_str = (
                "\nSource: " + " | ".join(metadata_parts)
            )

        context_parts.append(
            f"[{i}]\n"
            f"{chunk.content}"
            f"{metadata_str}"
        )

    return "\n\n".join(context_parts)


def build_user_prompt(
    query: str,
    chunks: list[RetrievedChunk],
) -> str:
    """Build the user prompt containing context and question."""

    context = build_context(chunks)

    return f"""Context:

{context}

Question:

{query}

Answer directly using the context above. Cite factual claims using [n].
When the question involves a threshold, range, approval level, or escalation
boundary, state the relevant tier or range explicitly so the basis for the
answer is clear.

If the context does not contain enough information to determine the answer,
respond exactly:

"I don't have enough context to answer this question."

Do not provide citations when using the insufficient-context response.
"""
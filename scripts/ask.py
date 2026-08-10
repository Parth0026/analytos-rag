#!/usr/bin/env python
"""CLI tool for asking questions with RAG."""

import argparse
import logging
import sys

from src.config import Settings
from src.embeddings.embedder import Embedder
from src.generation.generator import RagGenerator
from src.ingestion.utils.logging_config import get_logger
from src.search.query_embedder import QueryEmbedder
from src.search.retriever import Retriever
from src.search.search_client import get_search_client


logger = get_logger(__name__)


def main():
    """Run the RAG query CLI."""

    parser = argparse.ArgumentParser(
        description="Ask a question and get a grounded RAG answer with citations."
    )

    parser.add_argument(
        "query",
        type=str,
        help="Question to ask the RAG system",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve (default: 5)",
    )

    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Enable Azure AI Search semantic reranking.",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print verbose output",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        # ---------------------------------------------------------
        # 1. Load configuration
        # ---------------------------------------------------------
        settings = Settings.from_env()

        # ---------------------------------------------------------
        # 2. Initialize embedding components
        # ---------------------------------------------------------
        embedder = Embedder(settings)
        query_embedder = QueryEmbedder(embedder)

        # ---------------------------------------------------------
        # 3. Initialize Azure AI Search client
        # ---------------------------------------------------------
        search_client = get_search_client(settings)

        # ---------------------------------------------------------
        # 4. Initialize retriever
        # ---------------------------------------------------------
        retriever = Retriever(
            search_client=search_client,
            query_embedder=query_embedder,
            semantic_config_name=settings.semantic_config_name,
        )

        # ---------------------------------------------------------
        # 5. Initialize RAG generator
        # ---------------------------------------------------------
        generator = RagGenerator(settings)

        # ---------------------------------------------------------
        # 6. Retrieve relevant chunks
        # ---------------------------------------------------------
        logger.info("Query: %s", args.query)

        retrieval_result = retriever.search(
            args.query,
            top_k=args.top_k,
            rerank=args.rerank,
        )

        logger.info(
            "Retrieved %d chunks.",
            len(retrieval_result.results),
        )

        # ---------------------------------------------------------
        # 7. Generate grounded answer
        # ---------------------------------------------------------
        logger.info("Generating answer...")

        answer_result = generator.generate(retrieval_result)

        # ---------------------------------------------------------
        # 8. Print answer
        # ---------------------------------------------------------
        print("\n" + "=" * 80)
        print("ANSWER")
        print("=" * 80)
        print(answer_result.answer)

        # ---------------------------------------------------------
        # 9. Print grounding status
        # ---------------------------------------------------------
        status = "GROUNDED" if answer_result.grounded else "UNGROUNDED"

        print(
            f"\n{status} "
            f"(citations: {len(answer_result.citations)})"
        )

        # ---------------------------------------------------------
        # 10. Print citations
        # ---------------------------------------------------------
        if answer_result.citations:
            print("\n" + "=" * 80)
            print("SOURCES")
            print("=" * 80)

            for citation in answer_result.citations:
                print(
                    f"\n[{citation.number}] "
                    f"{citation.document_name}"
                )

                if citation.section:
                    print(
                        f"    Section: {citation.section}"
                    )

                if citation.page_number is not None:
                    print(
                        f"    Page: {citation.page_number}"
                    )

                if citation.sheet_name:
                    print(
                        f"    Sheet: {citation.sheet_name}"
                    )

                print(
                    f"    Chunk ID: {citation.chunk_id}"
                )

        return 0

    except Exception as exc:
        logger.error("Error: %s", exc)
        print(f"\nError: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
"""Manual CLI for exercising Stage 3/4 retrieval against the real Azure AI
Search index. Not a UI - prints plain text for manual eyeballing of result
quality (see the Stage 3/4 smoke-test checklists).

Usage:
    python scripts/query_search.py --query "What is the travel reimbursement limit?"
    python scripts/query_search.py --query "..." --top-k 5 --department Finance --is-current true

    # Stage 4: semantic reranking (off by default, matching Stage 3 behavior)
    python scripts/query_search.py --query "..." --rerank
    python scripts/query_search.py --query "..." --no-rerank
    python scripts/query_search.py --query "..." --rerank --candidate-k 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python scripts\query_search.py` from the project root
# without installing the package - same pattern already used by
# scripts/build_search_index.py.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Settings
from src.embeddings.embedder import Embedder
from src.search.models import RetrievalResult
from src.search.query_embedder import QueryEmbedder
from src.search.retriever import Retriever
from src.search.search_client import get_search_client


def _parse_bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in ("true", "1", "yes"):
        return True
    if lowered in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Expected true/false, got: {value!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manual retrieval query against analytos-chunks.")
    parser.add_argument("--query", required=True, help="Natural-language query.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results (default 5).")
    parser.add_argument("--department", default=None)
    parser.add_argument("--document-type", default=None)
    parser.add_argument("--is-current", type=_parse_bool, default=None)
    parser.add_argument("--version", default=None)
    parser.add_argument("--content-type", default=None)

    # Stage 4: semantic reranking. Default is --no-rerank, matching
    # Stage 3 behavior exactly when this flag is omitted.
    parser.add_argument(
        "--rerank",
        dest="rerank",
        action="store_true",
        help="Apply Azure AI Search semantic ranking over the hybrid candidate set.",
    )
    parser.add_argument(
        "--no-rerank",
        dest="rerank",
        action="store_false",
        help="Skip semantic ranking (default) - hybrid BM25+vector+RRF only.",
    )
    parser.set_defaults(rerank=False)
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=50,
        help="Candidate pool size for semantic ranking (only used with --rerank; default 50).",
    )
    return parser


def _preview(content: str | None, length: int = 180) -> str:
    if not content:
        return ""
    content = " ".join(content.split())  # collapse whitespace/newlines
    if len(content) <= length:
        return content
    return content[:length].rstrip() + "..."


def print_results(result: RetrievalResult, rerank: bool) -> None:
    print(f"\nQuery: {result.query!r}")
    print(f"Reranking: {'ON' if rerank else 'OFF'}")
    print(f"Applied filter: {result.applied_filter or '(none)'}")
    print(f"Requested top_k: {result.top_k}")
    print(f"Results returned: {len(result.results)}\n")

    if not result.results:
        print("No results.")
        return

    for chunk in result.results:
        location = (
            f"page {chunk.page_number}"
            if chunk.page_number is not None
            else (f"sheet '{chunk.sheet_name}'" if chunk.sheet_name else "n/a")
        )
        print(f"--- Rank {chunk.rank} " + "-" * 50)
        print(f"Document:        {chunk.document_name} ({chunk.document_type})")
        print(f"Section:         {chunk.section or 'n/a'}")
        print(f"Location:        {location}")
        print(f"Department:      {chunk.department}")
        print(f"Version:         {chunk.version}   is_current: {chunk.is_current}")
        print(f"Score:           {chunk.score}")
        print(f"Reranker score:  {chunk.reranker_score if chunk.reranker_score is not None else 'n/a'}")
        print(f"Content:         {_preview(chunk.content)}")
        print()


def main() -> int:
    args = build_arg_parser().parse_args()

    settings = Settings.from_env()
    embedder = Embedder(settings)
    query_embedder = QueryEmbedder(embedder)
    search_client = get_search_client(settings)
    retriever = Retriever(
        search_client, query_embedder, semantic_config_name=settings.semantic_config_name
    )

    result = retriever.search(
        args.query,
        top_k=args.top_k,
        rerank=args.rerank,
        candidate_k=args.candidate_k,
        department=args.department,
        document_type=args.document_type,
        is_current=args.is_current,
        version=args.version,
        content_type=args.content_type,
    )
    print_results(result, rerank=args.rerank)
    return 0


if __name__ == "__main__":
    sys.exit(main())

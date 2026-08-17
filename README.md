# Grounded Enterprise Rag

A production-oriented Retrieval-Augmented Generation (RAG) system for answering enterprise policy and business-document questions using grounded retrieval, Azure AI Search, and Azure OpenAI.

The system ingests PDF, DOCX, and XLSX documents, converts them into structure-aware searchable chunks with metadata, generates embeddings, indexes them in Azure AI Search, retrieves relevant context using hybrid BM25 + vector search, optionally applies Azure semantic reranking, and generates concise grounded answers with validated source citations.

The core goal: answer enterprise document questions from retrieved company content only — never from the model's unsupported external knowledge — and make that boundary auditable via citations.

---

## Problem

Enterprise documents contain critical information across policies, procedures, benefits documents, spreadsheets, and approval matrices. Traditional keyword search can find relevant text but does not reliably answer natural-language questions while preserving source context.

Grounded Enterprise Rag RAG combines hybrid retrieval, metadata-aware search, semantic reranking, and grounded LLM generation to answer these questions while maintaining traceable citations back to the source documents.

---

## Architecture

```
Documents
    │
    ▼
Document Ingestion  (PDF / DOCX / XLSX parsers)
    │
    ▼
Text Normalization
    │
    ▼
Structure-aware Chunking
    │
    ▼
Metadata + Version Resolution
    │
    ▼
Azure OpenAI Embeddings  (text-embedding-3-large, 3072-dim)
    │
    ▼
Azure AI Search Index  (Grounded Enterprise Rag-chunks)

                                User Query
                                    │
                                    ▼
                             Query Embedding
                                    │
                                    ▼
                          ┌─── Hybrid Retrieval ───┐
                          │  BM25 / keyword search  │
                          │  Vector similarity      │
                          └────────────┬────────────┘
                                       ▼
                                  RRF fusion
                                       │
                                       ▼
                      Optional Azure Semantic Reranking
                                       │
                                       ▼
                              Top-K retrieved chunks
                                       │
                                       ▼
                             Grounded RAG prompt
                                       │
                                       ▼
                                GPT-4.1-mini
                                       │
                                       ▼
                        Citation parsing + validation
                                       │
                                       ▼
                       Grounded / Ungrounded answer
                          + source metadata
```

Ingestion and retrieval share the same chunk representation — the chunk retrieved by Azure AI Search is the same object used to build the LLM context and the citation metadata, so there's no translation layer between "what was searched" and "what was cited."

---

## Key Capabilities

- **Multi-format document ingestion** — PDF, DOCX, and XLSX parsers behind a common abstraction, with per-document failure isolation.
- **Structure-aware chunking** — preserves sections, pages, sheets, and tables instead of splitting on arbitrary character counts.
- **Metadata-aware retrieval** — document name, section, page, sheet, department, type, and version travel with every chunk.
- **Hybrid BM25 + vector retrieval** — combines keyword and semantic search via Reciprocal Rank Fusion.
- **Optional semantic reranking** — Azure AI Search semantic ranking as a configurable refinement stage, not a hard dependency.
- **Grounded generation** — GPT-4.1-mini answers only from retrieved context, with an explicit insufficient-context fallback.
- **Citation validation** — generated `[n]` citations are validated against the retrieved chunks, preventing invalid or hallucinated citation references from being treated as real sources.
- **Resilience** — retryable API/rate-limit errors use exponential backoff; ingestion failures don't take down the whole run.

---

## Document Ingestion Pipeline

Entry point: `src/ingestion/pipeline.py`

1. Recursive document discovery under the input directory.
2. Supported-extension filtering (`.pdf`, `.docx`, `.xlsx`; Office lock files prefixed `~$` are ignored).
3. Parser dispatch to the format-specific parser (`src/ingestion/parsers/`).
4. Text normalization (`src/ingestion/utils/text_utils.py`).
5. Structure-aware chunking (`src/ingestion/chunker.py`).
6. Metadata preservation and department/version resolution (`src/ingestion/metadata/`).
7. Chunk output generation.

A failure in one document does not terminate the run. The pipeline returns an `IngestionResult` containing `chunks`, `documents`, and `failed_documents`, plus a summary of documents parsed, documents failed, total chunks, and counts by content type. This matters for enterprise document sets, where a single malformed file (a corrupted PDF, a password-protected DOCX) is common and shouldn't block ingesting everything else.

**Why structure-aware chunking:** enterprise documents encode meaning in their structure — an approval matrix is a table, a policy clause belongs to a numbered section. Chunking that ignores this produces fragments that are hard to cite accurately and easy to misinterpret. Preserving section/page/sheet boundaries keeps chunks semantically coherent and keeps citations pointing at a real, findable location in the source document.

---

## Search & Retrieval

Relevant source files: `src/search/indexer.py`, `src/search/index_schema.py`, `src/search/retriever.py`, `src/search/search_client.py`, `src/search/query_embedder.py`, `src/search/models.py`

**Index:** `Grounded Enterprise Rag-chunks` (Azure AI Search, Basic tier).

**Retrieval strategy:**

1. **BM25 / keyword search** — strong for exact enterprise terminology: policy names, identifiers, specific phrases.
2. **Vector similarity search** — strong when the user's wording differs from the source document's wording.
3. **RRF fusion** — combines both result sets into a single ranked candidate list.
4. **Optional semantic reranking** — configured under `Grounded Enterprise Rag-semantic-config`, applied as a refinement stage after fusion, not a mandatory step for every query.

The retriever exposes configurable `top_k`, `candidate_k`, metadata filters, semantic configuration, and reranking enable/disable — so retrieval behavior can be tuned per use case without code changes.

**Filtering:** the search CLI supports `--department`, `--document-type`, `--is-current`, `--version`, and `--content-type`, allowing questions to be scoped to a relevant document subset (e.g., only current-version HR policies).

---

## Query Flow

For each user question:

1. The query is converted into an embedding.
2. Azure AI Search performs keyword and vector retrieval.
3. Results are combined using Reciprocal Rank Fusion.
4. Optional semantic reranking improves candidate ordering.
5. The top-K chunks are passed to the generation layer.
6. GPT-4.1-mini generates an answer using only the retrieved context.
7. `[n]` citations are extracted from the response.
8. Citations are validated against the actual retrieved chunks.
9. The system returns the answer together with source metadata and grounding status.

---

## RAG Generation & Grounding

Relevant source files: `src/generation/generator.py`, `src/generation/models.py`, `src/generation/prompts.py`

The generator takes a `RetrievalResult` (query, retrieved chunks, filters, top_k). If retrieval returns nothing, generation short-circuits and returns the insufficient-context response without calling the model.

Otherwise it:

1. Builds the grounded prompt from the retrieved chunks.
2. Sends context + question to GPT-4.1-mini.
3. Extracts the generated answer.
4. Parses `[n]` citations.
5. Validates citation numbers against the retrieved chunk set.
6. Maps valid citations back to chunks.
7. Constructs `Citation` objects with full source metadata.
8. Marks the answer `GROUNDED` or `UNGROUNDED`.

**Grounding philosophy:**

- Use only retrieved context; no outside knowledge.
- Allow synthesis across multiple retrieved chunks.
- Allow direct, standard inference from structured data (e.g., tables).
- Match natural-language question wording to structured policy information even when phrasing differs.
- Require `[n]` citations for factual claims; never invent citation numbers or source metadata.
- Refuse with an exact, fixed message when the answer genuinely can't be determined from context.

**Engineering lesson — prompt grounding was over-restrictive initially.** The first version of the grounding prompt stacked several overlapping negative constraints ("only explicitly supported," "do not infer," "refuse if not explicit," "never treat related concepts as equivalent"). In practice this caused GPT-4.1-mini to refuse questions where the answer was clearly present but required matching natural-language phrasing to a structured table row — for example, asking about the threshold "before manager approval is required" against a table stating "Up to $500 → Direct Manager." The table doesn't literally say "$500 requires zero approval," but it does establish $500 as the ceiling of the first approval tier, and a grounded system should be able to make that inference. The prompt was simplified and rebalanced to explicitly permit this class of structured-data inference while still prohibiting external knowledge, unsupported equivalences, and invented citations. This is grounded inference over retrieved data — not open-ended reasoning or hallucination allowance.

---

## Citation System

The model cites supporting evidence inline using `[n]`, e.g.:

> The expense amount up to $500 requires Direct Manager approval [1].

Citation handling:

- Parsed with a numeric regex over the generated text.
- Invalid citation numbers (not matching a retrieved chunk) are discarded.
- Duplicate citations are deduplicated, preserving first-seen order.
- Citation numbers map 1:1 to retrieved chunks using 1-based numbering.
- Each `Citation` carries chunk ID, document name, section, page number, and sheet name (where applicable).

An answer is marked `GROUNDED` only when it contains at least one valid citation; otherwise it's `UNGROUNDED`. This keeps generated text, retrieved evidence, and grounding status as three distinct, independently inspectable outputs rather than a single opaque answer string.

---

## Design Decisions / Engineering Notes

**Why hybrid retrieval instead of pure vector search.** Enterprise queries mix exact terminology (policy names, document IDs) with paraphrased natural-language questions. BM25 alone misses semantic paraphrase; vector search alone can under-rank exact-term matches. RRF fusion gets the benefit of both without hand-tuning a blend weight.

**Why metadata is preserved end-to-end.** Without metadata, retrieved text is anonymous — an answer can't say where it came from, and different versions of the same policy can't be distinguished. Carrying document name, section, page, department, and version through ingestion, indexing, and citation lets the system point every answer back to an exact, current, verifiable location in a source document.

**Why semantic reranking is optional.** It's a refinement stage on top of RRF-fused results, not a retrieval requirement — useful when available, not a hard dependency, and gated by the project's Free-tier semantic ranker allowance (1,000 requests/month at the current configuration).

**Why the grounding prompt was simplified.** See the grounding-strategy note above — too many overlapping negative constraints made a smaller model (GPT-4.1-mini) over-conservative to the point of refusing answerable questions. Fewer, clearer rules plus explicit permission for structured-data inference fixed this without weakening the "no external knowledge" guarantee.

**Why citation validation happens after generation.** The model isn't trusted to self-police citation correctness. Citations are parsed and validated against the actual retrieved chunk set post-hoc, so an invalid or hallucinated `[n]` reference can never silently pass through as a real source.

**Why document ingestion failures are isolated.** Real document sets contain malformed or unreadable files. Isolating failures per document (rather than aborting the whole ingestion run) keeps the pipeline usable on messy, real-world input.

**Why retry logic exists.** Azure OpenAI calls are subject to rate limiting and transient API errors. Retryable errors (`RateLimitError`, `APIError`) are retried with exponential backoff (`max_retries=5`, `retry_backoff_seconds=2.0`); unexpected errors are not retried and a `RuntimeError` is raised after retry exhaustion, so failures are visible rather than silently swallowed.

---

## Project Structure

```
Grounded Enterprise Rag-rag/
│
├── app/
├── architecture/
├── data/
├── evaluation/
│
├── scripts/
│   ├── ask.py
│   ├── build_search_index.py
│   ├── query_search.py
│   └── run_ingestion.py
│
├── src/
│   ├── chunk_loader.py
│   ├── config.py
│   │
│   ├── embeddings/
│   │   └── embedder.py
│   │
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── generator.py
│   │   ├── models.py
│   │   └── prompts.py
│   │
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── chunker.py
│   │   ├── config.py
│   │   ├── models.py
│   │   ├── pipeline.py
│   │   │
│   │   ├── metadata/
│   │   │   ├── department.py
│   │   │   └── versioning.py
│   │   │
│   │   ├── parsers/
│   │   │   ├── base.py
│   │   │   ├── pdf_parser.py
│   │   │   ├── docx_parser.py
│   │   │   └── xlsx_parser.py
│   │   │
│   │   └── utils/
│   │       ├── hashing.py
│   │       ├── logging_config.py
│   │       └── text_utils.py
│   │
│   └── search/
│       ├── indexer.py
│       ├── index_schema.py
│       ├── models.py
│       ├── query_embedder.py
│       ├── retriever.py
│       └── search_client.py
│
├── tests/
│   └── test_generation/
│       ├── conftest.py
│       ├── test_generator.py
│       └── test_prompts.py
│
├── .env
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Configuration

Configuration is environment-driven via `src/config.py` (`python-dotenv`). No credentials are hard-coded anywhere in the codebase.

**Azure AI Search**
```
AZURE_SEARCH_ENDPOINT
AZURE_SEARCH_API_KEY
AZURE_SEARCH_INDEX_NAME
AZURE_SEARCH_SEMANTIC_CONFIG_NAME
```

**Embeddings**
```
AZURE_OPENAI_ENDPOINT
AZURE_OPENAI_API_KEY
AZURE_OPENAI_EMBEDDING_DEPLOYMENT
AZURE_OPENAI_EMBEDDING_DIMENSIONS
AZURE_OPENAI_API_VERSION
```

**Generation (Microsoft Foundry / Azure OpenAI-compatible)**
```
AZURE_OPENAI_CHAT_ENDPOINT
AZURE_OPENAI_CHAT_API_KEY
AZURE_OPENAI_CHAT_DEPLOYMENT
```

Current chat deployment: `gpt-4.1-mini`, served from a Microsoft Foundry / Azure OpenAI-compatible chat endpoint.

Embeddings and generation are deliberately configured as separate concerns (separate endpoint, separate API key, separate deployment name each), reflecting that they can be backed by different Azure resources.

`.env.example` documents required variables with placeholder values only. The real `.env` is git-ignored.

---

## Installation

```bash
# create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# install dependencies
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in the Azure AI Search and Azure OpenAI / Foundry values described above.

---

## Usage

**1. Ingest documents (parse → normalize → chunk):**
```bash
python scripts/run_ingestion.py --input data/ --output data/processed/chunks.jsonl
```

Dry run (no output written):
```bash
python scripts/run_ingestion.py --input data/ --dry-run
```

This stage does not generate embeddings or touch Azure AI Search — that's handled separately.

**2. Build the search index (embeddings + indexing):**
```bash
python scripts/build_search_index.py
```

**3. Query the search index directly:**
```bash
python -m scripts.query_search --query "What are the approval requirements for travel expenses?"
```
`--query` is required and must be passed as a named argument (not positionally).

**4. Ask an end-to-end question (retrieval + generation + citations):**
```bash
python -m scripts.ask "If an employee spends $3,000, who needs to approve the expense?"
```

Expected output style:
```
An expense of $3,000 falls within the range of $2,500 – $10,000, which requires
approval from the Department VP according to the approval matrix [1].

GROUNDED (citations: 1)

[1] ExpensePolicy.pdf
    Section: 7. Approval Matrix
    Page: 2
```

---

## Example Questions

**What are the approval requirements for travel expenses?**
Returns the full approval matrix (Up to $500 → Direct Manager; $500–$2,500 → Department Director; $2,500–$10,000 → Department VP; Above $10,000 → VP + Finance Business Partner) along with reimbursement requirements (ExpensePath submission, 30-day window, itemized receipts for expenses ≥ $25), citing both `ExpensePolicy.pdf` and `TravelPolicy.docx`.

**If an employee spends $3,000, who needs to approve the expense?**
> An expense of $3,000 falls within the range of $2,500 – $10,000, which requires approval from the Department VP according to the approval matrix [1].

**What is the maximum expense amount that requires Direct Manager approval?**
> The maximum expense amount that requires Direct Manager approval is up to $500. Expenses above $500 require approval from higher levels such as Department Director or above [1].

**Does the company provide employees with stock options?**
> The company provides an employee stock purchase plan with a 15% discount and two 6-month offering periods per year, but this is not the same as stock options. There is no mention of stock options specifically in the provided context [1].

This shows the system correctly declining to equate semantically related but distinct concepts without direct evidence.

**What is the company's policy for purchasing private jets?**
> I don't have enough context to answer this question.

`UNGROUNDED (citations: 0)` — no relevant document content exists in the index, so the system refuses rather than guessing.

---

## Testing

```bash
python -m pytest -v
```

**148 tests passing** at the current checkpoint, including a dedicated generation test suite (19 tests) covering:

- Empty retrieval handling
- Valid citation extraction
- Invalid citation filtering
- Duplicate citation deduplication
- Ungrounded-answer handling
- Rate-limit retry behavior
- API error retry behavior
- Final retry-exhaustion failure
- Correct model deployment / temperature / max-token configuration
- Citation parsing correctness
- Prompt construction and context numbering
- Metadata inclusion in prompts
- Grounding-instruction presence in prompts

Broader coverage spans retrieval/generation integration, citation integrity, prompt construction, grounding behavior, API retry behavior, configuration, ingestion, and search — the goal being that changes to prompts, retrieval logic, or citation parsing can't silently break grounding without a test failing.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Retrieval index | Azure AI Search (Basic tier) — index `Grounded Enterprise Rag-chunks` |
| Retrieval strategy | Hybrid BM25 + vector search, RRF fusion, optional semantic reranking (Free plan, 1,000 requests/month) |
| Embeddings | Azure OpenAI `text-embedding-3-large`, 3072 dimensions |
| Generation | GPT-4.1-mini via Microsoft Foundry / Azure OpenAI-compatible endpoint |
| Document parsing | PDF, DOCX, XLSX parsers |
| Config | `python-dotenv`, environment-driven |
| Testing | `pytest` |
| Core libraries | `openai`, Azure Search SDK (`12.0.0`), `numpy`/`pandas` where applicable |

SDK versions reflect the current project environment (OpenAI SDK `2.53.0`) and are not claimed as universal requirements.

---

## Security

- No credentials are hard-coded in source, tests, or documentation.
- All secrets are environment-driven via `.env`, which is excluded from version control (`.env`, `.env.*` ignored; `.env.example` explicitly un-ignored).
- `.env.example` contains placeholder values only.
- `.gitignore` additionally excludes Python build artifacts, virtual environments, test/coverage caches, IDE directories, OS files, and logs.

---

## Limitations

- Answer quality depends on retrieval quality and the relevance of retrieved context.
- The system can only answer questions supported by indexed documents.
- Citation validation verifies citation references against retrieved chunks but does not independently fact-check the generated prose.
- Semantic reranking availability depends on the configured Azure AI Search tier and quota.
- The current interface is CLI-based.

---

## Current Status

**Implemented:**
- Document ingestion (PDF/DOCX/XLSX parsing)
- Text normalization and structure-aware chunking
- Metadata handling and version resolution
- Embedding generation (`text-embedding-3-large`)
- Azure AI Search indexing
- Hybrid BM25 + vector retrieval with RRF
- Optional semantic reranking
- Grounded generation with GPT-4.1-mini
- Citation extraction and validation, with grounded/ungrounded status reporting
- Retry handling for rate-limit/API errors
- Environment-based configuration
- Automated test suite (148 tests passing)

**Remaining:**
- Final documentation cleanup
- Repository cleanup
- Final smoke testing
- GitHub/repository presentation

The underlying RAG pipeline itself is functionally complete; no frontend, API server, authentication, CI/CD, or deployment infrastructure exists in the current project and none is claimed.

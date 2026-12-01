"""Interactive CLI to ingest PDF and Excel files from data/raw_docs/ and chat with citations."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.assistant.guardrails.grounding import GroundedGenerator  # noqa: E402
from src.assistant.ingestion.indexer import HybridIndexer  # noqa: E402
from src.assistant.ingestion.parser import (  # noqa: E402
    SUPPORTED_EXTENSIONS,
    DocumentChunk,
    parse_and_chunk_file,
)
from src.assistant.retrieval.vector_search import HybridRetriever, RetrievedChunk  # noqa: E402

RAW_DOCS_DIR = PROJECT_ROOT / "data" / "raw_docs"
COLLECTION_NAME = "knowledge_base"


def _format_cited_sources(
    citations: list[str],
    chunks: list[RetrievedChunk],
) -> list[str]:
    """Resolve citation IDs to source metadata and rerank scores for display."""
    by_full_id = {f"{chunk.doc_id}:{chunk.chunk_id}": chunk for chunk in chunks}
    by_chunk_id = {chunk.chunk_id: chunk for chunk in chunks}

    lines: list[str] = []
    seen: set[str] = set()
    for raw_citation in citations:
        normalized = raw_citation.strip().strip("[]")
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)

        chunk = by_full_id.get(normalized) or by_chunk_id.get(normalized)
        if chunk is not None:
            lines.append(
                f"  - [{chunk.doc_id}:{chunk.chunk_id}] "
                f"({chunk.source_file}, page/sheet {chunk.page_number}, "
                f"rerank_score={chunk.rerank_score:.4f})"
            )
        else:
            lines.append(f"  - [{normalized}] (not found in retrieved top-k)")
    return lines


def main() -> int:
    """Load supported documents, index into in-memory Qdrant, and run interactive QA."""
    doc_files = sorted(
        path
        for path in RAW_DOCS_DIR.iterdir()
        if path.is_file()
        and not path.name.startswith("~$")
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not doc_files:
        exts = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        print(f"No supported documents ({exts}) found in {RAW_DOCS_DIR}. Add a file and retry.")
        return 1

    all_chunks: list[DocumentChunk] = []
    for doc_path in doc_files:
        chunks = parse_and_chunk_file(doc_path)
        all_chunks.extend(chunks)
        print(f"Parsed {len(chunks)} chunks from {doc_path.name}")

    if not all_chunks:
        print("No extractable text found in the provided documents.")
        return 1

    indexer = HybridIndexer()
    indexed_count = indexer.index_chunks(all_chunks, collection_name=COLLECTION_NAME)
    print(f"Indexed {indexed_count} chunks into '{COLLECTION_NAME}'.")

    retriever = HybridRetriever(
        client=indexer.client,
        dense_model=indexer.dense_model,
        sparse_model=indexer.sparse_model,
    )
    generator = GroundedGenerator()

    print("\nAsk questions about your documents (type 'exit' to quit).")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Exiting.")
            break

        retrieved_chunks = retriever.search(
            question,
            collection_name=COLLECTION_NAME,
            top_k=5,
        )
        result = generator.generate(question, retrieved_chunks)

        print(f"\nAnswer (grounded={result.has_sufficient_context}):\n{result.answer}")
        print("\nCited Sources:")
        source_lines = _format_cited_sources(result.citations, retrieved_chunks)
        if source_lines:
            for line in source_lines:
                print(line)
        else:
            print("  (none)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

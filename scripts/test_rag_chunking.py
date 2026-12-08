from pathlib import Path

from src.rag.document_loader import (
    SUPPORTED_EXTENSIONS,
    load_file,
)
from src.rag.text_splitter import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    split_documents,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw"

EXCLUDED_DIRECTORIES = {
    "resumes",
    "hr",
    "sales",
    "tickets",
    "telco",
}


def find_corpus_files() -> list[Path]:
    files = []

    for path in RAW_ROOT.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        relative_parts = path.relative_to(RAW_ROOT).parts

        if any(
            part.lower() in EXCLUDED_DIRECTORIES
            for part in relative_parts[:-1]
        ):
            continue

        files.append(path)

    return sorted(files)


def main() -> None:
    print("=" * 65)
    print("RAG TEXT CHUNKING TEST")
    print("=" * 65)

    corpus_files = find_corpus_files()

    source_documents = []

    for file_path in corpus_files:
        loaded_documents = load_file(file_path, RAW_ROOT)
        source_documents.extend(loaded_documents)

    print(f"Source files: {len(corpus_files)}")
    print(f"Source records: {len(source_documents)}")
    print(f"Chunk size: {DEFAULT_CHUNK_SIZE}")
    print(f"Chunk overlap: {DEFAULT_CHUNK_OVERLAP}")

    chunks = split_documents(
        source_documents,
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
    )

    chunk_lengths = [
        len(chunk.page_content)
        for chunk in chunks
    ]

    total_characters = sum(chunk_lengths)

    print("\n" + "=" * 65)
    print("CHUNKING SUMMARY")
    print("=" * 65)

    print(f"Source records: {len(source_documents)}")
    print(f"Generated chunks: {len(chunks)}")
    print(f"Total chunk characters: {total_characters:,}")

    if chunk_lengths:
        print(f"Smallest chunk: {min(chunk_lengths)} characters")
        print(f"Largest chunk: {max(chunk_lengths)} characters")
        print(
            f"Average chunk: "
            f"{total_characters / len(chunks):.2f} characters"
        )

    oversized_chunks = [
        chunk for chunk in chunks
        if len(chunk.page_content) > DEFAULT_CHUNK_SIZE
    ]

    required_metadata = {
        "source_file",
        "source_path",
        "file_type",
        "category",
        "document_id",
        "chunk_id",
        "chunk_index",
        "start_index",
        "chunk_characters",
    }

    invalid_metadata = [
        chunk for chunk in chunks
        if not required_metadata.issubset(chunk.metadata.keys())
    ]

    unique_chunk_ids = {
        chunk.metadata["chunk_id"]
        for chunk in chunks
    }

    print("\n" + "=" * 65)
    print("VALIDATION")
    print("=" * 65)

    print(f"Oversized chunks: {len(oversized_chunks)}")
    print(f"Chunks missing required metadata: {len(invalid_metadata)}")
    print(f"Unique chunk IDs: {len(unique_chunk_ids)}")
    print(f"Total chunks: {len(chunks)}")

    if len(unique_chunk_ids) != len(chunks):
        print("WARNING: Duplicate chunk IDs detected")

    category_counts = {}

    for chunk in chunks:
        category = chunk.metadata["category"]
        category_counts[category] = (
            category_counts.get(category, 0) + 1
        )

    print("\nChunks by category:")

    for category, count in sorted(category_counts.items()):
        print(f" {category}: {count}")

    if chunks:
        sample = chunks[0]

        print("\n" + "=" * 65)
        print("FIRST GENERATED CHUNK")
        print("=" * 65)

        print("Metadata:")
        print(sample.metadata)

        print("\nText:")
        print(sample.page_content)

    if oversized_chunks:
        raise AssertionError(
            "Some chunks exceed the configured chunk size"
        )

    if invalid_metadata:
        raise AssertionError(
            "Some chunks are missing required metadata"
        )

    if len(unique_chunk_ids) != len(chunks):
        raise AssertionError("Chunk IDs are not unique")

    print("\nRAG TEXT CHUNKING TEST COMPLETED")


if __name__ == "__main__":
    main()
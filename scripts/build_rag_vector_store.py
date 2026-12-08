from pathlib import Path

from src.rag.document_loader import (
    SUPPORTED_EXTENSIONS,
    load_file,
)
from src.rag.text_splitter import split_documents
from src.rag.embedding_model import (
    DEFAULT_EMBEDDING_MODEL,
    generate_embeddings,
    load_embedding_model,
)
from src.rag.qdrant_store import (
    COLLECTION_NAME,
    create_collection,
    create_qdrant_client,
    search_chunks,
    store_chunks,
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
    print("RAG EMBEDDING AND QDRANT BUILD")
    print("=" * 65)

    print("\nSTEP 1: Loading source documents")

    corpus_files = find_corpus_files()
    source_documents = []

    for file_path in corpus_files:
        source_documents.extend(
            load_file(file_path, RAW_ROOT)
        )

    print(f"Source files: {len(corpus_files)}")
    print(f"Source records: {len(source_documents)}")

    print("\nSTEP 2: Splitting documents")

    chunks = split_documents(source_documents)

    print(f"Generated chunks: {len(chunks)}")

    if not chunks:
        raise ValueError("No chunks were generated")

    print("\nSTEP 3: Loading embedding model")
    print(f"Model: {DEFAULT_EMBEDDING_MODEL}")

    model = load_embedding_model()

    print(
        "Embedding dimensions:",
        model.get_sentence_embedding_dimension(),
    )

    print("\nSTEP 4: Generating embeddings")

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    embeddings = generate_embeddings(
        texts,
        model,
    )

    print(f"Embedding count: {len(embeddings)}")
    print(f"Vector shape: {embeddings.shape}")

    print("\nSTEP 5: Connecting to Qdrant")

    client = create_qdrant_client()

    try:
        create_collection(
            client,
            vector_size=embeddings.shape[1],
        )

        print("\nSTEP 6: Storing vectors")

        stored_count = store_chunks(
            client,
            chunks,
            embeddings,
            batch_size=64,
        )

        print(f"Vectors submitted: {stored_count}")

        print("\nSTEP 7: Verifying collection")

        collection_info = client.get_collection(
            COLLECTION_NAME
        )

        actual_count = client.count(
            collection_name=COLLECTION_NAME,
            exact=True,
        ).count

        print(f"Collection: {COLLECTION_NAME}")
        print(f"Stored point count: {actual_count}")
        print(
            "Collection vector size:",
            collection_info.config.params.vectors.size,
        )

        if actual_count != len(chunks):
            raise AssertionError(
                f"Expected {len(chunks)} points, "
                f"found {actual_count}"
            )

        print("\nSTEP 8: Testing semantic search")

        test_query = (
            "How many days of annual leave do employees receive?"
        )

        print(f"Query: {test_query}")

        query_embedding = generate_embeddings(
            [test_query],
            model,
        )[0]

        results = search_chunks(
            client,
            query_embedding,
            limit=5,
        )

        for index, result in enumerate(results, start=1):
            payload = result.payload or {}

            print(f"\nResult {index}")
            print(f"Score: {result.score:.4f}")
            print(
                f"Source: {payload.get('source_file')}"
            )
            print(
                f"Page: {payload.get('page_number')}"
            )
            print(
                f"Category: {payload.get('category')}"
            )
            print(
                "Text:",
                payload.get("text", "")[:350],
            )

        if not results:
            raise AssertionError(
                "Qdrant search returned no results"
            )

        print("\nRAG EMBEDDING AND QDRANT BUILD COMPLETED")

    finally:
        client.close()


if __name__ == "__main__":
    main()

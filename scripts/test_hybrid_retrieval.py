from pathlib import Path
from src.rag.document_loader import (
    SUPPORTED_EXTENSIONS,
    load_file,
)
from src.rag.text_splitter import split_documents
from src.rag.embedding_model import (
    load_embedding_model,
    generate_embeddings,
)
from src.rag.qdrant_store import (
    COLLECTION_NAME,
    create_qdrant_client,
)
from src.rag.hybrid_retriever import (
    build_bm25_index,
    search_hybrid,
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
    print("HYBRID RETRIEVAL TEST")
    print("=" * 65)

    source_documents = []

    for file_path in find_corpus_files():
        source_documents.extend(
            load_file(file_path, RAW_ROOT)
        )

    chunks = split_documents(source_documents)

    print(f"Source records: {len(source_documents)}")
    print(f"Chunks: {len(chunks)}")

    print("\nBuilding BM25 index")

    bm25_index = build_bm25_index(chunks)

    print("BM25 index created successfully")

    print("\nLoading embedding model")

    model = load_embedding_model()

    client = create_qdrant_client()

    try:
        if not client.collection_exists(COLLECTION_NAME):
            raise RuntimeError(
                "Qdrant collection does not exist. "
                "Run build_rag_vector_store first."
            )

        stored_count = client.count(
            collection_name=COLLECTION_NAME,
            exact=True,
        ).count

        if stored_count != len(chunks):
            raise RuntimeError(
                f"Qdrant contains {stored_count} points, "
                f"but the current corpus has {len(chunks)} chunks. "
                "Rebuild the vector store before searching."
            )

        print(f"Qdrant points verified: {stored_count}")

        query = (
            "How many days of annual leave "
            "do employees receive?"
        )

        print("\nSearch query:")
        print(query)

        query_embedding = generate_embeddings(
            [query],
            model,
        )[0]

        results = search_hybrid(
            query=query,
            query_embedding=query_embedding,
            bm25_index=bm25_index,
            chunks=chunks,
            qdrant_client=client,
            candidate_limit=10,
            result_limit=5,
        )

        print("\nHYBRID SEARCH RESULTS")
        print("=" * 65)

        for index, result in enumerate(results, start=1):
            metadata = result["metadata"]

            print(f"\nResult {index}")
            print(f"RRF score: {result['rrf_score']:.6f}")
            print(f"Vector rank: {result['vector_rank']}")
            print(f"BM25 rank: {result['bm25_rank']}")
            print(f"Vector score: {result['vector_score']}")
            print(f"BM25 score: {result['bm25_score']}")
            print(f"Source: {metadata.get('source_file')}")
            print(f"Page: {metadata.get('page_number')}")
            print(f"Category: {metadata.get('category')}")
            print("Text:")
            print(result["text"][:500])

        print("\nHYBRID RETRIEVAL TEST COMPLETED")

    finally:
        client.close()


if __name__ == "__main__":
    main()

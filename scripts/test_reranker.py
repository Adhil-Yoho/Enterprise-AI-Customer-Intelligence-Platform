from pathlib import Path
from sentence_transformers import SentenceTransformer
from src.rag.document_loader import load_file
from src.rag.text_splitter import split_documents
from src.rag.qdrant_store import (
    create_qdrant_client,
    COLLECTION_NAME,
)
from src.rag.hybrid_retriever import (
    build_bm25_index,
    search_hybrid,
)
from src.rag.reranker import CrossEncoderReranker


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw"

EXCLUDED_DIRECTORIES = {
    "resumes",
    "hr",
    "sales",
    "tickets",
    "telco",
}

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".csv",
}

QUERY = "How many days of annual leave do employees receive?"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CANDIDATE_LIMIT = 20
FINAL_RESULT_LIMIT = 5


def discover_files():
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


def load_and_chunk_documents():
    files = discover_files()
    records = []

    for file_path in files:
        records.extend(load_file(file_path, RAW_ROOT))

    chunks = split_documents(records)

    return files, records, chunks


def main():
    print("=" * 65)
    print("HYBRID RETRIEVAL + CROSS-ENCODER RERANKING TEST")
    print("=" * 65)

    print("\n1. LOADING DOCUMENTS")

    files, records, chunks = load_and_chunk_documents()

    print("Files:", len(files))
    print("Source records:", len(records))
    print("Chunks:", len(chunks))

    print("\n2. BUILDING BM25 INDEX")

    bm25_index = build_bm25_index(chunks)

    print("BM25 index created successfully")

    print("\n3. CONNECTING TO QDRANT")

    client = create_qdrant_client()

    try:
        info = client.get_collection(COLLECTION_NAME)

        print("Collection:", COLLECTION_NAME)
        print("Points:", info.points_count)

        if info.points_count != len(chunks):
            raise RuntimeError(
                "Docker Qdrant point count does not match "
                "the current document chunks."
            )

        print("\n4. CREATING QUERY EMBEDDING")
        print("Query:", QUERY)

        embedding_model = SentenceTransformer(
            EMBEDDING_MODEL,
            device="cpu",
        )

        query_embedding = embedding_model.encode(
            QUERY,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        print("Embedding dimensions:", len(query_embedding))

        if len(query_embedding) != 384:
            raise RuntimeError(
                "Unexpected query embedding dimensions."
            )

        print("\n5. HYBRID RETRIEVAL")

        candidates = search_hybrid(
            query=QUERY,
            query_embedding=query_embedding,
            bm25_index=bm25_index,
            chunks=chunks,
            qdrant_client=client,
            candidate_limit=CANDIDATE_LIMIT,
            result_limit=CANDIDATE_LIMIT,
        )

        print("Hybrid candidates:", len(candidates))

        if not candidates:
            raise RuntimeError(
                "Hybrid retrieval returned no candidates."
            )

        print("\n6. RESULTS BEFORE RERANKING")
        print("=" * 65)

        for rank, result in enumerate(
            candidates[:FINAL_RESULT_LIMIT],
            start=1,
        ):
            metadata = result["metadata"]

            print("\n" + "-" * 65)
            print("Rank:", rank)
            print("RRF score:", round(result["rrf_score"], 6))
            print("Vector rank:", result.get("vector_rank"))
            print("BM25 rank:", result.get("bm25_rank"))
            print("Source:", metadata.get("source_file"))
            print("Page:", metadata.get("page_number"))
            print("Category:", metadata.get("category"))
            print("Text:")
            print(result["text"][:500])

        print("\n7. LOADING CROSS-ENCODER")

        reranker = CrossEncoderReranker()

        print("Model:", reranker.model_name)

        print("\n8. CROSS-ENCODER RERANKING")

        reranked_results = reranker.rerank(
            query=QUERY,
            documents=candidates,
            top_k=FINAL_RESULT_LIMIT,
        )

        print("\n9. FINAL RESULTS AFTER RERANKING")
        print("=" * 65)

        for result in reranked_results:
            document = result["document"]
            metadata = document["metadata"]

            print("\n" + "-" * 65)
            print(
                "Reranked position:",
                result["rerank_position"],
            )
            print(
                "Cross-encoder score:",
                round(result["rerank_score"], 4),
            )
            print(
                "Original RRF score:",
                round(document["rrf_score"], 6),
            )
            print(
                "Original vector rank:",
                document.get("vector_rank"),
            )
            print(
                "Original BM25 rank:",
                document.get("bm25_rank"),
            )
            print("Source:", metadata.get("source_file"))
            print("Page:", metadata.get("page_number"))
            print("Category:", metadata.get("category"))
            print("Text:")
            print(document["text"][:500])

        print("\n" + "=" * 65)
        print("HYBRID RETRIEVAL + RERANKING TEST COMPLETED")
        print("=" * 65)

    finally:
        client.close()


if __name__ == "__main__":
    main()

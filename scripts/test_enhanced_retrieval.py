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
from src.rag.hybrid_retriever import build_bm25_index
from src.rag.query_enhancer import (
    rewrite_query,
    generate_hypothetical_document,
)
from src.rag.enhanced_retriever import search_enhanced_hybrid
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

ORIGINAL_QUERY = (
    "How many days of annual leave do employees receive?"
)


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


def load_corpus():
    source_documents = []

    for file_path in find_corpus_files():
        source_documents.extend(
            load_file(file_path, RAW_ROOT)
        )

    chunks = split_documents(source_documents)

    return source_documents, chunks


def main():
    print("=" * 70)
    print("COMPLETE ENHANCED RAG RETRIEVAL TEST")
    print("=" * 70)

    print("\n1. LOADING DOCUMENT CORPUS")

    source_documents, chunks = load_corpus()

    print("Source records:", len(source_documents))
    print("Chunks:", len(chunks))

    print("\n2. BUILDING BM25 INDEX")

    bm25_index = build_bm25_index(chunks)

    print("BM25 index created successfully")

    print("\n3. GENERATING QUERY ENHANCEMENTS")

    print("Original question:")
    print(ORIGINAL_QUERY)

    rewritten_query = rewrite_query(ORIGINAL_QUERY)

    print("\nRewritten query:")
    print(rewritten_query)

    hypothetical_document = generate_hypothetical_document(
        ORIGINAL_QUERY
    )

    print("\nHyDE passage:")
    print(hypothetical_document)

    print("\n4. LOADING EMBEDDING MODEL")

    embedding_model = load_embedding_model()

    search_inputs = [
        ORIGINAL_QUERY,
        rewritten_query,
        hypothetical_document,
    ]

    embeddings = generate_embeddings(
        search_inputs,
        embedding_model,
    )

    original_embedding = embeddings[0]
    rewritten_embedding = embeddings[1]
    hypothetical_embedding = embeddings[2]

    print("Embedding count:", len(embeddings))
    print("Embedding dimensions:", embeddings.shape)

    print("\n5. CONNECTING TO QDRANT")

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

        print("Qdrant collection:", COLLECTION_NAME)
        print("Verified Qdrant points:", stored_count)

        print("\n6. RUNNING ENHANCED HYBRID RETRIEVAL")

        fused_results = search_enhanced_hybrid(
            original_query=ORIGINAL_QUERY,
            rewritten_query=rewritten_query,
            hypothetical_document=hypothetical_document,
            original_embedding=original_embedding,
            rewritten_embedding=rewritten_embedding,
            hypothetical_embedding=hypothetical_embedding,
            bm25_index=bm25_index,
            chunks=chunks,
            qdrant_client=client,
            candidate_limit=20,
            result_limit=20,
        )

        print("Unique fused candidates:", len(fused_results))

        print("\n7. CROSS-ENCODER RERANKING")

        reranker = CrossEncoderReranker()

        reranked_results = reranker.rerank(
            query=ORIGINAL_QUERY,
            documents=fused_results,
            top_k=5,
        )

        print("\nFINAL TOP 5 RESULTS")
        print("=" * 70)

        for result in reranked_results:
            candidate = result["document"]
            metadata = candidate["metadata"]

            print("\n" + "-" * 70)
            print("Final rank:", result["rerank_position"])
            print(
                "Cross-encoder score:",
                round(result["rerank_score"], 4),
            )
            print(
                "RRF score:",
                round(candidate["rrf_score"], 6),
            )
            print("Source:", metadata.get("source_file"))
            print("Page:", metadata.get("page_number"))
            print("Category:", metadata.get("category"))
            print("Chunk ID:", metadata.get("chunk_id"))

            print("Retrieval contributions:")

            for name, details in (
                candidate["ranking_details"].items()
            ):
                print(
                    f" {name}: "
                    f"rank={details['rank']}, "
                    f"score={details['score']:.4f}"
                )

            print("\nEvidence text:")
            print(candidate["text"][:600])

        print("\n" + "=" * 70)
        print("ENHANCED RETRIEVAL TEST COMPLETED")
        print("=" * 70)

        print(
            "\nNote: Generated HyDE text was used only for retrieval. Displayed evidence comes exclusively from source documents."
        )

    finally:
        client.close()


if __name__ == "__main__":
    main()

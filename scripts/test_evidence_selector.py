from sentence_transformers import SentenceTransformer
from src.rag.qdrant_store import (
    create_qdrant_client,
    COLLECTION_NAME,
)
from src.rag.hybrid_retriever import (
    build_bm25_index,
    search_hybrid,
)
from src.rag.reranker import CrossEncoderReranker
from src.rag.evidence_selector import select_evidence
from scripts.test_reranker import (
    QUERY,
    EMBEDDING_MODEL,
    load_and_chunk_documents,
)


CANDIDATE_LIMIT = 20
RERANK_LIMIT = 20
EVIDENCE_LIMIT = 10


def main():

    print("=" * 65)
    print("RAG EVIDENCE SELECTION AND CONFLICT DETECTION")
    print("=" * 65)


    print("\n1. LOADING DOCUMENTS")

    files, records, chunks = load_and_chunk_documents()

    print(f"Files: {len(files)}")
    print(f"Source records: {len(records)}")
    print(f"Chunks: {len(chunks)}")


    print("\n2. BUILDING BM25 INDEX")

    bm25_index = build_bm25_index(chunks)

    print("BM25 index created successfully")


    print("\n3. CONNECTING TO QDRANT")

    client = create_qdrant_client()

    try:

        collection_info = client.get_collection(COLLECTION_NAME)

        print(f"Collection: {COLLECTION_NAME}")
        print(f"Points: {collection_info.points_count}")

        if collection_info.points_count != len(chunks):
            raise RuntimeError(
                "Qdrant point count does not match the loaded chunks"
            )



        print("\n4. CREATING QUERY EMBEDDING")

        print(f"Query: {QUERY}")

        embedding_model = SentenceTransformer(
            EMBEDDING_MODEL,
            device="cpu",
        )

        query_embedding = embedding_model.encode(
            QUERY,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        print(f"Embedding dimensions: {len(query_embedding)}")

        if len(query_embedding) != 384:
            raise RuntimeError(
                "Unexpected embedding dimension"
            )


        print("\n5. HYBRID RETRIEVAL")

        candidates = search_hybrid(
            query=QUERY,
            query_embedding=query_embedding,
            bm25_index=bm25_index,
            chunks=chunks,
            qdrant_client=client,
            candidate_limit=CANDIDATE_LIMIT,
            result_limit=RERANK_LIMIT,
        )

        print(f"Hybrid candidates: {len(candidates)}")


        print("\n6. CROSS-ENCODER RERANKING")

        reranker = CrossEncoderReranker()

        reranked_results = reranker.rerank(
            query=QUERY,
            documents=candidates,
            top_k=RERANK_LIMIT,
        )

        print(f"Reranked results: {len(reranked_results)}")


        print("\n7. SELECTING RELEVANT EVIDENCE")

        evidence_result = select_evidence(
            reranked_results=reranked_results,
            top_k=EVIDENCE_LIMIT,
        )

        print(
            "Selected evidence:",
            evidence_result["selected_evidence_count"],
        )

        print(
            "Status:",
            evidence_result["status"],
        )


        print("\n8. SELECTED ANNUAL LEAVE EVIDENCE")
        print("=" * 65)

        for index, evidence in enumerate(
            evidence_result["selected_evidence"],
            start=1,
        ):

            print(f"\nEvidence {index}")
            print("-" * 50)

            print(f"Source: {evidence['source_file']}")
            print(f"Page: {evidence['page_number']}")
            print(
                "Annual entitlement:",
                evidence["annual_entitlement_days"],
            )
            print(
                "Cross-encoder score:",
                evidence["rerank_score"],
            )
            print("Text:")
            print(evidence["text"])


        print("\n9. CONFLICT DETECTION")
        print("=" * 65)

        print(
            "Conflict detected:",
            evidence_result["conflict_detected"],
        )

        if evidence_result["conflict_detected"]:

            print("\nConflicting annual entitlement values:")

            for value, sources in (
                evidence_result[
                    "conflicting_entitlement_values"
                ].items()
            ):

                print(f"\n{value} days")

                for source in sources:
                    print(f" - {source}")

            print(
                "\nWARNING: Multiple documents provide "
                "different annual leave entitlements."
            )

            print(
                "The system must not select one policy "
                "without authoritative evidence."
            )

        else:

            print("No conflicting annual entitlement values found")

        print("\n" + "=" * 65)
        print("EVIDENCE SELECTION TEST COMPLETED")
        print("=" * 65)

    finally:

        client.close()


if __name__ == "__main__":
    main()

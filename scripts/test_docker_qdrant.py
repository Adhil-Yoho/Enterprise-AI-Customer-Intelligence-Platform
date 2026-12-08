from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = "enterprise_ai_chunks"
QDRANT_URL = "http://localhost:6333"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

QUERY = "How many days of annual leave do employees receive?"


def main():
    print("=" * 65)
    print("DOCKER QDRANT SEMANTIC SEARCH TEST")
    print("=" * 65)

    client = QdrantClient(url=QDRANT_URL)

    try:
        info = client.get_collection(COLLECTION_NAME)

        print("\n1. COLLECTION")
        print("Name:", COLLECTION_NAME)
        print("Points:", info.points_count)

        if info.points_count != 163:
            raise RuntimeError(
                "Expected 163 points. Check the Docker collection"
            )

        print("\n2. LOADING EMBEDDING MODEL")
        print("Model:", EMBEDDING_MODEL)

        model = SentenceTransformer(
            EMBEDDING_MODEL,
            device="cpu",
        )

        print("\n3. QUERY")
        print(QUERY)

        query_vector = model.encode(
            QUERY,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        print("Query vector dimensions:", len(query_vector))

        if len(query_vector) != 384:
            raise RuntimeError("Unexpected embedding dimensions")

        print("\n4. DOCKER QDRANT SEARCH")

        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector.tolist(),
            limit=5,
            with_payload=True,
        ).points

        if not results:
            print("No results returned.")
            return

        print("\n5. TOP SEARCH RESULTS")
        print("-" * 65)

        for rank, point in enumerate(results, start=1):
            payload = point.payload or {}

            print(f"\nResult {rank}")
            print("Score:", round(point.score, 4))
            print("Source:", payload.get("source_file"))
            print("Category:", payload.get("category"))
            print("Page:", payload.get("page_number"))
            print("Chunk ID:", payload.get("chunk_id"))
            print("Text:")
            print(payload.get("text", "")[:700])

        print("\n" + "=" * 65)
        print("DOCKER QDRANT SEMANTIC SEARCH COMPLETED")
        print("=" * 65)

    finally:
        client.close()


if __name__ == "__main__":
    main()

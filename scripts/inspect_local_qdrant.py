from pathlib import Path
from src.rag.qdrant_store import (
    create_qdrant_client,
    COLLECTION_NAME,
    QDRANT_STORAGE_PATH,
)


def main():
    print("=" * 60)
    print("LOCAL QDRANT VECTOR INSPECTION")
    print("=" * 60)

    print("Storage path:", QDRANT_STORAGE_PATH)
    print("Storage exists:", Path(QDRANT_STORAGE_PATH).exists())
    print("Collection:", COLLECTION_NAME)

    client = create_qdrant_client()

    try:
        info = client.get_collection(COLLECTION_NAME)

        print("\nCOLLECTION DETAILS")
        print("-" * 40)
        print("Status:", info.status)
        print("Points count:", info.points_count)
        print("Vector configuration:", info.config.params.vectors)

        points, _ = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=3,
            with_payload=True,
            with_vectors=True,
        )

        print("\nSAMPLE POINTS")
        print("-" * 40)

        for index, point in enumerate(points, start=1):
            print(f"\nPoint {index}")
            print("Point ID:", point.id)

            payload = point.payload or {}
            print("Payload keys:", list(payload.keys()))
            print("Source file:", payload.get("source_file"))
            print("Category:", payload.get("category"))
            print("Chunk ID:", payload.get("chunk_id"))
            print("Text characters:", len(payload.get("text", "")))

            vector = point.vector

            if isinstance(vector, list):
                print("Vector type: list")
                print("Vector dimensions:", len(vector))

            elif isinstance(vector, dict):
                print("Vector type: named vectors")
                for name, values in vector.items():
                    print(f"Vector name: {name}")
                    print("Dimensions:", len(values))

            else:
                print("Vector type:", type(vector).__name__)

        print("\nVECTOR INSPECTION COMPLETED")

    finally:
        client.close()


if __name__ == "__main__":
    main()

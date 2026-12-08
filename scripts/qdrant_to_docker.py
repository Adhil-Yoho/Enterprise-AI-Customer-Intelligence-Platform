from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from src.rag.qdrant_store import (
    create_qdrant_client,
    COLLECTION_NAME,
)

DOCKER_QDRANT_URL = "http://localhost:6333"
BATCH_SIZE = 64
VECTOR_SIZE = 384


def read_all_points(client):
    """Read every point, including its vector and payload."""
    all_points = []
    offset = None

    while True:
        points, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=BATCH_SIZE,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )

        all_points.extend(points)

        if next_offset is None:
            break

        offset = next_offset

    return all_points


def main():
    print("=" * 65)
    print("LOCAL QDRANT TO DOCKER QDRANT MIGRATION")
    print("=" * 65)

    source = create_qdrant_client()
    destination = QdrantClient(url=DOCKER_QDRANT_URL)

    try:
        source_info = source.get_collection(COLLECTION_NAME)
        expected_count = source_info.points_count

        print("\n1. SOURCE DATABASE")
        print("Collection:", COLLECTION_NAME)
        print("Points:", expected_count)

        source_points = read_all_points(source)

        if len(source_points) != expected_count:
            raise RuntimeError(
                "Source point count does not match collection count"
            )

        if not source_points:
            raise RuntimeError("Source collection is empty")

        for point in source_points:
            if not isinstance(point.vector, list):
                raise RuntimeError(
                    f"Point {point.id} does not contain a standard vector"
                )

            if len(point.vector) != VECTOR_SIZE:
                raise RuntimeError(
                    f"Point {point.id} has an unexpected vector dimension"
                )

            if not point.payload or not point.payload.get("text"):
                raise RuntimeError(
                    f"Point {point.id} has missing text payload."
                )

        print("Source validation: PASSED")
        print("Vectors and payloads:", len(source_points))

        existing = destination.get_collections()
        existing_names = {
            collection.name for collection in existing.collections
        }

        if COLLECTION_NAME in existing_names:
            raise RuntimeError(
                f"Docker collection '{COLLECTION_NAME}' already exists. "
                "Migration stopped to prevent overwriting data."
            )

        print("\n2. DESTINATION DATABASE")
        print("Docker Qdrant:", DOCKER_QDRANT_URL)
        print("Collection does not exist yet: confirmed")

        destination.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE,
            ),
        )

        print("Destination collection created")

        print("\n3. COPYING POINTS")
        copied = 0

        for start in range(0, len(source_points), BATCH_SIZE):
            batch = source_points[start:start + BATCH_SIZE]

            destination.upsert(
                collection_name=COLLECTION_NAME,
                points=[
                    PointStruct(
                        id=point.id,
                        vector=point.vector,
                        payload=point.payload,
                    )
                    for point in batch
                ],
                wait=True,
            )

            copied += len(batch)
            print(f"Copied: {copied}/{len(source_points)}")

        print("\n4. DESTINATION VERIFICATION")

        destination_info = destination.get_collection(COLLECTION_NAME)
        destination_points = read_all_points(destination)

        source_ids = {point.id for point in source_points}
        destination_ids = {point.id for point in destination_points}

        if destination_info.points_count != expected_count:
            raise RuntimeError("Destination point count verification failed")

        if source_ids != destination_ids:
            raise RuntimeError("Source and destination point IDs differ")

        destination_by_id = {
            point.id: point for point in destination_points
        }

        for source_point in source_points:
            copied_point = destination_by_id[source_point.id]

            if copied_point.payload != source_point.payload:
                raise RuntimeError(
                    f"Payload mismatch for point {source_point.id}"
                )

            if (
                not isinstance(copied_point.vector, list)
                or len(copied_point.vector) != VECTOR_SIZE
            ):
                raise RuntimeError(
                    f"Vector verification failed for {source_point.id}"
                )

        print("Source points:", len(source_points))
        print("Destination points:", destination_info.points_count)
        print("Point IDs match: YES")
        print("Payloads match: YES")
        print("Vector dimensions verified: 384")

        print("\n" + "=" * 65)
        print("MIGRATION AND VERIFICATION COMPLETED SUCCESSFULLY")
        print("=" * 65)

    finally:
        source.close()
        destination.close()


if __name__ == "__main__":
    main()
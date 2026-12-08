from __future__ import annotations
import os
from dotenv import load_dotenv
import uuid
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

QDRANT_STORAGE_PATH = (
    PROJECT_ROOT / "artifacts" / "qdrant"
)

COLLECTION_NAME = "enterprise_ai_chunks"
VECTOR_SIZE = 384

load_dotenv()

def create_qdrant_client() -> QdrantClient:
    qdrant_url = os.getenv("QDRANT_URL")

    if qdrant_url:
        return QdrantClient(url=qdrant_url)
    
    QDRANT_STORAGE_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    return QdrantClient(path=str(QDRANT_STORAGE_PATH))


def create_collection(
    client: QdrantClient,
    vector_size: int = VECTOR_SIZE,
) -> None:
    """Create the collection if it does not already exist"""

    if client.collection_exists(COLLECTION_NAME):
        collection_info = client.get_collection(
            COLLECTION_NAME
        )

        existing_vectors = (
            collection_info.config.params.vectors
        )

        if not hasattr(existing_vectors, "size"):
            raise ValueError(
                "Existing collection uses an unexpected "
                "named-vector configuration."
            )

        if existing_vectors.size != vector_size:
            raise ValueError(
                f"Collection vector size is "
                f"{existing_vectors.size}; expected {vector_size}. "
                "Use a separate collection or rebuild it."
            )

        if existing_vectors.distance != Distance.COSINE:
            raise ValueError(
                "Existing collection does not use cosine distance"
            )

        print(
            f"Using existing collection: {COLLECTION_NAME}"
        )
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE,
        ),
    )

    print(
        f"Created collection: {COLLECTION_NAME}"
    )


def _make_qdrant_point_id(chunk_id: str) -> str:
    """Convert the chunk ID into a deterministic UUID"""

    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            chunk_id,
        )
    )


def store_chunks(
    client: QdrantClient,
    chunks: list,
    embeddings,
    batch_size: int = 64,
) -> int:
    """Store chunk vectors and their metadata in Qdrant"""

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings does not match"
        )

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    total_stored = 0

    for start in range(0, len(chunks), batch_size):
        end = min(start + batch_size, len(chunks))

        points = []

        for chunk, vector in zip(
            chunks[start:end],
            embeddings[start:end],
        ):
            metadata = dict(chunk.metadata)

            chunk_id = metadata.get("chunk_id")

            if not chunk_id:
                raise ValueError(
                    "Chunk is missing chunk_id metadata"
                )

            payload = {
                **metadata,
                "text": chunk.page_content,
            }

            points.append(
                PointStruct(
                    id=_make_qdrant_point_id(
                        str(chunk_id)
                    ),
                    vector=vector.tolist(),
                    payload=payload,
                )
            )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True,
        )

        total_stored += len(points)

    return total_stored


def search_chunks(
    client: QdrantClient,
    query_embedding,
    limit: int = 5,
) -> list:
    """Find the most similar chunks for a query vector"""

    if limit <= 0:
        raise ValueError("limit must be positive")

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding.tolist(),
        limit=limit,
        with_payload=True,
    )

    return response.points

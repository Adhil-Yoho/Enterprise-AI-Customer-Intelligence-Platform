from __future__ import annotations
import re
from rank_bm25 import BM25Okapi
from src.rag.qdrant_store import (
    COLLECTION_NAME,
)

RRF_CONSTANT = 60


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase searchable terms."""

    return re.findall(
        r"[a-z0-9]+(?:['’-][a-z0-9]+)?",
        text.lower(),
    )


def build_bm25_index(chunks: list):
    """Build an in-memory BM25 index from the source chunks."""

    if not chunks:
        raise ValueError("Cannot build BM25 index without chunks")

    tokenized_corpus = [
        tokenize(chunk.page_content)
        for chunk in chunks
    ]

    if any(not tokens for tokens in tokenized_corpus):
        raise ValueError("A chunk contains no searchable tokens")

    return BM25Okapi(tokenized_corpus)


def reciprocal_rank_fusion(
    vector_results: list,
    keyword_results: list,
    limit: int = 5,
) -> list[dict]:
    """Combine vector and keyword rankings using RRF"""

    if limit <= 0:
        raise ValueError("limit must be positive")

    combined = {}

    ranking_lists = [
        ("vector", vector_results),
        ("keyword", keyword_results),
    ]

    for ranking_name, results in ranking_lists:
        for rank, result in enumerate(results, start=1):
            metadata = result["metadata"]
            chunk_id = metadata["chunk_id"]

            if chunk_id not in combined:
                combined[chunk_id] = {
                    "chunk_id": chunk_id,
                    "text": result["text"],
                    "metadata": metadata,
                    "vector_score": None,
                    "bm25_score": None,
                    "vector_rank": None,
                    "bm25_rank": None,
                    "rrf_score": 0.0,
                }

            combined[chunk_id]["rrf_score"] += (
                1.0 / (RRF_CONSTANT + rank)
            )

            if ranking_name == "vector":
                combined[chunk_id]["vector_score"] = (
                    result["score"]
                )
                combined[chunk_id]["vector_rank"] = rank

            else:
                combined[chunk_id]["bm25_score"] = (
                    result["score"]
                )
                combined[chunk_id]["bm25_rank"] = rank

    ranked_results = sorted(
        combined.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )

    return ranked_results[:limit]


def search_hybrid(
    query: str,
    query_embedding,
    bm25_index,
    chunks: list,
    qdrant_client,
    candidate_limit: int = 10,
    result_limit: int = 5,
) -> list[dict]:
    """Perform semantic and BM25 searches, then combine them."""

    if not query.strip():
        raise ValueError("Search query cannot be empty")

    if candidate_limit <= 0:
        raise ValueError("candidate_limit must be positive")

    query_tokens = tokenize(query)

    if not query_tokens:
        raise ValueError("Query contains no searchable terms")

    if len(chunks) == 0:
        return []

    vector_response = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding.tolist(),
        limit=candidate_limit,
        with_payload=True,
    )

    vector_results = []

    for point in vector_response.points:
        payload = point.payload or {}

        vector_results.append({
            "text": payload.get("text", ""),
            "metadata": payload,
            "score": float(point.score),
        })

    keyword_scores = bm25_index.get_scores(query_tokens)

    keyword_indices = sorted(
        range(len(keyword_scores)),
        key=lambda index: keyword_scores[index],
        reverse=True,
    )[:candidate_limit]

    keyword_results = []

    for index in keyword_indices:
        chunk = chunks[index]

        keyword_results.append({
            "text": chunk.page_content,
            "metadata": chunk.metadata,
            "score": float(keyword_scores[index]),
        })

    return reciprocal_rank_fusion(
        vector_results=vector_results,
        keyword_results=keyword_results,
        limit=result_limit,
    )

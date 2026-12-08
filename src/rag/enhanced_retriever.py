from __future__ import annotations
from src.rag.hybrid_retriever import tokenize, RRF_CONSTANT
from src.rag.qdrant_store import COLLECTION_NAME


def _vector_search(
    query_embedding,
    qdrant_client,
    limit: int,
) -> list[dict]:
    """Retrieve ranked chunks from Qdrant."""

    response = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding.tolist(),
        limit=limit,
        with_payload=True,
    )

    results = []

    for point in response.points:
        payload = point.payload or {}

        text = payload.get("text", "")
        metadata = {
            key: value
            for key, value in payload.items()
            if key != "text"
        }

        if not text or not metadata.get("chunk_id"):
            continue

        results.append({
            "text": text,
            "metadata": metadata,
            "score": float(point.score),
        })

    return results


def _keyword_search(
    query: str,
    bm25_index,
    chunks: list,
    limit: int,
) -> list[dict]:
    """Retrieve ranked chunks using BM25."""

    tokens = tokenize(query)

    if not tokens:
        return []

    scores = bm25_index.get_scores(tokens)

    indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )[:limit]

    results = []

    for index in indices:
        chunk = chunks[index]

        results.append({
            "text": chunk.page_content,
            "metadata": chunk.metadata,
            "score": float(scores[index]),
        })

    return results


def _multi_list_rrf(
    ranking_lists: list[tuple[str, list[dict]]],
    limit: int,
) -> list[dict]:
    """Combine multiple ranked lists using Reciprocal Rank Fusion."""

    if limit <= 0:
        raise ValueError("limit must be positive")

    combined = {}

    for ranking_name, results in ranking_lists:
        for rank, result in enumerate(results, start=1):
            metadata = result["metadata"]
            chunk_id = metadata.get("chunk_id")

            if not chunk_id:
                continue

            if chunk_id not in combined:
                combined[chunk_id] = {
                    "chunk_id": chunk_id,
                    "text": result["text"],
                    "metadata": metadata,
                    "rrf_score": 0.0,
                    "ranking_details": {},
                }

            item = combined[chunk_id]

            item["rrf_score"] += (
                1.0 / (RRF_CONSTANT + rank)
            )

            item["ranking_details"][ranking_name] = {
                "rank": rank,
                "score": result["score"],
            }

    ranked_results = sorted(
        combined.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )

    return ranked_results[:limit]


def search_enhanced_hybrid(
    original_query: str,
    rewritten_query: str,
    hypothetical_document: str,
    original_embedding,
    rewritten_embedding,
    hypothetical_embedding,
    bm25_index,
    chunks: list,
    qdrant_client,
    candidate_limit: int = 20,
    result_limit: int = 20,
) -> list[dict]:
    """
    Complete enhanced retrieval:

    - Original query vector search
    - Rewritten query vector search
    - HyDE vector search
    - Original query BM25 search
    - Rewritten query BM25 search
    - Multi-list RRF fusion

    HyDE is used only as a retrieval input.
    It is never included in returned evidence.
    """

    if not original_query.strip():
        raise ValueError("Original query cannot be empty")

    if not rewritten_query.strip():
        raise ValueError("Rewritten query cannot be empty")

    if not hypothetical_document.strip():
        raise ValueError("HyDE passage cannot be empty")

    if candidate_limit <= 0:
        raise ValueError("candidate_limit must be positive")

    if result_limit <= 0:
        raise ValueError("result_limit must be positive")

    if not chunks:
        return []

    original_vector_results = _vector_search(
        original_embedding,
        qdrant_client,
        candidate_limit,
    )

    rewritten_vector_results = _vector_search(
        rewritten_embedding,
        qdrant_client,
        candidate_limit,
    )

    hyde_vector_results = _vector_search(
        hypothetical_embedding,
        qdrant_client,
        candidate_limit,
    )

    original_keyword_results = _keyword_search(
        original_query,
        bm25_index,
        chunks,
        candidate_limit,
    )

    rewritten_keyword_results = _keyword_search(
        rewritten_query,
        bm25_index,
        chunks,
        candidate_limit,
    )

    ranking_lists = [
        ("original_vector", original_vector_results),
        ("rewritten_vector", rewritten_vector_results),
        ("hyde_vector", hyde_vector_results),
        ("original_bm25", original_keyword_results),
        ("rewritten_bm25", rewritten_keyword_results),
    ]

    return _multi_list_rrf(
        ranking_lists=ranking_lists,
        limit=result_limit,
    )

from __future__ import annotations
from sentence_transformers import CrossEncoder

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

class CrossEncoderReranker:

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        device: str = "cpu",
    ):
        self.model_name = model_name

        self.model = CrossEncoder(
            model_name,
            device=device,
        )

    @staticmethod
    def _get_text(document) -> str:
        """Support LangChain Documents and dictionaries."""

        if isinstance(document, dict):
            text = document.get(
                "page_content",
                document.get("text", ""),
            )
        else:
            text = getattr(document, "page_content", "")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "Every candidate must contain non-empty text."
            )

        return text.strip()

    def rerank(
        self,
        query: str,
        documents: list,
        top_k: int = 5,
    ) -> list[dict]:
        """Score candidate passages and return highest scores first."""

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty")

        if not documents:
            return []

        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        pairs = [
            (query, self._get_text(document))
            for document in documents
        ]

        scores = self.model.predict(
            pairs,
            batch_size=16,
            show_progress_bar=False,
        )

        ranked_results = [
            {
                "document": document,
                "rerank_score": float(score),
            }
            for document, score in zip(documents, scores)
        ]

        ranked_results.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        selected_results = ranked_results[:top_k]

        for rank, item in enumerate(selected_results, start=1):
            item["rerank_position"] = rank

        return selected_results
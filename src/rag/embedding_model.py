from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


def load_embedding_model(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> SentenceTransformer:
    """Load the sentence embedding model on CPU"""

    model = SentenceTransformer(
        model_name,
        device="cpu",
    )

    dimension = model.get_sentence_embedding_dimension()

    if dimension != 384:
        raise ValueError(
            f"Expected 384 dimensions, received {dimension}"
        )

    return model


def generate_embeddings(
    texts: list[str],
    model: SentenceTransformer,
):
    """Convert a list of text strings into normalized vectors"""

    if not texts:
        raise ValueError("Cannot generate embeddings for empty text")

    if any(not text.strip() for text in texts):
        raise ValueError("Input contains empty text")

    vectors = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    if vectors.shape[1] != 384:
        raise ValueError(
            f"Expected 384 dimensions, got {vectors.shape[1]}"
        )

    return vectors

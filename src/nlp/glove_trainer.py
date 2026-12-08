from pathlib import Path
import pandas as pd
import gensim.downloader as api
from gensim.models import Word2Vec, KeyedVectors


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "artifacts" / "models"
REPORT_DIR = ROOT / "reports" / "nlp"

WORD2VEC_PATH = MODEL_DIR / "resume_word2vec.model"
GLOVE_PATH = MODEL_DIR / "glove_wiki_gigaword_50.kv"

CSV_PATH = REPORT_DIR / "word_embedding_comparison.csv"
REPORT_PATH = REPORT_DIR / "glove_comparison_report.txt"

GLOVE_MODEL_NAME = "glove-wiki-gigaword-50"

SEARCH_TERMS = [
    "python",
    "java",
    "sql",
    "oracle",
    "azure",
    "tableau",
    "database",
    "machine",
    "learning",
    "power",
    "power_bi",
    "machine_learning"
]


def load_word2vec():
    """Load the previously trained resume Word2Vec model."""

    if not WORD2VEC_PATH.exists():
        raise FileNotFoundError(
            f"Word2Vec model not found: {WORD2VEC_PATH}"
        )

    model = Word2Vec.load(str(WORD2VEC_PATH))

    print("Resume Word2Vec model loaded.")
    print(f"Vocabulary size: {len(model.wv)}")
    print(f"Vector dimensions: {model.wv.vector_size}")

    return model.wv


def load_glove():
    """Load pretrained GloVe vectors or download them."""

    if GLOVE_PATH.exists():

        print("Loading saved GloVe vectors...")

        model = KeyedVectors.load(str(GLOVE_PATH))

    else:

        print("Downloading pretrained GloVe vectors...")
        print("This may take some time and requires internet access.")

        model = api.load(GLOVE_MODEL_NAME)

        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        model.save(str(GLOVE_PATH))

    print("GloVe vectors loaded.")
    print(f"Vocabulary size: {len(model)}")
    print(f"Vector dimensions: {model.vector_size}")

    return model


def get_similar_words(model, word, model_name, top_n=5):
    """Find words with the highest cosine similarity."""

    if word not in model:
        return []

    results = model.most_similar(
        word,
        topn=top_n
    )

    rows = []

    for rank, (similar_word, score) in enumerate(results, start=1):

        rows.append({
            "model": model_name,
            "search_word": word,
            "rank": rank,
            "similar_word": similar_word,
            "similarity": round(float(score), 4)
        })

    return rows


def compare_models(word2vec, glove):
    """Compare similar-word results from both models."""

    all_results = []

    report = [
        "WORD2VEC VS GLOVE COMPARISON",
        "=" * 60,
        "",
        f"Word2Vec vocabulary: {len(word2vec)}",
        f"Word2Vec dimensions: {word2vec.vector_size}",
        f"GloVe vocabulary: {len(glove)}",
        f"GloVe dimensions: {glove.vector_size}",
        "",
        "SIMILARITY RESULTS",
        "=" * 60
    ]

    for word in SEARCH_TERMS:

        report.append(f"\nSearch word: {word}")

        for model_name, model in [
            ("Word2Vec", word2vec),
            ("GloVe", glove)
        ]:

            results = get_similar_words(
                model,
                word,
                model_name
            )

            all_results.extend(results)

            report.append(f"\n{model_name}:")

            if not results:
                report.append(
                    "Word not available in vocabulary."
                )
                continue

            for result in results:

                report.append(
                    f"{result['rank']}. "
                    f"{result['similar_word']} "
                    f"({result['similarity']:.4f})"
                )

    return all_results, report


def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading resume Word2Vec model...")

    word2vec = load_word2vec()

    print("\nLoading pretrained GloVe model...")

    glove = load_glove()

    print("\nComparing Word2Vec and GloVe...")

    results, report = compare_models(
        word2vec,
        glove
    )

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        CSV_PATH,
        index=False
    )

    REPORT_PATH.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\nCOMPARISON RESULTS")
    print("=" * 60)

    for line in report:
        print(line)

    print("\nSAVED FILES")
    print("=" * 60)

    print(f"GloVe model: {GLOVE_PATH}")
    print(f"Comparison CSV: {CSV_PATH}")
    print(f"Comparison report: {REPORT_PATH}")

    print("\nGloVe comparison completed successfully")


if __name__ == "__main__":
    main()

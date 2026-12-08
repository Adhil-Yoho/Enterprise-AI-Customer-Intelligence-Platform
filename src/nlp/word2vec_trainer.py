from pathlib import Path
import re
import pymupdf
import pandas as pd
from gensim.models import Word2Vec
from gensim.models.phrases import Phrases, Phraser
from gensim.parsing.preprocessing import STOPWORDS


ROOT = Path(__file__).resolve().parents[2]

RESUME_DIR = ROOT / "data" / "raw" / "resumes"
MODEL_DIR = ROOT / "artifacts" / "models"
REPORT_DIR = ROOT / "reports" / "nlp"

MODEL_PATH = MODEL_DIR / "resume_word2vec.model"
VOCAB_PATH = REPORT_DIR / "word2vec_vocabulary.csv"
REPORT_PATH = REPORT_DIR / "word2vec_similarity_report.txt"


def extract_pdf_text(pdf_path):
    """Extract text from a PDF resume."""

    try:
        with pymupdf.open(pdf_path) as document:
            pages = [
                page.get_text("text")
                for page in document
            ]

        return "\n".join(pages)

    except Exception as error:
        print(f"Could not read {pdf_path.name}: {error}")
        return ""


def tokenize_text(text):
    """Convert resume text into lowercase word tokens."""

    tokens = re.findall(
        r"[a-zA-Z][a-zA-Z0-9+#.\-]*",
        text.lower()
    )

    tokens = [
        token
        for token in tokens
        if token not in STOPWORDS
        and (len(token) > 1 or token in {"c", "r"})
    ]

    return tokens


def load_resume_corpus():
    """Load all PDF resumes and prepare tokenized documents."""

    pdf_files = sorted(
        path
        for path in RESUME_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF resumes found inside {RESUME_DIR}"
        )

    sentences = []
    successful_documents = 0
    empty_documents = 0

    print(f"PDF resumes found: {len(pdf_files)}")

    for index, pdf_path in enumerate(pdf_files, start=1):

        text = extract_pdf_text(pdf_path)
        tokens = tokenize_text(text)

        if tokens:
            sentences.append(tokens)
            successful_documents += 1
        else:
            empty_documents += 1

        if index % 50 == 0:
            print(f"Processed {index}/{len(pdf_files)} resumes")

    return (
        sentences,
        len(pdf_files),
        successful_documents,
        empty_documents
    )


def train_word2vec(sentences):
    """Train a Skip-gram Word2Vec model."""

    phrase_model = Phrases(
        sentences,
        min_count=2,
        threshold=5
    )

    phrase_detector = Phraser(phrase_model)

    phrase_sentences = [
        phrase_detector[sentence]
        for sentence in sentences
    ]

    model = Word2Vec(
        sentences=phrase_sentences,
        vector_size=100,
        window=5,
        min_count=2,
        sg=1,
        negative=5,
        workers=1,
        epochs=30,
        seed=42
    )

    return model


def save_vocabulary(model):
    """Save words and their corpus frequencies."""

    rows = []

    for word in model.wv.index_to_key:

        rows.append({
            "word": word,
            "frequency": model.wv.get_vecattr(word, "count")
        })

    vocabulary = pd.DataFrame(rows)

    vocabulary.to_csv(
        VOCAB_PATH,
        index=False
    )

    return vocabulary


def create_similarity_report(model, metadata):
    """Find words similar to selected technical terms."""

    search_terms = [
        "python",
        "sql",
        "oracle",
        "power_bi",
        "machine_learning",
        "azure",
        "tableau"
    ]

    report_lines = [
        "WORD2VEC RESUME EMBEDDING REPORT",
        "=" * 55,
        f"Total PDF files: {metadata['total_pdfs']}",
        f"Successfully processed: {metadata['successful']}",
        f"Empty/unreadable: {metadata['empty']}",
        f"Vocabulary size: {len(model.wv)}",
        "",
        "MODEL CONFIGURATION",
        "-" * 55,
        "Architecture: Skip-gram",
        "Vector dimensions: 100",
        "Context window: 5",
        "Minimum word frequency: 2",
        "Training epochs: 30",
        "",
        "SIMILAR WORDS",
        "=" * 55
    ]

    for word in search_terms:

        report_lines.append(f"\nWord: {word}")

        if word not in model.wv:
            report_lines.append(
                "Not available in the trained vocabulary."
            )
            continue

        similar_words = model.wv.most_similar(
            word,
            topn=5
        )

        for similar_word, similarity in similar_words:

            report_lines.append(
                f"{similar_word:25} {similarity:.4f}"
            )

    REPORT_PATH.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    return report_lines


def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading resume corpus...")

    (
        sentences,
        total_pdfs,
        successful,
        empty
    ) = load_resume_corpus()

    total_tokens = sum(
        len(sentence)
        for sentence in sentences
    )

    print("\nCORPUS SUMMARY")
    print("=" * 55)
    print(f"Total PDFs: {total_pdfs}")
    print(f"Successfully processed: {successful}")
    print(f"Empty/unreadable: {empty}")
    print(f"Total tokens: {total_tokens}")

    if not sentences:
        raise ValueError("No usable resume text was extracted.")

    print("\nTraining Word2Vec Skip-gram model...")

    model = train_word2vec(sentences)

    print("\nTraining completed.")

    model.save(str(MODEL_PATH))

    vocabulary = save_vocabulary(model)

    metadata = {
        "total_pdfs": total_pdfs,
        "successful": successful,
        "empty": empty
    }

    report_lines = create_similarity_report(
        model,
        metadata
    )

    print("\nMODEL SUMMARY")
    print("=" * 55)
    print(f"Vocabulary size: {len(model.wv)}")
    print(f"Vector dimensions: {model.wv.vector_size}")

    print("\nSIMILARITY RESULTS")
    print("=" * 55)

    for line in report_lines:
        if line.startswith("Word:") or (
            line.strip()
            and not line.startswith("=")
            and not line.startswith("-")
        ):
            print(line)

    print("\nSAVED FILES")
    print("=" * 55)
    print(f"Model: {MODEL_PATH}")
    print(f"Vocabulary: {VOCAB_PATH}")
    print(f"Report: {REPORT_PATH}")

    print("\nWord2Vec training completed successfully")


if __name__ == "__main__":
    main()

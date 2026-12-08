from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIRECTORY = PROJECT_ROOT / "data" / "raw"

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
}

EXCLUDED_DIRECTORIES = {
    "resumes",
    "hr",
    "sales",
    "tickets",
    "telco",
}

def inspect_corpus():

    if not RAW_DIRECTORY.exists():
        raise FileNotFoundError(
            f"Raw data directory not found: {RAW_DIRECTORY}"
        )

    documents = []

    for path in RAW_DIRECTORY.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        relative_parts = path.relative_to(RAW_DIRECTORY).parts

        if any(
            part.lower() in EXCLUDED_DIRECTORIES
            for part in relative_parts[:-1]
        ):
            continue

        documents.append(path)

    documents.sort()

    extension_counts = Counter(
        path.suffix.lower()
        for path in documents
    )

    print("=" * 65)
    print("RAG DOCUMENT CORPUS INSPECTION")
    print("=" * 65)

    print(f"\nRaw directory: {RAW_DIRECTORY}")
    print(f"Documents found: {len(documents)}")

    print("\nDOCUMENT COUNTS")
    for extension, count in sorted(extension_counts.items()):
        print(f"{extension}: {count}")

    print("\nDOCUMENT LIST")

    for index, path in enumerate(documents, start=1):
        relative_path = path.relative_to(RAW_DIRECTORY)
        print(f"{index:03d}. {relative_path}")

    print("\nCORPUS INSPECTION COMPLETED")

    return documents


if __name__ == "__main__":
    inspect_corpus()

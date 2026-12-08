from pathlib import Path

from src.rag.document_loader import (
    SUPPORTED_EXTENSIONS,
    load_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw"

EXCLUDED_DIRECTORIES = {
    "resumes",
    "hr",
    "sales",
    "tickets",
    "telco",
}


def find_corpus_files() -> list[Path]:
    files = []

    for path in RAW_ROOT.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        relative_parts = path.relative_to(RAW_ROOT).parts

        if any(
            part.lower() in EXCLUDED_DIRECTORIES
            for part in relative_parts[:-1]
        ):
            continue

        files.append(path)

    return sorted(files)


def main() -> None:
    corpus_files = find_corpus_files()

    all_documents = []
    successful_files = []
    empty_files = []
    failed_files = []

    print("=" * 65)
    print("RAG DOCUMENT LOADER TEST")
    print("=" * 65)
    print(f"Raw data directory: {RAW_ROOT}")
    print(f"Files discovered: {len(corpus_files)}")

    for file_path in corpus_files:
        try:
            documents = load_file(file_path, RAW_ROOT)

            if not documents:
                empty_files.append(file_path)
                print(f"[EMPTY] {file_path.relative_to(RAW_ROOT)}")
                continue

            successful_files.append(file_path)
            all_documents.extend(documents)

            character_count = sum(
                len(document.page_content)
                for document in documents
            )

            print(
                f"[OK] {file_path.relative_to(RAW_ROOT)} "
                f"| records={len(documents)} "
                f"| characters={character_count}"
            )

        except Exception as exc:
            failed_files.append((file_path, str(exc)))
            print(
                f"[ERROR] {file_path.relative_to(RAW_ROOT)} "
                f"| {type(exc).__name__}: {exc}"
            )

    file_type_counts = {}
    category_counts = {}

    for document in all_documents:
        file_type = document.metadata["file_type"]
        category = document.metadata["category"]

        file_type_counts[file_type] = (
            file_type_counts.get(file_type, 0) + 1
        )
        category_counts[category] = (
            category_counts.get(category, 0) + 1
        )

    print("\n" + "=" * 65)
    print("LOADER SUMMARY")
    print("=" * 65)
    print(f"Files discovered: {len(corpus_files)}")
    print(f"Successfully loaded files: {len(successful_files)}")
    print(f"Empty files: {len(empty_files)}")
    print(f"Failed files: {len(failed_files)}")
    print(f"Total extracted records: {len(all_documents)}")

    total_characters = sum(
        len(document.page_content)
        for document in all_documents
    )
    print(f"Total extracted characters: {total_characters:,}")

    print("\nRecords by file type:")
    for file_type, count in sorted(file_type_counts.items()):
        print(f" {file_type}: {count}")

    print("\nRecords by category:")
    for category, count in sorted(category_counts.items()):
        print(f" {category}: {count}")

    if all_documents:
        sample = all_documents[0]

        print("\nFIRST EXTRACTED RECORD")
        print("-" * 65)
        print("Metadata:")
        print(sample.metadata)
        print("\nText preview:")
        print(sample.page_content[:700])

    if failed_files:
        print("\nFAILED FILE DETAILS")
        for file_path, error in failed_files:
            print(f"{file_path}: {error}")

    print("\nRAG DOCUMENT LOADER TEST COMPLETED")


if __name__ == "__main__":
    main()
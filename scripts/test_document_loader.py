from pathlib import Path
from src.document_analysis.document_loader import load_document

ROOT = Path(__file__).resolve().parents[1]

SAMPLE_PDF = (
    ROOT
    / "data"
    / "raw"
    / "resumes"
    / "INFORMATION-TECHNOLOGY"
    / "18067556.pdf"
)


def main():
    print("\nDOCUMENT LOADER TEST")
    print("=" * 55)

    document = load_document(SAMPLE_PDF)

    print(f"Filename: {document.source_file}")
    print(f"File type: {document.file_type}")
    print(f"Pages extracted: {len(document.pages)}")
    print(f"Total characters: {document.total_characters}")

    print("\nPAGE-BY-PAGE EXTRACTION")
    print("=" * 55)

    for page in document.pages:
        print(
            f"Page {page.page_number}: "
            f"{len(page.text)} characters"
        )

    print("\nTEXT PREVIEW")
    print("=" * 55)
    print(document.full_text[:1000])

    print("\nDOCUMENT LOADER TEST COMPLETED")


if __name__ == "__main__":
    main()
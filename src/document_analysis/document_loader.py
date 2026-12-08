from dataclasses import dataclass
from pathlib import Path
import pymupdf


@dataclass
class ExtractedPage:
    source_file: str
    page_number: int
    text: str


@dataclass
class ExtractedDocument:
    source_file: str
    file_type: str
    pages: list[ExtractedPage]

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)

    @property
    def total_characters(self) -> int:
        return len(self.full_text)


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def load_document(file_path: str | Path) -> ExtractedDocument:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {extension}. "
            f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    extracted_pages = []

    if extension == ".pdf":
        with pymupdf.open(path) as pdf:
            for page_index, page in enumerate(pdf, start=1):
                page_text = page.get_text("text").strip()

                extracted_pages.append(
                    ExtractedPage(
                        source_file=path.name,
                        page_number=page_index,
                        text=page_text,
                    )
                )

    elif extension == ".txt":
        text = path.read_text(encoding="utf-8", errors="replace").strip()

        extracted_pages.append(
            ExtractedPage(
                source_file=path.name,
                page_number=1,
                text=text,
            )
        )

    document = ExtractedDocument(
        source_file=path.name,
        file_type=extension.lstrip("."),
        pages=extracted_pages,
    )

    if not document.full_text.strip():
        raise ValueError(
            f"No extractable text found in {path.name}. "
            "If this is a scanned PDF, OCR may be required."
        )

    return document
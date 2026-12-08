from __future__ import annotations
import hashlib
from pathlib import Path
import pandas as pd
import pymupdf
from docx import Document as WordDocument
from langchain_core.documents import Document


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv"}

CATEGORY_PREFIXES = {
    "eng": "Engineering",
    "finance": "Finance",
    "hr_policy": "HR",
    "it_security": "IT",
    "legal": "Legal",
    "misc": "Miscellaneous",
    "onboarding": "Onboarding",
    "ops": "Operations",
    "sales": "Sales",
    "support": "Support",
}

RAG_DOCUMENT_CATEGORIES = {
    "01_PTO_and_Leave_Policy.pdf": "HR",
    "02_New_Hire_Onboarding_Guide.pdf": "HR",
    "03_Remote_Work_Policy.pdf": "HR",
    "04_Employee_Benefits_Overview.pdf": "HR",
    "05_Code_of_Conduct.pdf": "HR",
}


def _make_document_id(source_path: str, locator: str) -> str:
    """Create a repeatable ID for a source file and its page/row."""
    raw_value = f"{source_path}|{locator}"
    return hashlib.sha256(raw_value.encode("utf-8")).hexdigest()[:20]


def _get_category(path: Path, raw_root: Path) -> str:
    """Infer a category using the longest matching filename or folder prefix."""
    relative_path = path.relative_to(raw_root)

    parent_name = (
        relative_path.parts[0].lower()
        if len(relative_path.parts) > 1
        else ""
    )

    if parent_name == "rag_documents":
        return RAG_DOCUMENT_CATEGORIES.get(
            path.name, "Uncategorized"
        )

    for prefix in sorted(CATEGORY_PREFIXES, key=len, reverse=True):
        if parent_name == prefix or parent_name.startswith(prefix + "_"):
            return CATEGORY_PREFIXES[prefix]

    filename = path.stem.lower()

    for prefix in sorted(CATEGORY_PREFIXES, key=len, reverse=True):
        if filename == prefix or filename.startswith(prefix + "_"):
            return CATEGORY_PREFIXES[prefix]

    return "Uncategorized"


def _base_metadata(path: Path, raw_root: Path) -> dict:
    """Build source metadata for a document."""
    relative_path = path.relative_to(raw_root).as_posix()

    return {
        "source_path": relative_path,
        "source_file": path.name,
        "file_type": path.suffix.lower().lstrip("."),
        "category": _get_category(path, raw_root),
    }


def _load_pdf(path: Path, metadata: dict) -> list[Document]:
    """Extract one LangChain Document per non-empty PDF page."""
    documents = []

    with pymupdf.open(path) as pdf:
        for page_index, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if not text:
                continue

            page_metadata = {
                **metadata,
                "page_number": page_index,
                "row_number": None,
                "document_id": _make_document_id(
                    metadata["source_path"],
                    f"page:{page_index}",
                ),
            }

            documents.append(
                Document(
                    page_content=text,
                    metadata=page_metadata,
                )
            )

    return documents


def _load_docx(path: Path, metadata: dict) -> list[Document]:
    """Extract paragraphs and tables from a Word document"""
    word_file = WordDocument(path)
    content_parts = []

    for paragraph in word_file.paragraphs:
        text = paragraph.text.strip()

        if text:
            content_parts.append(text)

    for table_index, table in enumerate(word_file.tables, start=1):
        content_parts.append(f"Table {table_index}:")

        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]

            if any(cells):
                content_parts.append(" | ".join(cells))

    combined_text = "\n".join(content_parts).strip()

    if not combined_text:
        return []

    doc_metadata = {
        **metadata,
        "page_number": None,
        "row_number": None,
        "document_id": _make_document_id(
            metadata["source_path"],
            "document",
        ),
    }

    return [
        Document(
            page_content=combined_text,
            metadata=doc_metadata,
        )
    ]


def _read_text_file(path: Path) -> str:
    """Read text using common encodings without silently dropping characters"""
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue

    raise UnicodeError(f"Could not decode text file: {path}")


def _load_txt(path: Path, metadata: dict) -> list[Document]:
    """Extract the complete text file as one document"""
    text = _read_text_file(path).strip()

    if not text:
        return []

    doc_metadata = {
        **metadata,
        "page_number": None,
        "row_number": None,
        "document_id": _make_document_id(
            metadata["source_path"],
            "document",
        ),
    }

    return [
        Document(
            page_content=text,
            metadata=doc_metadata,
        )
    ]


def _load_csv(path: Path, metadata: dict) -> list[Document]:
    """Extract one document per non-empty CSV data row"""
    dataframe = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    documents = []

    for row_number, (_, row) in enumerate(
        dataframe.iterrows(),
        start=1,
    ):
        fields = []

        for column_name, value in row.items():
            value = str(value).strip()

            if value:
                fields.append(f"{column_name}: {value}")

        row_text = "\n".join(fields).strip()

        if not row_text:
            continue

        row_metadata = {
            **metadata,
            "page_number": None,
            "row_number": row_number,
            "document_id": _make_document_id(
                metadata["source_path"],
                f"row:{row_number}",
            ),
        }

        documents.append(
            Document(
                page_content=row_text,
                metadata=row_metadata,
            )
        )

    return documents


def load_file(
    file_path: str | Path,
    raw_root: str | Path,
) -> list[Document]:
    """
    Load one PDF, DOCX, TXT or CSV file.

    PDF: one Document per non-empty page.
    DOCX: one Document containing paragraphs and tables.
    TXT: one Document containing the file text.
    CSV: one Document per non-empty data row.
    """
    path = Path(file_path).resolve()
    root = Path(raw_root).resolve()

    if not path.exists():
        raise FileNotFoundError(
            f"File does not exist: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"Expected a file, received: {path}"
        )

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {path.suffix}. "
            f"Supported types: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"File must be inside the raw data directory: {root}"
        ) from exc

    metadata = _base_metadata(path, root)
    extension = path.suffix.lower()

    if extension == ".pdf":
        return _load_pdf(path, metadata)

    if extension == ".docx":
        return _load_docx(path, metadata)

    if extension == ".txt":
        return _load_txt(path, metadata)

    if extension == ".csv":
        return _load_csv(path, metadata)

    raise ValueError(
        f"No loader available for: {extension}"
    )
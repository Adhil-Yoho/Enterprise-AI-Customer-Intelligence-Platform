from __future__ import annotations
import hashlib
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150


def _create_chunk_id(
    source_document_id: str,
    start_index: int,
    chunk_index: int,
    content: str,
) -> str:
    """Generate a deterministic ID for each chunk."""

    raw_value = (
        f"{source_document_id}|"
        f"{start_index}|"
        f"{chunk_index}|"
        f"{content}"
    )

    return hashlib.sha256(
        raw_value.encode("utf-8")
    ).hexdigest()[:24]


def split_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """
    Split source documents into overlapping chunks.

    Original source metadata is preserved.
    Each chunk receives its own chunk ID and index.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size"
        )

    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
        add_start_index=True,
        strip_whitespace=True,
    )

    all_chunks = []

    for source_document in documents:

        source_document_id = source_document.metadata.get(
            "document_id"
        )

        if not source_document_id:
            raise ValueError(
                "Source document is missing document_id metadata"
            )

        chunks = splitter.split_documents(
            [source_document]
        )

        for chunk_index, chunk in enumerate(chunks):

            start_index = chunk.metadata.get("start_index")

            if start_index is None:
                raise ValueError(
                    "Splitter did not provide start_index metadata"
                )

            chunk_id = _create_chunk_id(
                source_document_id=str(source_document_id),
                start_index=int(start_index),
                chunk_index=chunk_index,
                content=chunk.page_content,
            )

            chunk.metadata.update(
                {
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_index,
                    "chunk_characters": len(
                        chunk.page_content
                    ),
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                    "start_index": start_index,
                }
            )

            all_chunks.append(chunk)

    return all_chunks

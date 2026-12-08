from __future__ import annotations
from pathlib import Path
from typing import Any
from src.agent.tool_registry import ToolRegistry, ToolSpec
from src.security.tool_input_validator import ToolInputValidator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "data" / "raw"

EXCLUDED_DIRECTORIES = {
    "resumes",
    "hr",
    "sales",
    "tickets",
    "telco",
}

RESUME_ROOT = (RAW_ROOT / "resumes").resolve()
ALLOWED_ANALYSIS_EXTENSIONS = {".pdf", ".txt"}

_rag_resources: dict[str, Any] | None = None
_skill_resources: dict[str, Any] | None = None

_tool_input_validator = ToolInputValidator()


def _validate_non_empty_text(value: str, parameter_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{parameter_name} must be a non-empty string")

    return value.strip()


def _load_rag_resources() -> dict[str, Any]:
    """Load and cache the existing RAG pipeline dependencies."""

    global _rag_resources

    if _rag_resources is not None:
        return _rag_resources

    from src.rag.document_loader import SUPPORTED_EXTENSIONS, load_file
    from src.rag.text_splitter import split_documents
    from src.rag.embedding_model import (
        load_embedding_model,
        generate_embeddings,
    )
    from src.rag.qdrant_store import (
        COLLECTION_NAME,
        create_qdrant_client,
    )
    from src.rag.hybrid_retriever import build_bm25_index
    from src.rag.query_enhancer import (
        rewrite_query,
        generate_hypothetical_document,
    )
    from src.rag.enhanced_retriever import search_enhanced_hybrid
    from src.rag.reranker import CrossEncoderReranker

    if not RAW_ROOT.exists():
        raise FileNotFoundError(
            f"Raw data directory does not exist: {RAW_ROOT}"
        )

    source_documents = []

    corpus_files = []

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

        corpus_files.append(path)

    for path in sorted(corpus_files):
        source_documents.extend(load_file(path, RAW_ROOT))

    chunks = split_documents(source_documents)

    if not chunks:
        raise RuntimeError("The RAG corpus contains no searchable chunks")

    bm25_index = build_bm25_index(chunks)
    embedding_model = load_embedding_model()
    reranker = CrossEncoderReranker()
    qdrant_client = create_qdrant_client()

    try:
        if not qdrant_client.collection_exists(COLLECTION_NAME):
            raise RuntimeError(
                "Qdrant collection does not exist. "
                "Run your existing vector-store build script first."
            )

        stored_count = qdrant_client.count(
            collection_name=COLLECTION_NAME,
            exact=True,
        ).count

        if stored_count != len(chunks):
            raise RuntimeError(
                f"Qdrant contains {stored_count} points, but the current "
                f"corpus has {len(chunks)} chunks. Rebuild the vector "
                "store before using document_search."
            )

    except Exception:
        qdrant_client.close()
        raise

    _rag_resources = {
        "chunks": chunks,
        "bm25_index": bm25_index,
        "embedding_model": embedding_model,
        "generate_embeddings": generate_embeddings,
        "rewrite_query": rewrite_query,
        "generate_hypothetical_document": generate_hypothetical_document,
        "search_enhanced_hybrid": search_enhanced_hybrid,
        "reranker": reranker,
        "qdrant_client": qdrant_client,
    }

    return _rag_resources


def _extract_candidate_content(candidate: Any) -> dict[str, Any]:
    """Normalize a reranked candidate into a source-backed result."""

    if isinstance(candidate, dict):
        document = candidate.get("document", candidate)
    else:
        document = candidate

    if isinstance(document, dict):
        text = document.get(
            "page_content",
            document.get("text", ""),
        )
        metadata = document.get("metadata", {})

        if not text and isinstance(document.get("document"), dict):
            nested = document["document"]
            text = nested.get(
                "page_content",
                nested.get("text", ""),
            )
            metadata = nested.get("metadata", metadata)

    else:
        text = getattr(document, "page_content", "")
        metadata = getattr(document, "metadata", {})

    if not isinstance(text, str):
        text = ""

    if not isinstance(metadata, dict):
        metadata = {}

    return {
        "text": text,
        "source_file": metadata.get("source_file"),
        "source_path": metadata.get("source_path"),
        "page_number": metadata.get("page_number"),
        "row_number": metadata.get("row_number"),
        "category": metadata.get("category"),
        "document_id": metadata.get("document_id"),
        "chunk_id": metadata.get("chunk_id"),
    }


def document_search(
    query: str,
    result_limit: int = 5,
) -> dict[str, Any]:
    """Search the existing RAG corpus and return ranked evidence passages."""

    query = _validate_non_empty_text(query, "query")

    if (
        not isinstance(result_limit, int)
        or isinstance(result_limit, bool)
        or not 1 <= result_limit <= 20
    ):
        raise ValueError("result_limit must be an integer between 1 and 20")

    resources = _load_rag_resources()

    rewritten_query = resources["rewrite_query"](query)

    hypothetical_document = (
        resources["generate_hypothetical_document"](query)
    )

    embeddings = resources["generate_embeddings"](
        [query, rewritten_query, hypothetical_document],
        resources["embedding_model"],
    )

    fused_results = resources["search_enhanced_hybrid"](
        original_query=query,
        rewritten_query=rewritten_query,
        hypothetical_document=hypothetical_document,
        original_embedding=embeddings[0],
        rewritten_embedding=embeddings[1],
        hypothetical_embedding=embeddings[2],
        bm25_index=resources["bm25_index"],
        chunks=resources["chunks"],
        qdrant_client=resources["qdrant_client"],
        candidate_limit=20,
        result_limit=20,
    )

    reranked_results = resources["reranker"].rerank(
        query=query,
        documents=fused_results,
        top_k=result_limit,
    )

    results = []

    for item in reranked_results:
        candidate = item["document"]
        normalized = _extract_candidate_content(candidate)

        results.append({
            **normalized,
            "rerank_score": item["rerank_score"],
            "rerank_position": item["rerank_position"],
        })

    return {
        "query": query,
        "result_count": len(results),
        "results": results,
        "note": (
            "Results are retrieved source passages. "
            "They are evidence for the agent, not independently "
            "verified final answers. Hypothetical retrieval text "
            "is not factual evidence."
        ),
    }


def _load_skill_resources() -> dict[str, Any]:
    """Load and cache spaCy and the existing skill matcher."""

    global _skill_resources

    if _skill_resources is not None:
        return _skill_resources

    import spacy

    from src.nlp.skill_extractor import (
        build_skill_matcher,
        extract_skills,
    )

    nlp = spacy.load("en_core_web_sm")
    matcher, skill_categories = build_skill_matcher(nlp)

    _skill_resources = {
        "nlp": nlp,
        "matcher": matcher,
        "skill_categories": skill_categories,
        "extract_skills": extract_skills,
    }

    return _skill_resources


def skill_extraction(text: str) -> dict[str, Any]:
    """Extract skills from supplied text without writing report files."""

    text = _validate_non_empty_text(text, "text")

    if len(text) > 100_000:
        raise ValueError("text exceeds the 100,000-character limit")

    resources = _load_skill_resources()

    skills = resources["extract_skills"](
        text,
        resources["nlp"],
        resources["matcher"],
        resources["skill_categories"],
    )

    return {
        "skill_count": len(skills),
        "skills": skills,
    }


def _validate_resume_path(file_path: str) -> Path:
    """Restrict document analysis to supported files under data/raw/resumes."""

    file_path = _validate_non_empty_text(file_path, "file_path")

    candidate = Path(file_path)

    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate

    candidate = candidate.resolve()

    try:
        candidate.relative_to(RESUME_ROOT)
    except ValueError as exc:
        raise ValueError(
            "Document analysis is restricted to files inside "
            f"{RESUME_ROOT}"
        ) from exc

    if not candidate.exists():
        raise FileNotFoundError(
            f"Document does not exist: {candidate}"
        )

    if not candidate.is_file():
        raise ValueError("The supplied path must point to a file")

    if candidate.suffix.lower() not in ALLOWED_ANALYSIS_EXTENSIONS:
        raise ValueError(
            "Document analysis supports only PDF and TXT files"
        )

    return candidate


def document_analysis(
    file_path: str,
    job_criteria: list[str] | None = None,
) -> dict[str, Any]:
    """Analyze a permitted resume document using the existing analyzer."""

    candidate_path = _validate_resume_path(file_path)

    if job_criteria is not None:
        if not isinstance(job_criteria, list):
            raise TypeError("job_criteria must be a list of strings")

        if any(
            not isinstance(item, str) or not item.strip()
            for item in job_criteria
        ):
            raise ValueError(
                "Every job criterion must be a non-empty string"
            )

    from src.document_analysis.document_loader import load_document
    from src.document_analysis.document_analyzer import analyze_document

    document = load_document(candidate_path)

    analysis = analyze_document(
        document,
        job_criteria=job_criteria,
    )

    if hasattr(analysis, "model_dump"):
        analysis_result = analysis.model_dump(mode="json")
    elif hasattr(analysis, "dict"):
        analysis_result = analysis.dict()
    elif isinstance(analysis, dict):
        analysis_result = analysis
    else:
        analysis_result = str(analysis)

    return {
        "source_file": candidate_path.name,
        "analysis": analysis_result,
        "important_note": (
            "This is document analysis only. It must not be used "
            "as an automated hiring, rejection, or candidate-ranking decision."
        ),
    }


def create_platform_tool_registry() -> ToolRegistry:
    """Create the registry and register the platform's three tools."""

    registry = ToolRegistry()

    registry.register(
        ToolSpec(
            name="document_search",
            description=(
                "Search the enterprise RAG corpus using enhanced hybrid "
                "retrieval and reranking. Returns source passages and metadata."
            ),
            required_parameters=("query",),
            optional_parameters=("result_limit",),
            handler=document_search,
        )
    )

    registry.register(
        ToolSpec(
            name="skill_extraction",
            description=(
                "Extract skills from supplied text using the existing "
                "spaCy skill matcher."
            ),
            required_parameters=("text",),
            optional_parameters=(),
            handler=skill_extraction,
        )
    )

    registry.register(
        ToolSpec(
            name="document_analysis",
            description=(
                "Analyze a PDF or TXT resume stored under data/raw/resumes. "
                "Does not make hiring decisions."
            ),
            required_parameters=("file_path",),
            optional_parameters=("job_criteria",),
            handler=document_analysis,
        )
    )

    return registry


platform_tool_registry = create_platform_tool_registry()



def execute_platform_tool(
    tool_name: str,
    tool_input: dict[str, Any],
):

    validation = _tool_input_validator.validate(
        tool_name,
        tool_input,
    )

    if not validation.is_valid:
        raise ValueError(
            f"Tool execution rejected: {validation.message}"
        )

    return platform_tool_registry.execute(
        tool_name,
        validation.cleaned_input,
    )

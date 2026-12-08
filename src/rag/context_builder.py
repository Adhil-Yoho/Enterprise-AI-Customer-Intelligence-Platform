from __future__ import annotations
from typing import Any

DEFAULT_MAX_CONTEXT_CHARS = 12000


def _format_source(
    source_file: str,
    page_number: int | None,
) -> str:
    """Create the citation label used by the answer generator"""

    if page_number is None:
        return f"[Source: {source_file}]"

    return f"[Source: {source_file}, Page {page_number}]"


def build_context(
    evidence_result: dict[str, Any],
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> dict[str, Any]:
    """Build bounded evidence context with matching source metadata"""

    if not isinstance(evidence_result, dict):
        raise TypeError("evidence_result must be a dictionary")

    if (
        not isinstance(max_context_chars, int)
        or isinstance(max_context_chars, bool)
        or max_context_chars <= 0
    ):
        raise ValueError(
            "max_context_chars must be a positive integer"
        )

    evidence_items = evidence_result.get("selected_evidence", [])

    if not isinstance(evidence_items, list):
        raise TypeError("selected_evidence must be a list")

    conflict_detected = bool(
        evidence_result.get("conflict_detected", False)
    )

    sections: list[str] = []
    sources: list[dict[str, Any]] = []
    used_chars = 0
    truncated = False

    if conflict_detected:
        warning = (
            "IMPORTANT: The retrieved documents contain conflicting "
            "evidence. Do not choose one source as authoritative "
            "unless the evidence explicitly establishes precedence."
        )

        if len(warning) <= max_context_chars:
            sections.append(warning)
            used_chars = len(warning)
        else:
            truncated = True

    for index, evidence in enumerate(evidence_items, start=1):
        if not isinstance(evidence, dict):
            continue

        source_file = evidence.get("source_file", "Unknown source")
        page_number = evidence.get("page_number")
        text = evidence.get("text", "")

        if not isinstance(text, str) or not text.strip():
            continue

        source_file = str(source_file)
        citation = _format_source(source_file, page_number)

        header = (
            f"Evidence {index}\n"
            f"{citation}\n"
            "Content:\n"
        )

        separator = "\n\n" if sections else ""
        remaining = max_context_chars - used_chars - len(separator)

        if remaining <= len(header):
            truncated = True
            break

        content = text.strip()
        available_text_chars = remaining - len(header)

        if len(content) > available_text_chars:
            content = content[:available_text_chars].rstrip()
            truncated = True

        if not content:
            truncated = True
            break

        section = header + content
        sections.append(section)
        used_chars += len(separator) + len(section)

        sources.append({
            "source_file": source_file,
            "page_number": page_number,
            "citation": citation,
        })

        if truncated:
            break

    context = "\n\n".join(sections)

    if not sources:
        return {
            "status": "NO_RELEVANT_EVIDENCE",
            "conflict_detected": False,
            "context": "",
            "sources": [],
            "included_evidence_count": 0,
            "truncated": truncated,
            "context_characters": 0,
            "max_context_chars": max_context_chars,
        }

    return {
        "status": evidence_result.get(
            "status",
            "EVIDENCE_FOUND",
        ),
        "conflict_detected": conflict_detected,
        "context": context,
        "sources": sources,
        "included_evidence_count": len(sources),
        "truncated": truncated,
        "context_characters": len(context),
        "max_context_chars": max_context_chars,
    }
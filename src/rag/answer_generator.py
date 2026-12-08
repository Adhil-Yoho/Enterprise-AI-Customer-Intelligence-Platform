import re
from typing import Any
from src.document_analysis.nvidia_client import generate_response

def _get_allowed_citations(
    evidence_result: dict[str, Any],
) -> list[str]:
    """Extract unique citations from the supplied source metadata."""

    allowed = []

    for source in evidence_result.get("sources", []):
        citation = source.get("citation")

        if not citation:
            filename = (
                source.get("source_file")
                or source.get("filename")
            )
            page = source.get("page_number")

            if filename:
                if page is not None:
                    citation = (
                        f"[Source: {filename}, Page {page}]"
                    )
                else:
                    citation = f"[Source: {filename}]"

        if citation:
            citation = citation.strip()

            if not citation.startswith("["):
                citation = f"[{citation}]"

            if citation not in allowed:
                allowed.append(citation)

    return allowed


def _normalize_combined_citations(
    answer: str,
    allowed_citations: list[str],
) -> str:
    """Normalize citations only when they match allowed sources."""

    allowed = set(allowed_citations)

    bracket_pattern = re.compile(r"\[([^\[\]\n]+)\]")

    def normalize_match(match: re.Match) -> str:
        citation_body = match.group(1).strip()

        parts = re.split(
            r";\s*(?=Source:)",
            citation_body,
        )

        normalized_citations = []

        for part in parts:
            part = part.strip()

            if part.startswith("Source:"):
                citation = f"[{part}]"
            else:
                citation = f"[Source: {part}]"

            normalized_citations.append(citation)

        if all(
            citation in allowed
            for citation in normalized_citations
        ):
            return "\n".join(normalized_citations)

        return match.group(0)

    return bracket_pattern.sub(
        normalize_match,
        answer,
    )


def validate_answer_citations(
    answer: str,
    evidence_result: dict[str, Any],
) -> dict[str, Any]:
    """Validate citations against the supplied sources."""

    allowed_citations = _get_allowed_citations(
        evidence_result
    )

    citation_pattern = re.compile(
        r"\[Source:\s*.*?\]"
    )

    found_citations = citation_pattern.findall(answer)

    valid_citations = [
        citation
        for citation in found_citations
        if citation in allowed_citations
    ]

    invalid_citations = [
        citation
        for citation in found_citations
        if citation not in allowed_citations
    ]

    conflict_detected = evidence_result.get(
        "conflict_detected",
        False,
    )

    if conflict_detected:
        all_required_sources_cited = all(
            citation in valid_citations
            for citation in allowed_citations
        )
    else:
        all_required_sources_cited = True

    valid = (
        len(found_citations) > 0
        and len(invalid_citations) == 0
        and all_required_sources_cited
    )

    return {
        "valid": valid,
        "allowed_citations": allowed_citations,
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
        "citation_count": len(found_citations),
        "all_required_sources_cited": (
            all_required_sources_cited
        ),
    }


def _build_system_prompt(
    allowed_citations: list[str],
) -> str:
    """Build a strict evidence-grounded system prompt."""

    citation_list = "\n".join(allowed_citations)

    return f"""
You are an enterprise document question-answering assistant.

Answer questions using ONLY the retrieved evidence.

STRICT RULES:

1. Answer only what the user explicitly asks.
2. Use only facts explicitly supported by the retrieved evidence.
3. Do not add unrelated explanations, examples, or assumptions.
4. Keep answers concise, preferably one or two sentences.
5. Every factual claim must have an exact citation.
6. Use citations exactly as provided in the allowed list.
7. Never invent, modify, or approximate citations.
8. If evidence is insufficient, clearly state that the documents
   do not provide enough information.
9. If retrieved documents contradict each other, explicitly
   identify the conflicting statements and cite both sources.
10. Never silently choose one conflicting policy.
11. Never combine different policy provisions into a new rule.
12. Do not infer facts that are not explicitly stated.
13. Do not include unsupported details to make an answer longer.
14. Return only the final answer. Do not include your reasoning.

ALLOWED CITATIONS:

{citation_list}
""".strip()


def _build_user_prompt(
    question: str,
    evidence_result: dict[str, Any],
    conversation_context: str | None = None,
) -> str:
    """Build the user prompt from formatted or raw evidence."""

    formatted_context = evidence_result.get("context")

    if isinstance(formatted_context, str):
        evidence_text = formatted_context.strip()
    else:
        passages = (
            evidence_result.get("selected_evidence")
            or evidence_result.get("passages")
            or evidence_result.get("evidence")
            or evidence_result.get("results")
            or []
        )

        evidence_sections = []

        for index, passage in enumerate(
            passages,
            start=1,
        ):
            if isinstance(passage, str):
                passage_text = passage
                citation = None

            elif isinstance(passage, dict):
                passage_text = (
                    passage.get("text")
                    or passage.get("content")
                    or passage.get("page_content")
                    or ""
                )

                citation = passage.get("citation")

                if not citation:
                    filename = (
                        passage.get("source_file")
                        or passage.get("filename")
                    )
                    page = passage.get("page_number")

                    if filename:
                        if page is not None:
                            citation = (
                                f"[Source: {filename}, Page {page}]"
                            )
                        else:
                            citation = f"[Source: {filename}]"
            else:
                continue

            if passage_text:
                section = (
                    f"Evidence {index}:\n{passage_text}"
                )

                if citation:
                    section += f"\nCitation: {citation}"

                evidence_sections.append(section)

        evidence_text = "\n\n".join(evidence_sections)

    if not evidence_text:
        evidence_text = "No evidence passages were supplied."

    conversation_text = (
        conversation_context.strip()
        if conversation_context
        else "No previous conversation context."
    )

    return f"""
PREVIOUS CONVERSATION:
{conversation_text}

RETRIEVED EVIDENCE:
{evidence_text}

USER QUESTION:
{question}

Answer using only the retrieved evidence.
Follow all citation and faithfulness rules.
""".strip()


def generate_rag_answer(
    question: str,
    evidence_result: dict[str, Any] | None = None,
    conversation_context: str | None = None,
    max_tokens: int = 1000,
    context_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Generate an evidence-grounded answer.

    Supports both parameter names:
        evidence_result
        context_result

    Returns:
        status
        answer
        citation_validation
        sources
        conflict_detected
        llm_called
    """

    if context_result is not None:
        evidence_data = context_result
    elif evidence_result is not None:
        evidence_data = evidence_result
    else:
        evidence_data = {}

    sources = evidence_data.get("sources", [])

    conflict_detected = evidence_data.get(
        "conflict_detected",
        False,
    )

    allowed_citations = _get_allowed_citations(
        evidence_data
    )

    formatted_context = evidence_data.get("context")

    if isinstance(formatted_context, str):
        has_evidence = bool(formatted_context.strip())
    else:
        passages = (
            evidence_data.get("selected_evidence")
            or evidence_data.get("passages")
            or evidence_data.get("evidence")
            or evidence_data.get("results")
            or []
        )

        has_evidence = any(
            (
                isinstance(passage, str)
                and passage.strip()
            )
            or (
                isinstance(passage, dict)
                and isinstance(
                    passage.get("text")
                    or passage.get("content")
                    or passage.get("page_content"),
                    str,
                )
                and bool(
                    (
                        passage.get("text")
                        or passage.get("content")
                        or passage.get("page_content")
                    ).strip()
                )
            )
            for passage in passages
        )

    if not has_evidence or not allowed_citations:
        fallback_answer = (
            "I could not find relevant information in the "
            "available documents to answer this question."
        )

        validation = validate_answer_citations(
            fallback_answer,
            evidence_data,
        )

        return {
            "status": "NO_RELEVANT_EVIDENCE",
            "answer": fallback_answer,
            "citation_validation": validation,
            "sources": sources,
            "conflict_detected": conflict_detected,
            "llm_called": False,
        }

    system_prompt = _build_system_prompt(
        allowed_citations
    )

    user_prompt = _build_user_prompt(
        question=question,
        evidence_result=evidence_data,
        conversation_context=conversation_context,
    )

    try:
        response = generate_response(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
        )

        if isinstance(response, dict):
            answer = (
                response.get("content")
                or response.get("text")
                or response.get("answer")
                or ""
            )
        else:
            answer = str(response or "")

        answer = answer.strip()

        if not answer:
            raise ValueError(
                "The LLM returned an empty answer."
            )

    except Exception as exc:
        return {
            "status": "GENERATION_FAILED",
            "answer": (
                "I could not generate an answer because "
                "the language model request failed."
            ),
            "error": str(exc),
            "citation_validation": {
                "valid": False,
                "allowed_citations": allowed_citations,
                "valid_citations": [],
                "invalid_citations": [],
                "citation_count": 0,
                "all_required_sources_cited": False,
            },
            "sources": sources,
            "conflict_detected": conflict_detected,
            "llm_called": True,
        }

    answer = _normalize_combined_citations(
        answer,
        allowed_citations,
    )

    citation_validation = validate_answer_citations(
        answer,
        evidence_data,
    )

    return {
        "status": "ANSWER_GENERATED",
        "answer": answer,
        "citation_validation": citation_validation,
        "sources": sources,
        "conflict_detected": conflict_detected,
        "llm_called": True,
    }

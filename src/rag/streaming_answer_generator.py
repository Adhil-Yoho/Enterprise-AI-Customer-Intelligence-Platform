from __future__ import annotations
from typing import Any, Generator
from src.document_analysis.nvidia_client import (
    create_nvidia_client,
    get_nvidia_model,
)
from src.rag.answer_generator import (
    _build_system_prompt,
    _build_user_prompt,
    validate_answer_citations,
)
from src.rag.retry_handler import run_with_retry

NO_EVIDENCE_MESSAGE = (
    "I could not find relevant information in the available "
    "documents to answer this question."
)

def stream_rag_answer(
    question: str,
    context_result: dict[str, Any],
    max_tokens: int = 1200,
    conversation_context: dict[str, Any] | None = None,
) -> Generator[str, None, None]:
    """
    Stream a RAG answer using retrieved evidence and optional
    conversation memory.

    Important:
    Text is yielded before final citation validation. The caller should
    treat streamed text as provisional until the stream finishes and
    validate_streamed_answer() succeeds.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string")

    if not isinstance(context_result, dict):
        raise ValueError("context_result must be a dictionary")

    context = context_result.get("context", "")

    if not context or not context.strip():
        yield (
            "I could not find relevant information in the available "
            "documents to answer this question."
        )
        return

    has_memory = bool(
        conversation_context
        and (
            conversation_context.get("summary")
            or conversation_context.get("recent_messages_text")
        )
    )

    system_prompt = _build_system_prompt(
        conflict_detected=context_result.get(
            "conflict_detected", False
        ),
        has_conversation_memory=has_memory,
    )

    user_prompt = _build_user_prompt(
        question=question,
        context=context,
        conversation_context=conversation_context,
    )

    client = create_nvidia_client()
    model = get_nvidia_model()

    stream = run_with_retry(
        client.chat.completions.create,
        model=model,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        temperature=1.0,
        top_p=0.95,
        max_tokens=max_tokens,
        stream=True,
        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": True,
            }
        },
    )

    for chunk in stream:
        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta
        content = getattr(delta, "content", None)

        if content:
            yield content


def validate_streamed_answer(
    answer: str,
    context_result: dict[str, Any],
) -> dict[str, Any]:
    """
    Validate a completed streamed answer against retrieved citations.
    """

    if not isinstance(answer, str) or not answer.strip():
        citation_validation = {
            "valid": False,
            "allowed_citations": [],
            "valid_citations": [],
            "invalid_citations": [],
            "missing_citations": [],
            "all_required_sources_cited": False,
        }

        return {
            "status": "VALIDATION_FAILED",
            "valid": False,
            "citation_validation": citation_validation,
            **citation_validation,
        }

    citation_validation = validate_answer_citations(
        answer=answer,
        context_result=context_result,
    )

    allowed_citations = citation_validation["allowed_citations"]
    valid_citations = citation_validation["valid_citations"]

    missing_citations = [
        citation
        for citation in allowed_citations
        if citation not in valid_citations
    ]

    citation_validation["missing_citations"] = missing_citations

    status = (
        "VALIDATION_PASSED"
        if citation_validation["valid"]
        else "VALIDATION_FAILED"
    )

    return {
        "status": status,
        "valid": citation_validation["valid"],
        "citation_validation": citation_validation,
        **citation_validation,
    }

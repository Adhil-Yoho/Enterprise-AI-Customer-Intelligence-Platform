from __future__ import annotations

from src.document_analysis.nvidia_client import generate_response

QUERY_REWRITE_SYSTEM_PROMPT = """
You are a search-query rewriting component for an enterprise document
retrieval system.

Rewrite the user's question into ONE concise, standalone search query.

Rules:
- Preserve the original intent.
- Preserve names, dates, departments, products and constraints.
- Do not answer the question.
- Do not add facts or assumptions.
- Do not invent policy values, dates or names.
- Return only the rewritten query.
- Do not use markdown, numbering or explanations.
"""

HYDE_SYSTEM_PROMPT = """
You generate hypothetical passages to improve document retrieval.

Given a user's question, write a short hypothetical passage describing
the kind of information a relevant enterprise document might contain.

Rules:
- This is a retrieval aid, not a factual answer.
- Do not claim that the passage comes from a real document.
- Do not invent specific names, dates, policy values, percentages,
  entitlements or company rules.
- Use general descriptions of relevant topics and terminology.
- Preserve the intent of the user's question.
- Write 2 to 4 concise sentences.
- Return only the hypothetical passage.
- Do not use markdown or headings.
"""

def _clean_model_output(response: str) -> str:
    """Remove surrounding whitespace and simple markdown fences."""

    if not isinstance(response, str):
        raise TypeError("The NVIDIA model response must be a string")

    cleaned = response.strip()

    if cleaned.startswith("```") and cleaned.endswith("```"):
        lines = cleaned.splitlines()

        if len(lines) >= 3:
            cleaned = "\n".join(lines[1:-1]).strip()

    if not cleaned:
        raise ValueError("The NVIDIA model returned empty text")

    return cleaned

def rewrite_query(original_query: str) -> str:
    """Rewrite a user's question into a standalone retrieval query."""

    if not isinstance(original_query, str):
        raise TypeError("The original query must be a string")

    original_query = original_query.strip()

    if not original_query:
        raise ValueError("The original query cannot be empty")

    rewritten = generate_response(
        system_prompt=QUERY_REWRITE_SYSTEM_PROMPT,
        user_prompt=f"User question:\n{original_query}",
        max_tokens=200,
    )

    rewritten = _clean_model_output(rewritten)

    if len(rewritten) > 1000:
        raise ValueError("The rewritten query is unexpectedly long")

    return rewritten

def generate_hypothetical_document(original_query: str) -> str:
    """
    Generate a hypothetical passage for retrieval only.

    Never treat this generated passage as factual evidence.
    """

    if not isinstance(original_query, str):
        raise TypeError("The original query must be a string")

    original_query = original_query.strip()

    if not original_query:
        raise ValueError("The original query cannot be empty")

    hypothetical_text = generate_response(
        system_prompt=HYDE_SYSTEM_PROMPT,
        user_prompt=f"User question:\n{original_query}",
        max_tokens=350,
    )

    hypothetical_text = _clean_model_output(hypothetical_text)

    if len(hypothetical_text) > 3000:
        raise ValueError(
            "The hypothetical passage is unexpectedly long"
        )

    return hypothetical_text
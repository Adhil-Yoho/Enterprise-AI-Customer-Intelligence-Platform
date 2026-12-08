from __future__ import annotations
import re
from collections import defaultdict
from typing import Any

ANNUAL_LEAVE_TERMS = (
    "annual leave",
    "annual pto",
    "paid annual leave",
    "paid time off",
    "pto allowance",
    "vacation entitlement",
)

def extract_annual_entitlement(text: str) -> list[float]:
    """Extract values explicitly associated with annual leave."""

    patterns = [
        r"(\d+(?:\.\d+)?)\s+days?\s+of\s+(?:paid\s+)?"
        r"(?:annual\s+leave|annual\s+pto|paid\s+time\s+off|pto)",

        r"(\d+(?:\.\d+)?)\s+days?\s+"
        r"(?:of\s+)?(?:paid\s+)?"
        r"(?:annual\s+leave|annual\s+pto|paid\s+time\s+off|pto)",

        r"(?:annual\s+leave|annual\s+pto|paid\s+time\s+off|pto)"
        r".{0,50}?(\d+(?:\.\d+)?)\s+days?",
    ]

    values: list[float] = []

    for pattern in patterns:
        matches = re.findall(
            pattern,
            text,
            flags=re.IGNORECASE,
        )

        for match in matches:
            value = float(match)

            if value not in values:
                values.append(value)

    return values

def is_annual_leave_evidence(text: str) -> bool:
    """Check whether text contains an annual leave entitlement."""

    normalized = " ".join(text.lower().split())

    has_annual_term = any(
        term in normalized
        for term in ANNUAL_LEAVE_TERMS
    )

    if not has_annual_term:
        return False

    return bool(extract_annual_entitlement(text))

def select_evidence(
    reranked_results: list[dict[str, Any]],
    top_k: int = 10,
) -> dict[str, Any]:
    """
    Select annual-leave evidence and identify conflicting values.

    This function is intentionally not a general-purpose selector
    for benefits, onboarding, remote work or other HR topics.
    """

    if not isinstance(reranked_results, list):
        raise TypeError("reranked_results must be a list")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    selected_evidence = []

    for result in reranked_results:
        document = result.get("document", {})

        if not isinstance(document, dict):
            continue

        text = document.get("text", "")

        if not isinstance(text, str) or not text.strip():
            continue

        if not is_annual_leave_evidence(text):
            continue

        metadata = document.get("metadata", {})

        if not isinstance(metadata, dict):
            metadata = {}

        evidence = {
            "source_file": metadata.get(
                "source_file",
                "Unknown source",
            ),
            "page_number": metadata.get("page_number"),
            "category": metadata.get("category"),
            "annual_entitlement_days": (
                extract_annual_entitlement(text)
            ),
            "rerank_score": result.get("rerank_score"),
            "text": text.strip(),
        }

        selected_evidence.append(evidence)

    selected_evidence = selected_evidence[:top_k]

    sources_by_value = defaultdict(list)

    for evidence in selected_evidence:
        for value in evidence["annual_entitlement_days"]:
            sources_by_value[value].append(evidence)

    conflicting_values = {}

    for value, evidence_items in sources_by_value.items():
        source_names = {
            item["source_file"]
            for item in evidence_items
        }

        conflicting_values[value] = sorted(source_names)

    distinct_values = list(conflicting_values.keys())

    conflict_detected = len(distinct_values) > 1

    if conflict_detected:
        status = "CONFLICT_DETECTED"
    elif selected_evidence:
        status = "EVIDENCE_FOUND"
    else:
        status = "NO_RELEVANT_EVIDENCE"

    return {
        "status": status,
        "conflict_detected": conflict_detected,
        "selected_evidence_count": len(selected_evidence),
        "selected_evidence": selected_evidence,
        "conflicting_entitlement_values": conflicting_values,
    }
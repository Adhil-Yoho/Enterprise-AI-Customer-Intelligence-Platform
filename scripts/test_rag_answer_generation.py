from src.rag.context_builder import build_context
from src.rag.answer_generator import generate_rag_answer


def create_test_evidence():

    return {
        "status": "CONFLICT_DETECTED",
        "conflict_detected": True,
        "selected_evidence_count": 2,
        "selected_evidence": [
            {
                "source_file": "hr_policy_01_leave.pdf",
                "page_number": 1,
                "category": "HR",
                "annual_entitlement_days": [24.0],
                "rerank_score": 5.2882,
                "text": (
                    "Company: Acme Corporation\n"
                    "Policy ID: HR-001\n"
                    "Title: Annual Leave Policy\n"
                    "Effective Date: 2025-01-15\n"
                    "All full-time employees are eligible for "
                    "24 days of paid annual leave per calendar year. "
                    "Leave accrues monthly at a rate of 2 days."
                ),
            },
            {
                "source_file": "01_PTO_and_Leave_Policy.pdf",
                "page_number": 1,
                "category": "HR",
                "annual_entitlement_days": [15.0],
                "rerank_score": 2.5404,
                "text": (
                    "Acme Corp - Paid Time Off & Leave Policy\n"
                    "Document 01 | People Operations\n"
                    "Effective January 2025\n"
                    "Full-time employees accrue 15 days of paid "
                    "time off per calendar year. PTO accrues at "
                    "1.25 days per month."
                ),
            },
        ],
        "conflicting_entitlement_values": {
            24.0: ["hr_policy_01_leave.pdf"],
            15.0: ["01_PTO_and_Leave_Policy.pdf"],
        },
    }


def main():

    print("=" * 65)
    print("RAG GROUNDED ANSWER GENERATION TEST")
    print("=" * 65)

    question = (
        "How many days of annual leave do employees receive?"
    )

    print("\n1. BUILDING EVIDENCE CONTEXT")

    evidence_result = create_test_evidence()

    context_result = build_context(
        evidence_result=evidence_result,
        max_context_chars=12000,
    )

    print("Context status:", context_result["status"])
    print(
        "Evidence passages:",
        context_result["included_evidence_count"],
    )
    print(
        "Conflict detected:",
        context_result["conflict_detected"],
    )


    print("\n2. CALLING NVIDIA Nemotron")

    print("Question:", question)
    print("Sending evidence to the LLM...")

    result = generate_rag_answer(
        question=question,
        context_result=context_result,
        max_tokens=1200,
    )


    print("\n3. GENERATED ANSWER")
    print("=" * 65)

    print(result["answer"])


    print("\n4. CITATION VALIDATION")
    print("=" * 65)

    print("Status:", result["status"])
    print(
        "Citation validation:",
        result["citation_validation"],
    )
    print(
        "Conflict detected:",
        result["conflict_detected"],
    )
    print("LLM called:", result["llm_called"])

    print("\nCitations found:")

    citation_validation = result.get("citation_validation", {})

    valid_citations = citation_validation.get("valid_citations", [])

    for citation in valid_citations:
        print("-", citation)

    if result["status"] == "CITATION_VALIDATION_FAILED":

        print("\nRequired citations:")

        required_citations = citation_validation.get(
            "required_citations",
            result.get("required_citations", [])
        )

        for citation in required_citations:
            print("-", citation)


    print("\n5. TESTING NO-EVIDENCE FALLBACK")
    print("=" * 65)

    empty_context = build_context(
        evidence_result={
            "status": "NO_RELEVANT_EVIDENCE",
            "conflict_detected": False,
            "selected_evidence_count": 0,
            "selected_evidence": [],
            "conflicting_entitlement_values": {},
        }
    )

    fallback_result = generate_rag_answer(
        question="What is the company's office address?",
        context_result=empty_context,
    )

    print("Fallback status:", fallback_result["status"])
    print("Fallback answer:", fallback_result["answer"])
    print("LLM called:", fallback_result["llm_called"])

    assert fallback_result["status"] == "NO_RELEVANT_EVIDENCE"
    assert fallback_result["llm_called"] is False

    fallback_citation_validation = fallback_result.get("citation_validation")

    print("Fallback citation validation:", fallback_citation_validation,)

    print(
        "Fallback result keys:",
        list(fallback_result.keys()),
)
    print("No evidence fallback validation passed")

    print("\nNo-evidence fallback validation passed")

    print("\n" + "=" * 65)

    if result["status"] == "ANSWER_GENERATED":
        print("ANSWER GENERATION AND CITATION VALIDATION PASSED")

    elif result["status"] == "CITATION_VALIDATION_FAILED":
        print("ANSWER GENERATED, BUT CITATION VALIDATION FAILED")
        print("Do not use the generated response as a final answer.")

    else:
        print("ANSWER GENERATION DID NOT COMPLETE SUCCESSFULLY")

    print("=" * 65)


if __name__ == "__main__":
    main()

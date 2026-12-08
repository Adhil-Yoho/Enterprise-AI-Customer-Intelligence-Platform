from src.rag.streaming_answer_generator import (
    NO_EVIDENCE_MESSAGE,
    stream_rag_answer,
    validate_streamed_answer,
)


def main():
    print("=" * 65)
    print("RAG STREAMING ANSWER GENERATION TEST")
    print("=" * 65)

    context_result = {
        "status": "CONFLICT_DETECTED",
        "conflict_detected": True,
        "context": """
IMPORTANT: The supplied documents contain conflicting annual leave
entitlement values. Do not choose one value as authoritative.

Evidence 1:
[Source: hr_policy_01_leave.pdf, Page 1]
Full-time employees receive 24 days of annual leave per year.

Evidence 2:
[Source: 01_PTO_and_Leave_Policy.pdf, Page 1]
Employees receive 15 days of annual PTO per year.
""",
        "sources": [
            {
                "source_file": "hr_policy_01_leave.pdf",
                "page_number": 1,
            },
            {
                "source_file": "01_PTO_and_Leave_Policy.pdf",
                "page_number": 1,
            },
        ],
        "included_evidence": 2,
    }

    question = (
        "How many days of annual leave do employees receive?"
    )

    print("\n1. STREAMING NVIDIA RESPONSE")
    print("-" * 65)
    print(f"Question: {question}")
    print("\nGenerated answer:\n")

    answer_parts = []

    try:
        for text_chunk in stream_rag_answer(
            question=question,
            context_result=context_result,
            max_tokens=1200,
        ):
            answer_parts.append(text_chunk)

            print(text_chunk, end="", flush=True)

        print("\n\n2. VALIDATING COMPLETED ANSWER")
        print("-" * 65)

        complete_answer = "".join(answer_parts)

        validation = validate_streamed_answer(
            answer=complete_answer,
            context_result=context_result,
        )

        print(f"Status: {validation['status']}")
        print(
            "Citation validation:",
            validation["citation_validation"],
        )

        if validation["missing_citations"]:
            print("Missing citations:")
            for citation in validation["missing_citations"]:
                print(f"- {citation}")

        if validation["citation_validation"]:
            print("\nRequired citations found:")
            for source in context_result["sources"]:
                print(
                    f"- [Source: {source['source_file']}, "
                    f"Page {source['page_number']}]"
                )

    except Exception as exc:
        print("\n\nSTREAMING TEST FAILED")
        print(f"Error type: {type(exc).__name__}")
        print(f"Error: {exc}")
        raise

    print("\n3. TESTING NO-EVIDENCE FALLBACK")
    print("-" * 65)

    empty_context = {
        "status": "NO_RELEVANT_EVIDENCE",
        "conflict_detected": False,
        "context": "",
        "sources": [],
        "included_evidence": 0,
    }

    fallback_chunks = list(
        stream_rag_answer(
            question="What is the company's travel allowance?",
            context_result=empty_context,
        )
    )

    fallback_answer = "".join(fallback_chunks)

    print(f"Fallback answer: {fallback_answer}")

    assert fallback_answer == NO_EVIDENCE_MESSAGE

    print("No-evidence fallback validation passed")
    print("The fallback does not make an NVIDIA API request")

    print("\n" + "=" * 65)
    print("RAG STREAMING TEST COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
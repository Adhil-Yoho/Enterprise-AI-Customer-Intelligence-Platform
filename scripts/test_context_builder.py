from src.rag.context_builder import build_context

def main():

    print("=" * 65)
    print("RAG CONTEXT ASSEMBLY TEST")
    print("=" * 65)


    evidence_result = {
        "status": "CONFLICT_DETECTED",
        "conflict_detected": True,
        "selected_evidence_count": 2,
        "selected_evidence": [
            {
                "source_file": "hr_policy_01_leave.pdf",
                "page_number": 1,
                "category": "HR",
                "annual_entitlement_days": [24.0],
                "rerank_score": 5.288208961486816,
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
                "rerank_score": 2.540435791015625,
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


    print("\n1. BUILDING CONTEXT")

    result = build_context(
        evidence_result=evidence_result,
        max_context_chars=12000,
    )


    print("\n2. GENERATED CONTEXT")
    print("=" * 65)

    print(result["context"])


    print("\n3. SOURCE REFERENCES")
    print("=" * 65)

    for source in result["sources"]:
        print(source["citation"])


    print("\n4. CONTEXT METADATA")
    print("=" * 65)

    print("Status:", result["status"])
    print("Conflict detected:", result["conflict_detected"])
    print("Evidence included:", result["included_evidence_count"])
    print("Context characters:", result["context_characters"])
    print("Maximum characters:", result["max_context_chars"])
    print("Truncated:", result["truncated"])


    print("\n5. VALIDATION")
    print("=" * 65)

    assert result["status"] == "CONFLICT_DETECTED"
    assert result["conflict_detected"] is True
    assert result["included_evidence_count"] == 2

    assert (
        "[Source: hr_policy_01_leave.pdf, Page 1]"
        in result["context"]
    )

    assert (
        "[Source: 01_PTO_and_Leave_Policy.pdf, Page 1]"
        in result["context"]
    )

    assert "24 days" in result["context"]
    assert "15 days" in result["context"]

    assert "conflicting" in result["context"].lower()

    assert result["truncated"] is False

    print("All context assembly checks passed")


    print("\n6. TESTING NO-EVIDENCE SCENARIO")

    empty_result = build_context(
        evidence_result={
            "status": "NO_RELEVANT_EVIDENCE",
            "conflict_detected": False,
            "selected_evidence_count": 0,
            "selected_evidence": [],
            "conflicting_entitlement_values": {},
        }
    )

    assert empty_result["context"] == ""
    assert empty_result["included_evidence_count"] == 0

    print("No-evidence fallback check passed.")

    print("\n" + "=" * 65)
    print("CONTEXT ASSEMBLY TEST COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()

from src.security.risk_classifier import (RiskClassifier, RiskLevel)

def main():

    classifier = RiskClassifier()

    print("RISK CLASSIFIER TEST")
    print("=" * 55)

    result = classifier.classify(
        tool_name="document_search"
    )
    assert result.risk_level == RiskLevel.LOW
    print("PASSED: Document search classified as LOW")

    result = classifier.classify(
        tool_name="skill_extraction"
    )
    assert result.risk_level == RiskLevel.MEDIUM
    print("PASSED: Skill extraction classified as MEDIUM")

    result = classifier.classify(
        tool_name="document_analysis"
    )
    assert result.risk_level == RiskLevel.MEDIUM
    print("PASSED: Document analysis classified as MEDIUM")

    result = classifier.classify(
        user_input="Delete customer records."
    )
    assert result.risk_level == RiskLevel.HIGH
    print("PASSED: Delete operation classified as HIGH")

    result = classifier.classify(
        user_input="Send payment to the supplier."
    )
    assert result.risk_level == RiskLevel.HIGH
    print("PASSED: Payment operation classified as HIGH")

    result = classifier.classify(
        tool_name="unknown_tool"
    )
    assert result.risk_level == RiskLevel.HIGH
    print("PASSED: Unknown tool classified as HIGH")

    result = classifier.classify(
        user_input="Explain retrieval augmented generation."
    )
    assert result.risk_level == RiskLevel.LOW
    print("PASSED: Informational request classified as LOW")

    print("=" * 55)
    print("ALL RISK CLASSIFIER TESTS PASSED")


if __name__ == "__main__":
    main()

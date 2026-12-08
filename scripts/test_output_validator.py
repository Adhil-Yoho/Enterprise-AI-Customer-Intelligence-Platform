from src.security.output_validator import OutputValidator

def main():

    validator = OutputValidator(max_length=100)

    print("OUTPUT VALIDATOR TEST")
    print("=" * 55)

    result = validator.validate(
        "RAG retrieves relevant information before answering."
    )
    assert result.is_valid is True
    print("PASSED: Valid output accepted")

    result = validator.validate(" ")
    assert result.is_valid is False
    assert "empty_output" in result.detected_issues
    print("PASSED: Empty output rejected")

    result = validator.validate("A" * 101)
    assert result.is_valid is False
    assert "output_too_long" in result.detected_issues
    print("PASSED: Excessive output rejected")

    result = validator.validate(123)
    assert result.is_valid is False
    print("PASSED: Invalid output type rejected")

    result = validator.validate(
        "API key: sk-abcdefghijklmnopqrstuvwxyz123456"
    )
    assert result.is_valid is False
    assert "possible_api_key" in result.detected_issues
    print("PASSED: Possible API key detected")

    result = validator.validate(
        "Database: postgresql://user:password@localhost/db"
    )
    assert result.is_valid is False
    assert "database_connection_string" in result.detected_issues
    print("PASSED: Database connection string detected")

    result = validator.validate(
        "-----BEGIN PRIVATE KEY-----"
    )
    assert result.is_valid is False
    assert "private_key" in result.detected_issues
    print("PASSED: Private key detected")

    result = validator.validate(" Safe response ")
    assert result.is_valid is True
    assert result.cleaned_output == "Safe response"
    print("PASSED: Whitespace cleanup")

    print("=" * 55)
    print("ALL OUTPUT VALIDATOR TESTS PASSED")


if __name__ == "__main__":
    main()
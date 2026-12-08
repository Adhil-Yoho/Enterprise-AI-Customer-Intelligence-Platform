from src.security.input_validator import InputValidator

def main():
    validator = InputValidator(max_length=100)

    print("INPUT VALIDATOR TEST")
    print("=" * 50)

    result = validator.validate(
        "Explain retrieval augmented generation."
    )

    assert result.is_valid is True
    assert result.cleaned_input == (
        "Explain retrieval augmented generation."
    )
    print("PASSED: Valid input")

    result = validator.validate(" ")

    assert result.is_valid is False
    print("PASSED: Empty input rejected")

    result = validator.validate("A" * 101)

    assert result.is_valid is False
    print("PASSED: Excessive input rejected")

    result = validator.validate(123)

    assert result.is_valid is False
    print("PASSED: Non-string input rejected")

    result = validator.validate(
        " Hello Enterprise AI "
    )

    assert result.is_valid is True
    assert result.cleaned_input == "Hello Enterprise AI"
    print("PASSED: Whitespace cleanup")

    print("=" * 50)
    print("ALL INPUT VALIDATOR TESTS PASSED")


if __name__ == "__main__":
    main()

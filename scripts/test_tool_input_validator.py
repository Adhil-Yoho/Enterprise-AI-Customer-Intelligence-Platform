from src.security.tool_input_validator import ToolInputValidator


def main():

    validator = ToolInputValidator()

    print("TOOL INPUT VALIDATOR TEST")
    print("=" * 55)

    result = validator.validate(
        "document_search",
        {"query": "customer satisfaction"},
    )
    assert result.is_valid
    print("PASSED: Document search")

    result = validator.validate(
        "document_search",
        {
            "query": "customer satisfaction",
            "result_limit": 10,
        },
    )
    assert result.is_valid
    print("PASSED: Document search optional parameter")

    result = validator.validate(
        "document_search",
        {
            "query": "customer satisfaction",
            "result_limit": 25,
        },
    )
    assert not result.is_valid
    print("PASSED: Invalid result_limit rejected")

    result = validator.validate(
        "skill_extraction",
        {"text": "Python, SQL, machine learning"},
    )
    assert result.is_valid
    print("PASSED: Skill extraction")

    result = validator.validate(
        "document_analysis",
        {"file_path": "data/raw/resumes/sample.pdf"},
    )
    assert result.is_valid
    print("PASSED: Document analysis file_path")

    result = validator.validate(
        "document_analysis",
        {
            "file_path": "data/raw/resumes/sample.pdf",
            "job_criteria": ["Python", "SQL"],
        },
    )
    assert result.is_valid
    print("PASSED: Document analysis optional parameters")

    result = validator.validate(
        "document_analysis",
        {
            "file_path": "data/raw/resumes/sample.pdf",
            "job_criteria": ["Python", 123],
        },
    )
    assert not result.is_valid
    print("PASSED: Invalid job criteria rejected")

    result = validator.validate(
        "unknown_tool",
        {"query": "test"},
    )
    assert not result.is_valid
    print("PASSED: Unknown tool rejected")

    result = validator.validate(
        "document_search",
        {},
    )
    assert not result.is_valid
    print("PASSED: Missing argument rejected")

    result = validator.validate(
        "document_search",
        {
            "query": "test",
            "admin": True,
        },
    )
    assert not result.is_valid
    print("PASSED: Unexpected argument rejected")

    result = validator.validate(
        "document_search",
        "customer satisfaction",
    )
    assert not result.is_valid
    print("PASSED: Invalid input structure rejected")

    print("=" * 55)
    print("ALL TOOL INPUT VALIDATOR TESTS PASSED")


if __name__ == "__main__":
    main()

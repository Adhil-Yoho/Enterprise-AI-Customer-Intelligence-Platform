from src.agent.tool_registry import ToolRegistry, ToolSpec

def sample_handler(query: str) -> dict:
    return {"received_query": query}


def test_register_and_execute():
    registry = ToolRegistry()

    registry.register(
        ToolSpec(
            name="sample_search",
            description="A test search tool",
            required_parameters=("query",),
            optional_parameters=(),
            handler=sample_handler,
        )
    )

    result = registry.execute(
        "sample_search",
        {"query": "test query"},
    )

    assert result == {"received_query": "test query"}


def test_list_tools():
    registry = ToolRegistry()

    registry.register(
        ToolSpec(
            name="sample_search",
            description="A test search tool",
            required_parameters=("query",),
            optional_parameters=(),
            handler=sample_handler,
        )
    )

    tools = registry.list_tools()

    assert len(tools) == 1
    assert tools[0]["name"] == "sample_search"


def test_duplicate_registration():
    registry = ToolRegistry()

    tool = ToolSpec(
        name="sample_search",
        description="A test search tool",
        required_parameters=("query",),
        optional_parameters=(),
        handler=sample_handler,
    )

    registry.register(tool)

    try:
        registry.register(tool)
    except ValueError as exc:
        assert "already registered" in str(exc)
    else:
        raise AssertionError("Duplicate registration should fail")


def test_unknown_tool():
    registry = ToolRegistry()

    try:
        registry.execute("missing_tool", {})
    except ValueError as exc:
        assert "Unknown tool" in str(exc)
    else:
        raise AssertionError("Unknown tool should fail")


def test_missing_parameter():
    registry = ToolRegistry()

    registry.register(
        ToolSpec(
            name="sample_search",
            description="A test search tool",
            required_parameters=("query",),
            optional_parameters=(),
            handler=sample_handler,
        )
    )

    try:
        registry.execute("sample_search", {})
    except ValueError as exc:
        assert "Missing required parameters" in str(exc)
    else:
        raise AssertionError("Missing parameter should fail")


def test_unexpected_parameter():
    registry = ToolRegistry()

    registry.register(
        ToolSpec(
            name="sample_search",
            description="A test search tool",
            required_parameters=("query",),
            optional_parameters=(),
            handler=sample_handler,
        )
    )

    try:
        registry.execute(
            "sample_search",
            {
                "query": "test",
                "unexpected": "value",
            },
        )
    except ValueError as exc:
        assert "Unexpected parameters" in str(exc)
    else:
        raise AssertionError("Unexpected parameter should fail")


def test_non_dictionary_input():
    registry = ToolRegistry()

    registry.register(
        ToolSpec(
            name="sample_search",
            description="A test search tool",
            required_parameters=("query",),
            optional_parameters=(),
            handler=sample_handler,
        )
    )

    try:
        registry.execute("sample_search", "not a dictionary")
    except TypeError as exc:
        assert "dictionary" in str(exc)
    else:
        raise AssertionError("Invalid input should fail")


def test_optional_parameter():
    def handler(query: str, limit: int = 5) -> dict:
        return {"query": query, "limit": limit}

    registry = ToolRegistry()

    registry.register(
        ToolSpec(
            name="optional_test",
            description="Test optional parameters",
            required_parameters=("query",),
            optional_parameters=("limit",),
            handler=handler,
        )
    )

    result = registry.execute(
        "optional_test",
        {"query": "hello", "limit": 3},
    )

    assert result == {"query": "hello", "limit": 3}


if __name__ == "__main__":
    tests = [
        test_register_and_execute,
        test_list_tools,
        test_duplicate_registration,
        test_unknown_tool,
        test_missing_parameter,
        test_unexpected_parameter,
        test_non_dictionary_input,
        test_optional_parameter,
    ]

    for test in tests:
        test()
        print(f"PASSED: {test.__name__}")

    print(f"\nAll {len(tests)} tool registry tests passed")

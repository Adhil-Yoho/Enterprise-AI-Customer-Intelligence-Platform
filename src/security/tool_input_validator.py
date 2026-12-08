from dataclasses import dataclass
from typing import Any

@dataclass
class ToolValidationResult:
    is_valid: bool
    message: str
    cleaned_input: dict[str, Any] | None = None


class ToolInputValidator:

    def __init__(self):

        self.tool_schemas = {
            "document_search": {
                "required": {
                    "query": str,
                },
                "optional": {
                    "result_limit": int,
                },
            },

            "skill_extraction": {
                "required": {
                    "text": str,
                },
                "optional": {},
            },

            "document_analysis": {
                "required": {
                    "file_path": str,
                },
                "optional": {
                    "job_criteria": list,
                },
            },
        }

    def validate(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
    ) -> ToolValidationResult:

        if not isinstance(tool_name, str):
            return ToolValidationResult(
                False,
                "Tool name must be a string.",
            )

        if tool_name not in self.tool_schemas:
            return ToolValidationResult(
                False,
                f"Unknown or unauthorized tool: {tool_name}",
            )

        if not isinstance(tool_input, dict):
            return ToolValidationResult(
                False,
                "Tool input must be a dictionary.",
            )

        schema = self.tool_schemas[tool_name]

        required = schema["required"]
        optional = schema["optional"]

        allowed_keys = set(required) | set(optional)

        unexpected_keys = set(tool_input) - allowed_keys

        if unexpected_keys:
            return ToolValidationResult(
                False,
                f"Unexpected arguments: {sorted(unexpected_keys)}",
            )

        for key, expected_type in required.items():

            if key not in tool_input:
                return ToolValidationResult(
                    False,
                    f"Missing required argument: {key}",
                )

            value = tool_input[key]

            if not isinstance(value, expected_type):
                return ToolValidationResult(
                    False,
                    f"Invalid type for argument: {key}",
                )

            if not value.strip():
                return ToolValidationResult(
                    False,
                    f"Argument cannot be empty: {key}",
                )

        for key, expected_type in optional.items():

            if key not in tool_input:
                continue

            value = tool_input[key]

            if (
                expected_type is int
                and isinstance(value, bool)
            ):
                return ToolValidationResult(
                    False,
                    f"Invalid type for argument: {key}",
                )

            if not isinstance(value, expected_type):
                return ToolValidationResult(
                    False,
                    f"Invalid type for argument: {key}",
                )

            if key == "result_limit":
                if not 1 <= value <= 20:
                    return ToolValidationResult(
                        False,
                        "result_limit must be between 1 and 20.",
                    )

            if key == "job_criteria":
                if any(
                    not isinstance(item, str) or not item.strip()
                    for item in value
                ):
                    return ToolValidationResult(
                        False,
                        "job_criteria must contain non-empty strings.",
                    )

        return ToolValidationResult(
            True,
            "Tool input validation successful.",
            cleaned_input=tool_input.copy(),
        )
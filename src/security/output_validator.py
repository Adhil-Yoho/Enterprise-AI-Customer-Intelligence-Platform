import re
from dataclasses import dataclass

@dataclass
class OutputValidationResult:
    is_valid: bool
    message: str
    cleaned_output: str | None = None
    detected_issues: list[str] | None = None


class OutputValidator:

    def __init__(self, max_length: int = 10000):
        if max_length <= 0:
            raise ValueError("max_length must be greater than zero")

        self.max_length = max_length

        self.sensitive_patterns = {
            "possible_api_key": (
                r"\b(?:sk-[A-Za-z0-9_-]{20,}|"
                r"nvapi-[A-Za-z0-9_-]{20,})\b"
            ),
            "database_connection_string": (
                r"(?i)\b(?:postgres|postgresql|mysql|mongodb)"
                r"://[^\s]+"
            ),
            "private_key": (
                r"-----BEGIN (?:RSA |EC |OPENSSH )?"
                r"PRIVATE KEY-----"
            ),
        }

    def validate(self, output: str) -> OutputValidationResult:

        if not isinstance(output, str):
            return OutputValidationResult(
                False,
                "Output must be a string.",
                detected_issues=["invalid_output_type"]
            )

        cleaned_output = output.strip()

        if not cleaned_output:
            return OutputValidationResult(
                False,
                "Output cannot be empty.",
                detected_issues=["empty_output"]
            )

        if len(cleaned_output) > self.max_length:
            return OutputValidationResult(
                False,
                "Output exceeds the maximum allowed length.",
                detected_issues=["output_too_long"]
            )

        detected_issues = []

        for issue, pattern in self.sensitive_patterns.items():
            if re.search(pattern, cleaned_output):
                detected_issues.append(issue)

        if detected_issues:
            return OutputValidationResult(
                False,
                "Potential sensitive information detected.",
                detected_issues=detected_issues
            )

        return OutputValidationResult(
            True,
            "Output validation successful.",
            cleaned_output=cleaned_output,
            detected_issues=[]
        )

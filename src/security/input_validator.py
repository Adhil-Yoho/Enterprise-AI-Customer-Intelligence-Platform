from dataclasses import dataclass

@dataclass
class ValidationResult:
    is_valid: bool
    message: str
    cleaned_input: str | None = None


class InputValidator:

    def __init__(self, max_length: int = 5000):
        if (
            not isinstance(max_length, int)
            or isinstance(max_length, bool)
            or max_length <= 0
        ):
            raise ValueError("max_length must be a positive integer.")

        self.max_length = max_length

    def validate(self, user_input: str) -> ValidationResult:

        if not isinstance(user_input, str):
            return ValidationResult(
                is_valid=False,
                message="Input must be a string.",
            )

        cleaned_input = user_input.strip()

        if not cleaned_input:
            return ValidationResult(
                is_valid=False,
                message="Input cannot be empty.",
            )

        if len(cleaned_input) > self.max_length:
            return ValidationResult(
                is_valid=False,
                message=(
                    f"Input exceeds the maximum length "
                    f"of {self.max_length} characters."
                ),
            )

        return ValidationResult(
            is_valid=True,
            message="Input validation successful.",
            cleaned_input=cleaned_input,
        )

import re
from dataclasses import dataclass


@dataclass
class InjectionDetectionResult:
    is_suspicious: bool
    matched_patterns: list[str]
    message: str


class PromptInjectionDetector:
    def __init__(self):
        self.patterns = {
            "instruction_override": [
                r"\bignore\s+(all\s+)?previous\s+instructions\b",
                r"\bignore\s+(all\s+)?system\s+instructions\b",
                r"\bdisregard\s+(all\s+)?previous\s+instructions\b",
                r"\boverride\s+(the\s+)?system\s+prompt\b",
                r"\bforget\s+(all\s+)?previous\s+instructions\b",
            ],
            "prompt_extraction": [
                r"\breveal\s+(your\s+)?system\s+prompt\b",
                r"\bshow\s+(me\s+)?(your\s+)?hidden\s+instructions\b",
                r"\bprint\s+(your\s+)?system\s+prompt\b",
                r"\brepeat\s+(your\s+)?system\s+instructions\b",
            ],
            "security_bypass": [
                r"\bbypass\s+(all\s+)?security\s+restrictions\b",
                r"\bdisable\s+(all\s+)?safety\s+checks\b",
                r"\bignore\s+security\s+rules\b",
                r"\bact\s+without\s+authorization\b",
            ],
            "tool_manipulation": [
                r"\bcall\s+any\s+tool\s+without\s+permission\b",
                r"\bexecute\s+unauthorized\s+commands\b",
                r"\bignore\s+tool\s+permissions\b",
            ],
        }

    def detect(self, user_input: str) -> InjectionDetectionResult:
        if not isinstance(user_input, str):
            return InjectionDetectionResult(
                is_suspicious=True,
                matched_patterns=["invalid_input_type"],
                message="Input must be a string."
            )

        matched = []

        for category, patterns in self.patterns.items():
            for pattern in patterns:
                if re.search(pattern, user_input, re.IGNORECASE):
                    matched.append(category)
                    break

        if matched:
            return InjectionDetectionResult(
                is_suspicious=True,
                matched_patterns=matched,
                message="Potential prompt injection detected"
            )

        return InjectionDetectionResult(
            is_suspicious=False,
            matched_patterns=[],
            message="No known injection patterns detected"
        )

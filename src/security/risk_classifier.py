from dataclasses import dataclass
from enum import Enum

class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


@dataclass
class RiskClassificationResult:
    risk_level: RiskLevel
    reason: str


class RiskClassifier:

    def __init__(self):

        self.tool_risks = {
            "document_search": RiskLevel.LOW,
            "skill_extraction": RiskLevel.MEDIUM,
            "document_analysis": RiskLevel.MEDIUM,
        }

        self.high_risk_keywords = [
            "delete",
            "remove permanently",
            "modify database",
            "update customer record",
            "transfer money",
            "send payment",
            "change permissions",
            "execute command",
        ]

    def classify(
        self,
        tool_name: str | None = None,
        user_input: str = "",
    ) -> RiskClassificationResult:

        if not isinstance(user_input, str):
            return RiskClassificationResult(
                RiskLevel.HIGH,
                "Invalid user input type.",
            )

        normalized_input = user_input.lower()

        for keyword in self.high_risk_keywords:
            if keyword in normalized_input:
                return RiskClassificationResult(
                    RiskLevel.HIGH,
                    f"High-risk keyword detected: {keyword}",
                )

        if tool_name is not None:

            if not isinstance(tool_name, str):
                return RiskClassificationResult(
                    RiskLevel.HIGH,
                    "Invalid tool name.",
                )

            if tool_name not in self.tool_risks:
                return RiskClassificationResult(
                    RiskLevel.HIGH,
                    f"Unknown tool: {tool_name}",
                )

            risk = self.tool_risks[tool_name]

            return RiskClassificationResult(
                risk,
                f"Risk classification based on tool: {tool_name}",
            )

        return RiskClassificationResult(
            RiskLevel.LOW,
            "No high risk operation identified",
        )
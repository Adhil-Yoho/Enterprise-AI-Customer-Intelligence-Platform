import csv
import os
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
import tiktoken
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

REPORT_DIR = PROJECT_ROOT / "reports" / "rag"
USAGE_FILE = REPORT_DIR / "llm_usage.csv"

ENCODING_NAME = "cl100k_base"

CSV_FIELDS = [
    "timestamp",
    "model",
    "request_type",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "usage_source",
    "estimated_cost_usd",
    "cost_status",
]


def get_encoder():
    """Load the tokenizer used for token estimates"""
    return tiktoken.get_encoding(ENCODING_NAME)


def count_text_tokens(text: str) -> int:
    """Count tokens in a single text string"""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    encoder = get_encoder()
    return len(encoder.encode(text))


def count_message_tokens(messages: list[dict[str, str]]) -> int:
    """
    Estimate tokens in chat messages.

    This includes a small per-message overhead. It is an estimate,
    not a guarantee of the provider's exact billing count.
    """
    if not isinstance(messages, list):
        raise TypeError("messages must be a list")

    encoder = get_encoder()
    total = 0

    for message in messages:
        if not isinstance(message, dict):
            raise TypeError("Each message must be a dictionary")

        role = str(message.get("role", ""))
        content = str(message.get("content", ""))

        total += len(encoder.encode(role))
        total += len(encoder.encode(content))
        total += 4

    total += 2
    return total


def _get_optional_rate(env_name: str) -> Decimal | None:
    """Read a configured USD price per one million tokens"""
    raw_value = os.getenv(env_name)

    if raw_value is None or not raw_value.strip():
        return None

    try:
        rate = Decimal(raw_value)
    except InvalidOperation as exc:
        raise ValueError(
            f"{env_name} must contain a valid numeric value"
        ) from exc

    if rate < 0:
        raise ValueError(f"{env_name} cannot be negative")

    return rate


def calculate_cost(
    input_tokens: int,
    output_tokens: int,
) -> tuple[float | None, str]:
    """
    Calculate estimated USD cost when both prices are configured

    Prices must be USD per one million tokens
    """
    input_rate = _get_optional_rate("NVIDIA_INPUT_COST_PER_1M")
    output_rate = _get_optional_rate("NVIDIA_OUTPUT_COST_PER_1M")

    if input_rate is None or output_rate is None:
        return None, "PRICE_NOT_CONFIGURED"

    input_cost = (
        Decimal(input_tokens) * input_rate / Decimal(1_000_000)
    )
    output_cost = (
        Decimal(output_tokens) * output_rate / Decimal(1_000_000)
    )

    total_cost = input_cost + output_cost
    return float(total_cost), "ESTIMATED_USD"


def _read_usage_value(usage: Any, name: str) -> int | None:
    """Read a usage field from either a dictionary or an API object"""
    if usage is None:
        return None

    if isinstance(usage, dict):
        value = usage.get(name)
    else:
        value = getattr(usage, name, None)

    if value is None:
        return None

    return int(value)


def extract_provider_usage(response: Any) -> dict[str, int] | None:
    """
    Extract token usage from an OpenAI-compatible API response

    Returns None if the provider did not include usage information
    """
    usage = getattr(response, "usage", None)

    if usage is None and isinstance(response, dict):
        usage = response.get("usage")

    input_tokens = _read_usage_value(usage, "prompt_tokens")
    output_tokens = _read_usage_value(usage, "completion_tokens")

    if input_tokens is None or output_tokens is None:
        return None

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def record_usage(
    model: str,
    request_type: str,
    input_tokens: int,
    output_tokens: int,
    usage_source: str,
) -> dict[str, Any]:
    """Append one LLM usage record to the CSV report"""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts cannot be negative")

    if not model.strip():
        raise ValueError("model cannot be empty")

    total_tokens = input_tokens + output_tokens

    estimated_cost, cost_status = calculate_cost(
        input_tokens,
        output_tokens,
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "request_type": request_type,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "usage_source": usage_source,
        "estimated_cost_usd": (
            estimated_cost if estimated_cost is not None else ""
        ),
        "cost_status": cost_status,
    }

    file_exists = USAGE_FILE.exists()

    with USAGE_FILE.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=CSV_FIELDS,
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(record)

    return record


def record_estimated_usage(
    model: str,
    request_type: str,
    messages: list[dict[str, str]],
    output_text: str,
) -> dict[str, Any]:
    """Record estimated token usage when provider usage is unavailable"""
    input_tokens = count_message_tokens(messages)
    output_tokens = count_text_tokens(output_text)

    return record_usage(
        model=model,
        request_type=request_type,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        usage_source="TIKTOKEN_ESTIMATE",
    )


def record_provider_usage(
    response: Any,
    model: str,
    request_type: str,
) -> dict[str, Any] | None:
    """Record actual usage returned by the provider, if available"""
    usage = extract_provider_usage(response)

    if usage is None:
        return None

    return record_usage(
        model=model,
        request_type=request_type,
        input_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
        usage_source="PROVIDER_REPORTED",
    )

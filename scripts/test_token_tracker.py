import csv
from src.rag.token_tracker import (
    USAGE_FILE,
    calculate_cost,
    count_message_tokens,
    count_text_tokens,
    extract_provider_usage,
    record_estimated_usage,
    record_provider_usage,
)


def main():
    print("TOKEN AND COST TRACKER TEST")
    print("=" * 55)

    sample_text = (
        "RAG retrieves relevant company documents "
        "before generating an answer."
    )

    messages = [
        {
            "role": "system",
            "content": "Answer using the supplied evidence.",
        },
        {
            "role": "user",
            "content": "How many annual leave days are available?",
        },
    ]

    print("\n1. TOKEN COUNTING")

    text_tokens = count_text_tokens(sample_text)
    message_tokens = count_message_tokens(messages)

    print("Text tokens:", text_tokens)
    print("Estimated chat input tokens:", message_tokens)

    assert text_tokens > 0
    assert message_tokens > 0

    print("\n2. COST CALCULATION")

    cost, status = calculate_cost(
        input_tokens=1000,
        output_tokens=500,
    )

    print("Cost:", cost)
    print("Cost status:", status)

    if status == "PRICE_NOT_CONFIGURED":
        print("No price configured; cost was not invented")

    print("\n3. ESTIMATED USAGE RECORD")

    estimated_record = record_estimated_usage(
        model="nvidia/nemotron-3.5-bolt-e4b",
        request_type="token_tracker_test",
        messages=messages,
        output_text=(
            "The available policy documents contain "
            "conflicting annual leave entitlements."
        ),
    )

    print("Input tokens:", estimated_record["input_tokens"])
    print("Output tokens:", estimated_record["output_tokens"])
    print("Total tokens:", estimated_record["total_tokens"])
    print("Usage source:", estimated_record["usage_source"])
    print("Cost status:", estimated_record["cost_status"])

    print("\n4. PROVIDER USAGE EXTRACTION")

    fake_response = {
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 45,
        }
    }

    provider_usage = extract_provider_usage(fake_response)

    print("Extracted provider usage:", provider_usage)

    assert provider_usage == {
        "input_tokens": 120,
        "output_tokens": 45,
        "total_tokens": 165,
    }

    print("\n5. PROVIDER USAGE RECORD")

    provider_record = record_provider_usage(
        response=fake_response,
        model="nvidia/nemotron-3.5-bolt-e4b",
        request_type="provider_usage_test",
    )

    assert provider_record is not None

    print("Input tokens:", provider_record["input_tokens"])
    print("Output tokens:", provider_record["output_tokens"])
    print("Total tokens:", provider_record["total_tokens"])
    print("Usage source:", provider_record["usage_source"])

    print("\n6. CSV PERSISTENCE CHECK")

    with USAGE_FILE.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        rows = list(csv.DictReader(csv_file))

    print("CSV file:", USAGE_FILE)
    print("Records saved:", len(rows))

    assert len(rows) >= 2

    print("\nTOKEN TRACKER TEST: PASSED")
    print("TOKEN AND COST TRACKER TEST COMPLETED")


if __name__ == "__main__":
    main()

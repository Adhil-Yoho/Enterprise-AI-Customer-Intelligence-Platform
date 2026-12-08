import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "rag_golden_dataset.json"
)

REQUIRED_FIELDS = {
    "id",
    "question",
    "ground_truth",
    "source_file",
}


def main():
    print("=" * 65)
    print("RAG GOLDEN DATASET VALIDATION")
    print("=" * 65)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Golden dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list):
        raise ValueError("Dataset must be a JSON list.")

    if len(dataset) < 20:
        raise ValueError(
            f"Expected at least 20 questions, found {len(dataset)}."
        )

    seen_ids = set()
    errors = []

    for index, item in enumerate(dataset, start=1):
        if not isinstance(item, dict):
            errors.append(f"Record {index} is not an object.")
            continue

        missing_fields = REQUIRED_FIELDS - set(item.keys())

        if missing_fields:
            errors.append(
                f"Record {index} missing fields: "
                f"{sorted(missing_fields)}"
            )
            continue

        for field in REQUIRED_FIELDS:
            value = item[field]

            if not isinstance(value, str) or not value.strip():
                errors.append(
                    f"Record {index}: '{field}' must be non-empty text"
                )

        item_id = item["id"]

        if item_id in seen_ids:
            errors.append(f"Duplicate question ID: {item_id}")

        seen_ids.add(item_id)

    if errors:
        print("\nVALIDATION ERRORS")

        for error in errors:
            print("-", error)

        raise SystemExit("Golden dataset validation failed")

    print(f"Questions: {len(dataset)}")
    print(f"Unique IDs: {len(seen_ids)}")
    print("Required fields: present")
    print("Empty values: none")
    print("Duplicate IDs: none")
    print("\nGOLDEN DATASET VALIDATION PASSED")


if __name__ == "__main__":
    main()
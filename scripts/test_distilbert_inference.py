from pathlib import Path
import json
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    ROOT / "artifacts" / "models" / "distilbert_ticket"
)


def main():

    print("\nLoading saved DistilBERT model...")

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Model directory not found: {MODEL_DIR}"
        )

    with open(
        MODEL_DIR / "label_mapping.json",
        "r",
        encoding="utf-8"
    ) as file:

        label_mapping = json.load(file)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    sample_ticket = (
        "Payment failed while purchasing the product. "
        "The amount was deducted from my bank account."
    )

    print("\nSAMPLE TICKET")
    print("=" * 55)
    print(sample_ticket)

    inputs = tokenizer(
        sample_ticket,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=96
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        confidence, prediction = torch.max(
            probabilities,
            dim=1
        )

    predicted_index = str(prediction.item())

    predicted_label = label_mapping[predicted_index]

    print("\nPREDICTION")
    print("=" * 55)
    print(f"Predicted category: {predicted_label}")
    print(f"Model score: {confidence.item():.4f}")

    print("\nALL CLASS SCORES")

    for index, score in enumerate(
        probabilities[0].cpu().tolist()
    ):

        label = label_mapping[str(index)]

        print(f"{label:25} {score:.4f}")

    print("\nInference test completed successfully")


if __name__ == "__main__":
    main()
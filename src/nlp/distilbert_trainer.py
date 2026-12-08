from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "data" / "raw" / "tickets" / "support_tickets.csv"
)

OUTPUT_DIR = (
    ROOT / "artifacts" / "models" / "distilbert_ticket"
)

REPORT_DIR = ROOT / "reports" / "nlp"

MODEL_NAME = "distilbert-base-uncased"

MAX_LENGTH = 96
BATCH_SIZE = 8
EPOCHS = 1
LEARNING_RATE = 2e-5
RANDOM_SEED = 42


class TicketDataset(Dataset):
    """PyTorch Dataset for support-ticket text classification."""

    def __init__(self, texts, labels, tokenizer):

        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        encoding = self.tokenizer(
            str(self.texts[index]),
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        }


def normalize_group_text(text):
    """Normalize descriptions for duplicate-aware splitting."""

    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_and_prepare_data():
    """Load tickets and prepare text, labels and grouped split."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "Ticket Type",
        "Ticket Subject",
        "Ticket Description"
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = df.dropna(
        subset=["Ticket Type"]
    ).copy()

    df["Ticket Subject"] = (
        df["Ticket Subject"].fillna("").astype(str)
    )

    df["Ticket Description"] = (
        df["Ticket Description"].fillna("").astype(str)
    )

    df["combined_text"] = (
        df["Ticket Subject"].str.strip()
        + " "
        + df["Ticket Description"].str.strip()
    ).str.strip()

    df["description_group"] = (
        df["Ticket Description"].apply(normalize_group_text)
    )

    encoder = LabelEncoder()

    df["label"] = encoder.fit_transform(
        df["Ticket Type"].astype(str)
    )

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED
    )

    train_indices, test_indices = next(
        splitter.split(
            df["combined_text"],
            df["label"],
            groups=df["description_group"]
        )
    )

    train_df = df.iloc[train_indices].copy()
    test_df = df.iloc[test_indices].copy()

    print("\nDATA SUMMARY")
    print("=" * 55)
    print(f"Total records: {len(df)}")
    print(f"Training records: {len(train_df)}")
    print(f"Validation records: {len(test_df)}")
    print(f"Number of classes: {len(encoder.classes_)}")

    print("\nCLASS LABELS")

    for index, label in enumerate(encoder.classes_):
        print(f"{index}: {label}")

    print("\nTraining label distribution:")
    print(
        train_df["Ticket Type"]
        .value_counts()
        .sort_index()
    )

    return train_df, test_df, encoder


def create_dataloaders(train_df, test_df, tokenizer):

    train_dataset = TicketDataset(
        train_df["combined_text"].tolist(),
        train_df["label"].tolist(),
        tokenizer
    )

    test_dataset = TicketDataset(
        test_df["combined_text"].tolist(),
        test_df["label"].tolist(),
        tokenizer
    )

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, test_loader


def train_one_epoch(model, loader, optimizer, device):

    model.train()

    total_loss = 0.0

    for step, batch in enumerate(loader, start=1):

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()

        if step % 50 == 0 or step == len(loader):
            print(
                f"Training batch {step}/{len(loader)} "
                f"| Loss: {loss.item():.4f}"
            )

    return total_loss / len(loader)


def evaluate_model(model, loader, device):

    model.eval()

    actual_labels = []
    predicted_labels = []

    with torch.no_grad():

        for batch in loader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            predictions = torch.argmax(
                outputs.logits,
                dim=1
            )

            actual_labels.extend(
                labels.cpu().numpy().tolist()
            )

            predicted_labels.extend(
                predictions.cpu().numpy().tolist()
            )

    return (
        np.array(actual_labels),
        np.array(predicted_labels)
    )


def save_results(
    model,
    tokenizer,
    optimizer,
    actual,
    predicted,
    encoder,
    train_loss,
    device
):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    torch.save(
        {
            "epoch": EPOCHS,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "training_loss": train_loss,
            "label_classes": encoder.classes_.tolist()
        },
        OUTPUT_DIR / "training_checkpoint.pt"
    )

    label_mapping = {
        str(index): label
        for index, label in enumerate(encoder.classes_)
    }

    with open(
        OUTPUT_DIR / "label_mapping.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            label_mapping,
            file,
            indent=4
        )

    accuracy = accuracy_score(actual, predicted)

    macro_f1 = f1_score(
        actual,
        predicted,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        actual,
        predicted,
        average="weighted",
        zero_division=0
    )

    report = classification_report(
        actual,
        predicted,
        labels=list(range(len(encoder.classes_))),
        target_names=encoder.classes_,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        REPORT_DIR / "distilbert_classification_report.csv"
    )

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=list(range(len(encoder.classes_)))
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=encoder.classes_,
        columns=encoder.classes_
    )

    matrix_df.to_csv(
        REPORT_DIR / "distilbert_confusion_matrix.csv"
    )

    metrics = {
        "model": MODEL_NAME,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "training_loss": float(train_loss),
        "epochs": EPOCHS,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "device": str(device)
    }

    with open(
        REPORT_DIR / "distilbert_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=4)

    prediction_df = pd.DataFrame({
        "actual_ticket_type": encoder.inverse_transform(actual),
        "predicted_ticket_type": encoder.inverse_transform(predicted)
    })

    prediction_df.to_csv(
        REPORT_DIR / "distilbert_predictions.csv",
        index=False
    )

    return metrics


def main():

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nDEVICE")
    print("=" * 55)
    print(f"Using device: {device}")

    print("\nLoading and preparing ticket data...")

    train_df, test_df, encoder = load_and_prepare_data()

    print("\nLoading DistilBERT tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    print("Tokenizer loaded.")

    print("\nCreating PyTorch Dataset and DataLoader...")

    train_loader, test_loader = create_dataloaders(
        train_df,
        test_df,
        tokenizer
    )

    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(test_loader)}")

    print("\nLoading pretrained DistilBERT model...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(encoder.classes_)
    )

    model.to(device)

    print("DistilBERT model loaded.")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("\nSTARTING FINE-TUNING")
    print("=" * 55)

    train_loss = None

    for epoch in range(EPOCHS):

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device
        )

        print(f"Average training loss: {train_loss:.4f}")

    print("\nEvaluating model...")

    actual, predicted = evaluate_model(
        model,
        test_loader,
        device
    )

    metrics = save_results(
        model,
        tokenizer,
        optimizer,
        actual,
        predicted,
        encoder,
        train_loss,
        device
    )

    print("\nFINAL EVALUATION")
    print("=" * 55)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nSAVED FILES")
    print("=" * 55)
    print(f"Model directory: {OUTPUT_DIR}")
    print(f"Classification report: {REPORT_DIR / 'distilbert_classification_report.csv'}")
    print(f"Confusion matrix: {REPORT_DIR / 'distilbert_confusion_matrix.csv'}")
    print(f"Metrics: {REPORT_DIR / 'distilbert_metrics.json'}")
    print(f"Predictions: {REPORT_DIR / 'distilbert_predictions.csv'}")

    print("\nDistilBERT training completed successfully")


if __name__ == "__main__":
    main()

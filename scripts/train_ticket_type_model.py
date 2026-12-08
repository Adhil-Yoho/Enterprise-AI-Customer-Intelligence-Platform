from pathlib import Path
import re
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "raw" / "tickets" / "support_tickets.csv"

REPORT_DIR = ROOT_DIR / "reports" / "nlp"
MODEL_DIR = ROOT_DIR / "artifacts" / "models"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


print("Loading support-ticket dataset...")

df = pd.read_csv(DATA_PATH)

required_columns = [
    "Ticket Subject",
    "Ticket Description",
    "Ticket Type",
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Required column missing: {column}")

df = df[required_columns].copy()

df["Ticket Subject"] = df["Ticket Subject"].fillna("").astype(str)
df["Ticket Description"] = df["Ticket Description"].fillna("").astype(str)

df["Ticket Type"] = df["Ticket Type"].astype(str).str.strip()

df = df[
    df["Ticket Type"].notna()
    & (df["Ticket Type"] != "")
].reset_index(drop=True)

print(f"Records available: {len(df)}")
print("\nTarget distribution:")
print(df["Ticket Type"].value_counts())


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


groups = df["Ticket Description"].apply(normalize_text)

print(f"\nUnique description groups: {groups.nunique()}")
print(f"Repeated-description records: {len(df) - groups.nunique()}")


X = df[["Ticket Subject", "Ticket Description"]]
y = df["Ticket Type"]

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

print("\nTrain records:", len(X_train))
print("Test records:", len(X_test))

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())


experiments = {
    "subject_only": (
        X_train["Ticket Subject"],
        X_test["Ticket Subject"],
    ),
    "description_only": (
        X_train["Ticket Description"],
        X_test["Ticket Description"],
    ),
    "subject_and_description": (
        X_train["Ticket Subject"]
        + " "
        + X_train["Ticket Description"],

        X_test["Ticket Subject"]
        + " "
        + X_test["Ticket Description"],
    ),
}


print("\n" + "=" * 65)
print("BASELINE: MOST FREQUENT CLASS")
print("=" * 65)

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train[["Ticket Subject"]], y_train)

baseline_predictions = baseline.predict(
    X_test[["Ticket Subject"]]
)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_predictions,
)

baseline_macro_f1 = f1_score(
    y_test,
    baseline_predictions,
    average="macro",
    zero_division=0,
)

print(f"Accuracy: {baseline_accuracy:.4f}")
print(f"Macro F1: {baseline_macro_f1:.4f}")


results = []
trained_models = {}
reports = {}

for experiment_name, (train_text, test_text) in experiments.items():

    print("\n" + "=" * 65)
    print(f"EXPERIMENT: {experiment_name}")
    print("=" * 65)

    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=30000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    model.fit(train_text, y_train)

    predictions = model.predict(test_text)

    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
    )

    print("\nClassification report:")
    print(report)

    labels = sorted(y.unique())

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    )

    matrix_path = (
        REPORT_DIR
        / f"{experiment_name}_confusion_matrix.csv"
    )

    matrix_df.to_csv(matrix_path)

    report_path = (
        REPORT_DIR
        / f"{experiment_name}_classification_report.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8",
    )

    results.append({
        "experiment": experiment_name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    })

    trained_models[experiment_name] = model
    reports[experiment_name] = report


comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="macro_f1",
    ascending=False,
).reset_index(drop=True)

comparison_path = (
    REPORT_DIR / "ticket_type_model_comparison.csv"
)

comparison.to_csv(comparison_path, index=False)

print("\n" + "=" * 65)
print("MODEL COMPARISON")
print("=" * 65)

print(comparison.to_string(index=False))

print("\nBaseline accuracy:", round(baseline_accuracy, 4))
print("Baseline macro F1:", round(baseline_macro_f1, 4))


best_experiment = comparison.iloc[0]["experiment"]
best_model = trained_models[best_experiment]

model_path = (
    MODEL_DIR / "best_ticket_type_model.joblib"
)

joblib.dump(best_model, model_path)

best_report_path = (
    REPORT_DIR / "best_ticket_type_classification_report.txt"
)

best_report_path.write_text(
    reports[best_experiment],
    encoding="utf-8",
)

print("\nBest experiment:", best_experiment)
print("Saved model:", model_path)
print("Saved comparison:", comparison_path)
print("Saved best classification report:", best_report_path)

print("\nTicket Type modelling completed")

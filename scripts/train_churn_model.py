from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from src.ml.preprocessing import build_preprocessor
from src.ml.evaluation import evaluate_classifier


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "telco"
    / "telco_churn.csv"
)

MODEL_DIR = BASE_DIR / "artifacts" / "models"
REPORT_DIR = BASE_DIR / "reports" / "ml"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


print("\nLoading Telco Churn dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


target_column = "Churn"

X = df.drop(
    columns=[target_column, "customerID"]
)

y = df[target_column]

X["TotalCharges"] = pd.to_numeric(
    X["TotalCharges"],
    errors="coerce"
)

print("\nFeatures shape:", X.shape)
print("Target distribution:")
print(y.value_counts())


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_test))


models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}


results = []

best_model = None
best_model_name = None
best_f1_score = -1

for model_name, classifier in models.items():

    print("\n" + "=" * 60)
    print("TRAINING:", model_name)
    print("=" * 60)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier)
        ]
    )

    pipeline.fit(X_train, y_train)

    metrics = evaluate_classifier(
        pipeline,
        X_test,
        y_test,
        positive_label="Yes"
    )

    result = {
        "model": model_name,
        **metrics
    }

    results.append(result)

    if metrics["f1_score"] > best_f1_score:

        best_f1_score = metrics["f1_score"]
        best_model = pipeline
        best_model_name = model_name


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="f1_score",
    ascending=False
)

results_path = REPORT_DIR / "churn_model_comparison.csv"

results_df.to_csv(
    results_path,
    index=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

print("\nComparison report saved:", results_path)


best_model_path = MODEL_DIR / "best_churn_model.joblib"

joblib.dump(
    best_model,
    best_model_path
)

print("\nBEST MODEL:", best_model_name)
print("BEST VALIDATION F1:", round(best_f1_score, 4))
print("Saved model:", best_model_path)

print("\nTelco Churn model training completed")

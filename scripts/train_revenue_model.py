from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.ml.preprocessing import build_preprocessor


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "raw" / "sales" / "Train.xlsx"
MODEL_DIR = BASE_DIR / "artifacts" / "models"
REPORT_DIR = BASE_DIR / "reports" / "ml"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


print("\nLoading Sales dataset...")
df = pd.read_excel(DATA_PATH)

print("Original dataset shape:", df.shape)

df["TotalSalesValue"] = pd.to_numeric(
    df["TotalSalesValue"], errors="coerce"
)

df = df.dropna(subset=["TotalSalesValue"]).copy()

print("Dataset shape after target validation:", df.shape)

target_column = "TotalSalesValue"

X = df[["ProductID", "Quantity"]].copy()
y = df[target_column].copy()

print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget:", target_column)
print("\nTarget summary:")
print(y.describe())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_test))


models = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(alpha=1.0),

    "Lasso Regression": Lasso(
        alpha=0.1,
        max_iter=10000
    )
}


results = []

best_model = None
best_model_name = None
best_rmse = float("inf")


for model_name, regressor in models.items():

    print("\n" + "=" * 60)
    print("TRAINING:", model_name)
    print("=" * 60)

    pipeline = Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("regressor", regressor)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    print("\nREGRESSION METRICS")
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))

    results.append({
        "model": model_name,
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    })

    if rmse < best_rmse:
        best_rmse = rmse
        best_model = pipeline
        best_model_name = model_name


results_df = pd.DataFrame(results).sort_values(
    by="rmse",
    ascending=True
)

results_path = REPORT_DIR / "revenue_model_comparison.csv"

results_df.to_csv(results_path, index=False)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

print("\nComparison report saved:", results_path)


best_model_path = MODEL_DIR / "best_revenue_model.joblib"

joblib.dump(best_model, best_model_path)

print("\nBEST MODEL:", best_model_name)
print("BEST VALIDATION RMSE:", round(best_rmse, 4))
print("Saved model:", best_model_path)

print("\nRevenue regression training completed")

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "raw" / "sales" / "Train.xlsx"
MODEL_DIR = BASE_DIR / "artifacts" / "models"
REPORT_DIR = BASE_DIR / "reports" / "ml"
CHART_DIR = BASE_DIR / "reports" / "charts"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)


print("\nLoading Sales dataset...")
df = pd.read_excel(DATA_PATH)

print("Original dataset shape:", df.shape)

features = ["Quantity", "TotalSalesValue"]

for column in features:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.dropna(subset=features).copy()

if (df[features] < 0).any().any():
    raise ValueError(
        "Negative values found. Review the data before applying log1p."
    )

X = df[features].copy()

print("\nRecords used for clustering:", len(X))
print("\nClustering features:")
print(X.head())

preprocessor = Pipeline(steps=[
    ("log_transform", FunctionTransformer(np.log1p, validate=False)),
    ("scaler", StandardScaler())
])

X_scaled = preprocessor.fit_transform(X)

print("\nFeature transformation completed.")
print("Transformed data shape:", X_scaled.shape)


candidate_k = range(2, 9)

inertia_values = []
silhouette_values = []

best_k = None
best_silhouette = -1
best_kmeans = None

print("\nEvaluating KMeans cluster counts...")

for k in candidate_k:

    print(f"\nTraining KMeans with k={k}")

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_

    silhouette = silhouette_score(
        X_scaled,
        labels,
        sample_size=10000,
        random_state=42
    )

    inertia_values.append(inertia)
    silhouette_values.append(silhouette)

    print("Inertia:", round(inertia, 4))
    print("Silhouette score:", round(silhouette, 4))

    if silhouette > best_silhouette:
        best_silhouette = silhouette
        best_k = k
        best_kmeans = kmeans


evaluation_df = pd.DataFrame({
    "k": list(candidate_k),
    "inertia": inertia_values,
    "silhouette_score": silhouette_values
})

evaluation_path = REPORT_DIR / "sales_clustering_evaluation.csv"
evaluation_df.to_csv(evaluation_path, index=False)

print("\nCLUSTER EVALUATION")
print(evaluation_df.to_string(index=False))

print("\nEvaluation report saved:", evaluation_path)


plt.figure(figsize=(8, 5))
plt.plot(
    list(candidate_k),
    inertia_values,
    marker="o"
)
plt.title("KMeans Elbow Method - Sales Transactions")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.xticks(list(candidate_k))
plt.grid(True)
plt.tight_layout()

elbow_path = CHART_DIR / "06_sales_clustering_elbow.png"
plt.savefig(elbow_path, dpi=150)
plt.close()


plt.figure(figsize=(8, 5))
plt.plot(
    list(candidate_k),
    silhouette_values,
    marker="o"
)
plt.title("KMeans Silhouette Scores - Sales Transactions")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette score")
plt.xticks(list(candidate_k))
plt.grid(True)
plt.tight_layout()

silhouette_path = CHART_DIR / "07_sales_clustering_silhouette.png"
plt.savefig(silhouette_path, dpi=150)
plt.close()


best_pipeline = Pipeline(steps=[
    (
        "preprocessor",
        Pipeline(steps=[
            ("log_transform", FunctionTransformer(np.log1p, validate=False)),
            ("scaler", StandardScaler())
        ])
    ),
    (
        "kmeans",
        KMeans(
            n_clusters=best_k,
            random_state=42,
            n_init=10
        )
    )
])

cluster_labels = best_pipeline.fit_predict(X)

df["Cluster"] = cluster_labels

cluster_summary = df.groupby("Cluster").agg(
    transaction_count=("Quantity", "size"),
    average_quantity=("Quantity", "mean"),
    median_quantity=("Quantity", "median"),
    average_sales_value=("TotalSalesValue", "mean"),
    median_sales_value=("TotalSalesValue", "median")
).reset_index()

cluster_summary_path = REPORT_DIR / "sales_cluster_summary.csv"
cluster_summary.to_csv(cluster_summary_path, index=False)

print("\nCLUSTER SUMMARY")
print(cluster_summary.to_string(index=False))

print("\nBest k by sampled silhouette score:", best_k)
print("Best silhouette score:", round(best_silhouette, 4))

model_path = MODEL_DIR / "sales_kmeans_pipeline.joblib"
joblib.dump(best_pipeline, model_path)

print("\nSaved clustering pipeline:", model_path)
print("Saved cluster summary:", cluster_summary_path)
print("Saved elbow chart:", elbow_path)
print("Saved silhouette chart:", silhouette_path)

print("\nSales clustering completed")

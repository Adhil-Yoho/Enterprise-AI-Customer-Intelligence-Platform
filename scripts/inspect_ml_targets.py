from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"

telco = pd.read_csv(
    RAW_DIR / "telco" / "telco_churn.csv"
)

hr = pd.read_csv(
    RAW_DIR / "hr" / "hr_attrition.csv"
)

sales = pd.read_excel(
    RAW_DIR / "sales" / "Train.xlsx"
)

print("\nTELCO CHURN DISTRIBUTION")
print(telco["Churn"].value_counts(dropna=False))
print(telco["Churn"].value_counts(normalize=True) * 100)

print("\nHR ATTRITION DISTRIBUTION")
print(hr["Attrition"].value_counts(dropna=False))
print(hr["Attrition"].value_counts(normalize=True) * 100)

print("\nSALES SUSPICIOUS DISTRIBUTION")
print(sales["Suspicious"].value_counts(dropna=False))
print(sales["Suspicious"].value_counts(normalize=True) * 100)

print("\nSALES NUMERIC SUMMARY")
print(sales[["Quantity", "TotalSalesValue"]].describe())

print("\nSALES SUSPICIOUS LABELS")
print(sales.groupby("Suspicious")[
    ["Quantity", "TotalSalesValue"]
].agg(["count", "mean", "median", "min", "max"]))
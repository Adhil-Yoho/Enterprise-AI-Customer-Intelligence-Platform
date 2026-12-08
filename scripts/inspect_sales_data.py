from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
SALES_DIR = BASE_DIR / "data" / "raw" / "sales"

train = pd.read_excel(SALES_DIR / "Train.xlsx")
test = pd.read_excel(SALES_DIR / "Test.xlsx")

print("\n1. TRAIN AND TEST SHAPES")
print("Train:", train.shape)
print("Test:", test.shape)

print("\n2. CONFIRMED SALES LABELS")
confirmed = train[train["Suspicious"].isin(["Yes", "No"])].copy()

print("Confirmed records:", len(confirmed))
print("Confirmed Yes:", (confirmed["Suspicious"] == "Yes").sum())
print("Confirmed No:", (confirmed["Suspicious"] == "No").sum())

print("\n3. SALES VALUE PER UNIT")
train["ValuePerUnit"] = (
    train["TotalSalesValue"] / train["Quantity"]
)

print(train["ValuePerUnit"].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
))

print("\n4. QUANTITY AND SALES VALUE CORRELATION")
print(train[["Quantity", "TotalSalesValue"]].corr())

print("\n5. SALES VALUE BY SUSPICIOUS LABEL")
print(
    train.groupby("Suspicious")[
        ["Quantity", "TotalSalesValue", "ValuePerUnit"]
    ].median()
)

print("\n6. UNIQUE IDENTIFIERS")
for column in ["ReportID", "SalesPersonID", "ProductID"]:
    print(
        f"{column}: "
        f"train unique={train[column].nunique()}, "
        f"test unique={test[column].nunique()}"
    )

print("\n7. TRAIN-TEST IDENTIFIER OVERLAP")
for column in ["ReportID", "SalesPersonID", "ProductID"]:
    overlap = set(train[column]) & set(test[column])
    print(f"{column} overlap: {len(overlap)}")

print("\n8. TRAIN-TEST NUMERIC DISTRIBUTIONS")
for column in ["Quantity", "TotalSalesValue"]:
    print(f"\n{column}")
    print("Train:")
    print(train[column].describe())
    print("Test:")
    print(test[column].describe())

print("\n9. SALES TRAIN EXTREME VALUES")
print(
    train.nlargest(10, "TotalSalesValue")[
        ["ReportID", "SalesPersonID", "ProductID",
         "Quantity", "TotalSalesValue", "Suspicious"]
    ].to_string(index=False)
)

print("\nSales data audit completed")
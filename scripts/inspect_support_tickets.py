from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "tickets"
    / "support_tickets.csv"
)

REPORT_DIR = BASE_DIR / "reports" / "nlp"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("\nLoading support-ticket dataset...")

df = pd.read_csv(DATA_PATH)

print("\n" + "=" * 65)
print("1. DATASET OVERVIEW")
print("=" * 65)

print("Dataset shape:", df.shape)
print("\nColumn names:")
for column in df.columns:
    print("-", repr(column))

print("\n" + "=" * 65)
print("2. DATA TYPES")
print("=" * 65)

print(df.dtypes.to_string())

print("\n" + "=" * 65)
print("3. MISSING VALUES")
print("=" * 65)

missing = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percentage": (
        df.isna().mean() * 100
    ).round(2)
})

print(missing.sort_values(
    "missing_count",
    ascending=False
).to_string())

print("\n" + "=" * 65)
print("4. DUPLICATE RECORDS")
print("=" * 65)

print("Exact duplicate rows:", df.duplicated().sum())

print("\n" + "=" * 65)
print("5. TEXT COLUMN INSPECTION")
print("=" * 65)

text_keywords = [
    "description",
    "subject",
    "message",
    "comment",
    "text",
    "feedback",
    "review"
]

text_columns = [
    column
    for column in df.columns
    if any(
        keyword in column.lower()
        for keyword in text_keywords
    )
]

print("Potential text columns:", text_columns)

for column in text_columns:
    print(f"\nColumn: {column}")
    print("Non-null records:", df[column].notna().sum())
    print("Unique values:", df[column].nunique())

    print("\nSample values:")
    for value in df[column].dropna().head(3):
        print("-", str(value)[:500])

print("\n" + "=" * 65)
print("6. CATEGORICAL COLUMN INSPECTION")
print("=" * 65)

categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

for column in categorical_columns:

    print(f"\nColumn: {column}")
    print("Unique values:", df[column].nunique())

    if df[column].nunique() <= 30:
        print("\nValue counts:")
        print(
            df[column]
            .value_counts(dropna=False)
            .head(30)
            .to_string()
        )

print("\n" + "=" * 65)
print("7. POSSIBLE NLP TARGET COLUMNS")
print("=" * 65)

target_keywords = [
    "category",
    "type",
    "priority",
    "sentiment",
    "intent",
    "status",
    "resolution"
]

possible_targets = [
    column
    for column in df.columns
    if any(
        keyword in column.lower()
        for keyword in target_keywords
    )
]

for column in possible_targets:

    print(f"\nTarget candidate: {column}")
    print("Non-null:", df[column].notna().sum())
    print("Unique labels:", df[column].nunique())

    print(
        df[column]
        .value_counts(dropna=False)
        .head(30)
        .to_string()
    )

print("\n" + "=" * 65)
print("8. SAMPLE COMPLETE RECORDS")
print("=" * 65)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print(df.head(5).to_string(index=False))

print("\n" + "=" * 65)
print("9. EXPORT INSPECTION REPORT")
print("=" * 65)

report_path = REPORT_DIR / "support_ticket_inspection.txt"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("SUPPORT TICKET DATASET INSPECTION\n")
    file.write("=" * 65 + "\n\n")

    file.write(f"Dataset shape: {df.shape}\n\n")

    file.write("COLUMNS AND DATA TYPES\n")
    file.write(df.dtypes.to_string())
    file.write("\n\n")

    file.write("MISSING VALUES\n")
    file.write(missing.to_string())
    file.write("\n\n")

    file.write("TEXT COLUMNS\n")
    file.write(str(text_columns))
    file.write("\n\n")

    file.write("POSSIBLE TARGET COLUMNS\n")
    file.write(str(possible_targets))
    file.write("\n\n")

    for column in possible_targets:
        file.write(f"\n{column} VALUE COUNTS\n")
        file.write(
            df[column]
            .value_counts(dropna=False)
            .to_string()
        )
        file.write("\n")

print("Inspection report saved:", report_path)

print("\nSupport-ticket inspection completed")

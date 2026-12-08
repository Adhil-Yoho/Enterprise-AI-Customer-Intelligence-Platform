from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR / "data" / "raw" / "tickets" / "support_tickets.csv"
)

REPORT_DIR = BASE_DIR / "reports" / "nlp"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("\nLoading support-ticket dataset...")
print("Dataset shape:", df.shape)


print("\n" + "=" * 65)
print("1. TICKET SUBJECT vs TICKET TYPE")
print("=" * 65)

subject_type = pd.crosstab(
    df["Ticket Subject"],
    df["Ticket Type"]
)

print(subject_type.to_string())

subject_mapping = (
    df.groupby("Ticket Subject")["Ticket Type"]
    .agg(
        most_common_type=lambda values: values.mode().iloc[0],
        mapping_purity=lambda values: values.value_counts(
            normalize=True
        ).max()
    )
    .reset_index()
)

print("\nSubject-to-type mapping:")
print(subject_mapping.to_string(index=False))

print(
    "\nAverage subject mapping purity:",
    round(subject_mapping["mapping_purity"].mean(), 4)
)


print("\n" + "=" * 65)
print("2. TICKET PRIORITY vs TICKET TYPE")
print("=" * 65)

priority_type = pd.crosstab(
    df["Ticket Priority"],
    df["Ticket Type"]
)

print(priority_type.to_string())


print("\n" + "=" * 65)
print("3. TEXT LENGTH ANALYSIS")
print("=" * 65)

for column in ["Ticket Subject", "Ticket Description"]:

    lengths = df[column].fillna("").astype(str).str.len()

    print(f"\nColumn: {column}")
    print("Minimum length:", lengths.min())
    print("Average length:", round(lengths.mean(), 2))
    print("Median length:", lengths.median())
    print("Maximum length:", lengths.max())


print("\n" + "=" * 65)
print("4. PLACEHOLDER AND TEMPLATE INSPECTION")
print("=" * 65)

description = df["Ticket Description"].fillna("").astype(str)

placeholders = {
    "product_purchased": "{product_purchased}",
    "customer_name": "{customer_name}",
    "customer_email": "{customer_email}",
    "product": "{product}"
}

for label, placeholder in placeholders.items():
    count = description.str.contains(
        placeholder,
        regex=False,
        case=False
    ).sum()

    print(f"{label}: {count} records")


print("\n" + "=" * 65)
print("5. DUPLICATE TEXT ANALYSIS")
print("=" * 65)

normalized_description = (
    description.str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

print(
    "Unique descriptions after basic normalization:",
    normalized_description.nunique()
)

print(
    "Repeated description records:",
    normalized_description.duplicated().sum()
)


print("\n" + "=" * 65)
print("6. RESOLUTION MISSINGNESS BY STATUS")
print("=" * 65)

resolution_missing = (
    df.assign(
        resolution_missing=df["Resolution"].isna()
    )
    .groupby("Ticket Status")
    .agg(
        ticket_count=("Ticket ID", "count"),
        missing_resolution=("resolution_missing", "sum")
    )
)

resolution_missing["missing_percentage"] = (
    resolution_missing["missing_resolution"]
    / resolution_missing["ticket_count"]
    * 100
).round(2)

print(resolution_missing.to_string())


subject_type.to_csv(
    REPORT_DIR / "subject_vs_ticket_type.csv"
)

priority_type.to_csv(
    REPORT_DIR / "priority_vs_ticket_type.csv"
)

subject_mapping.to_csv(
    REPORT_DIR / "subject_type_mapping.csv",
    index=False
)

resolution_missing.to_csv(
    REPORT_DIR / "resolution_missing_by_status.csv"
)

print("\nSaved audit reports in:", REPORT_DIR)
print("\nTicket label audit completed")

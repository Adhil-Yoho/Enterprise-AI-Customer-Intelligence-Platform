from pathlib import Path
import pandas as pd

from src.ingestion.data_loader import DataLoader
from src.analytics.eda import CustomerEDA


BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "data" / "raw"
REPORT_DIR = BASE_DIR / "reports"
CHART_DIR = REPORT_DIR / "charts"

DATASETS = {
    "Telco Churn": RAW_DIR / "telco/telco_churn.csv",
    "HR Attrition": RAW_DIR / "hr/hr_attrition.csv",
    "Sales Train": RAW_DIR / "sales/Train.xlsx",
    "Sales Test": RAW_DIR / "sales/Test.xlsx",
    "Support Tickets": RAW_DIR / "tickets/support_tickets.csv",
}


def inspect_dataset(name, file_path, loader):

    if not file_path.exists():
        print(f"[MISSING] {name}: {file_path}")
        return None

    try:
        df = loader.load_file(file_path)

        print("\n" + "=" * 60)
        print(name)
        print("=" * 60)

        print("File:", file_path.name)
        print("Shape:", df.shape)
        print("Columns:", df.columns.tolist())

        print("\nData types:")
        print(df.dtypes)

        print("\nMissing values:")
        print(df.isnull().sum())

        print("\nDuplicate rows:", df.duplicated().sum())

        summary = {
            "dataset": name,
            "file": str(file_path.relative_to(BASE_DIR)),
            "rows": len(df),
            "columns": len(df.columns),
            "missing_cells": int(df.isnull().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
        }

        return df, summary

    except Exception as error:
        print(f"[ERROR] {name}: {error}")
        return None


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    loader = DataLoader()

    dataset_summaries = []
    telco_df = None

    for name, file_path in DATASETS.items():

        result = inspect_dataset(
            name,
            file_path,
            loader
        )

        if result is None:
            continue

        df, summary = result

        dataset_summaries.append(summary)

        if name == "Telco Churn":
            telco_df = df

    if dataset_summaries:

        summary_df = pd.DataFrame(dataset_summaries)

        summary_path = REPORT_DIR / "dataset_summary.csv"

        summary_df.to_csv(
            summary_path,
            index=False
        )

        print("\n[SUMMARY SAVED]", summary_path)

        print("\nFINAL DATASET SUMMARY:")
        print(summary_df.to_string(index=False))

    if telco_df is not None:

        eda = CustomerEDA(CHART_DIR)

        eda.create_charts(telco_df)

        if dataset_summaries:
            eda.create_report(
                pd.DataFrame(dataset_summaries),
                telco_df
            )

    else:
        print(
            "\nTelco dataset is unavailable "
            "Telco charts and EDA report were not generated"
        )


if __name__ == "__main__":
    main()

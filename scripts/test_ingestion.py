from pathlib import Path

from src.ingestion.data_loader import DataLoader
from src.ingestion.data_cleaner import DataCleaner
from src.ingestion.data_exporter import DataExporter


BASE_DIR = Path(__file__).resolve().parents[1]

DATASETS = [
    BASE_DIR / "data/raw/telco/telco_churn.csv",
    BASE_DIR / "data/raw/hr/hr_attrition.csv",
    BASE_DIR / "data/raw/sales/Train.xlsx",
    BASE_DIR / "data/raw/sales/Test.xlsx",
    BASE_DIR / "data/raw/tickets/support_tickets.csv",
]


def main():

    loader = DataLoader()
    cleaner = DataCleaner()
    exporter = DataExporter()

    for file_path in DATASETS:

        print("\n" + "=" * 60)
        print("PROCESSING:", file_path.name)
        print("=" * 60)

        if not file_path.exists():
            print("[SKIPPED] File not found:", file_path)
            continue

        try:
            df = loader.load_file(file_path)

            print("\nOriginal shape:", df.shape)

            print("\nColumns:")
            print(df.columns.tolist())

            print("\nData types:")
            print(df.dtypes)

            print("\nMissing values:")
            print(df.isnull().sum())

            print("\nExact duplicate rows:", df.duplicated().sum())

            cleaned_df = cleaner.clean_dataframe(df)

            output_path = (
                BASE_DIR
                / "data"
                / "processed"
                / f"{file_path.stem}_cleaned.csv"
            )

            exporter.save_csv(
                cleaned_df,
                output_path
            )

            print("\nCleaned shape:", cleaned_df.shape)

            print("\nFirst five cleaned rows:")
            print(cleaned_df.head())

        except Exception as error:
            print(
                f"[ERROR] Could not process "
                f"{file_path.name}: {error}"
            )


if __name__ == "__main__":
    main()
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


class CustomerEDA:

    def __init__(self, output_dir):

        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def save_chart(self, file_name):

        output_path = self.output_dir / file_name

        plt.tight_layout()
        plt.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close()

        print("[CHART SAVED]", output_path)

    def prepare_data(self, df):

        df = df.copy()

        required_columns = [
            "tenure",
            "MonthlyCharges",
            "TotalCharges",
        ]

        for column in required_columns:

            if column in df.columns:
                df[column] = pd.to_numeric(
                    df[column],
                    errors="coerce"
                )

        return df

    def create_charts(self, df):

        df = self.prepare_data(df)

        if "Churn" in df.columns:

            churn_counts = (
                df["Churn"]
                .fillna("Missing")
                .value_counts()
            )

            churn_counts.plot(
                kind="bar",
                title="Customer Churn Distribution"
            )

            plt.xlabel("Churn")
            plt.ylabel("Number of Customers")

            self.save_chart("01_churn_distribution.png")

        else:
            print("[SKIPPED] Churn column not found.")

        if "MonthlyCharges" in df.columns:

            df["MonthlyCharges"].dropna().plot(
                kind="hist",
                bins=30,
                title="Monthly Charges Distribution"
            )

            plt.xlabel("Monthly Charges")
            plt.ylabel("Frequency")

            self.save_chart("02_monthly_charges.png")

        else:
            print("[SKIPPED] MonthlyCharges column not found.")

        if {
            "tenure",
            "TotalCharges"
        }.issubset(df.columns):

            plt.scatter(
                df["tenure"],
                df["TotalCharges"],
                alpha=0.5
            )

            plt.title("Tenure vs Total Charges")
            plt.xlabel("Tenure (Months)")
            plt.ylabel("Total Charges")

            self.save_chart("03_tenure_vs_total_charges.png")

        else:
            print(
                "[SKIPPED] tenure or TotalCharges column not found."
            )

        if {
            "tenure",
            "MonthlyCharges"
        }.issubset(df.columns):

            average_charges = (
                df.groupby("tenure")["MonthlyCharges"]
                .mean()
                .sort_index()
            )

            average_charges.plot(
                kind="line",
                title="Average Monthly Charges by Tenure"
            )

            plt.xlabel("Tenure (Months)")
            plt.ylabel("Average Monthly Charges")

            self.save_chart("04_average_charges_by_tenure.png")

        else:
            print(
                "[SKIPPED] tenure or MonthlyCharges column not found."
            )

        if {
            "Contract",
            "Churn"
        }.issubset(df.columns):

            churn_by_contract = pd.crosstab(
                df["Contract"],
                df["Churn"]
            )

            churn_by_contract.plot(
                kind="bar",
                stacked=True,
                title="Customer Churn by Contract Type"
            )

            plt.xlabel("Contract Type")
            plt.ylabel("Number of Customers")

            self.save_chart("05_churn_by_contract.png")

        else:
            print(
                "[SKIPPED] Contract or Churn column not found."
            )

    def create_report(self, dataset_summary, telco_df):

        report_path = (
            self.output_dir.parent / "eda_report.md"
        )

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as report:

            report.write("# Exploratory Data Analysis\n\n")

            report.write("## Dataset Summary\n\n")

            report.write(
                dataset_summary.to_markdown(index=False)
            )

            report.write("\n\n## Telco Dataset Columns\n\n")

            report.write(
                ", ".join(map(str, telco_df.columns))
            )

            report.write(
                "\n\n## Charts\n\n"
            )

            report.write(
                "- Customer churn distribution\n"
                "- Monthly charges distribution\n"
                "- Tenure vs total charges\n"
                "- Average monthly charges by tenure\n"
                "- Customer churn by contract type\n"
            )

            report.write(
                "\n\n## Notes\n\n"
                "- Charts are generated only when the required "
                "columns are present.\n"
                "- Missing values are reported, not automatically "
                "imputed.\n"
                "- No conclusion about causation is drawn from "
                "these descriptive charts.\n"
            )

        print("[REPORT SAVED]", report_path)